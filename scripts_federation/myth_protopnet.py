from __future__ import annotations

import gc
from pathlib import Path

import torch
import torch.nn.functional as F
from pytorch_lightning import seed_everything
from torch import nn
from torch.utils.data import DataLoader

from pixpnet.data import get_metadata
from pixpnet.lightning.lightning_data import LitData
from pixpnet.protonets.models.feature_extractor_zoo import get_feature_extractor
from pixpnet.protonets.models.protonet import ProtoNet
from pixpnet.protonets.push import push_prototypes
from pixpnet.symbolic.models import compute_rf_data
from pixpnet.utils import configure_determinism
from pixpnet.utils_torch import take_rf_from_bbox


class MyTHProtoNet(ProtoNet):
    """
    ProtoPNet-compatible variant used for the MyTH baseline.

    The architecture is inherited from PixPNet's ProtoNet implementation,
    while the few implementation details that differ from original ProtoPNet
    are restored here.
    """

    def dist_2_sim(self, distances):
        if self.prototype_activation == "log":
            return torch.log((distances + 1) / (distances + self.epsilon))

        if self.prototype_activation == "linear":
            return -distances

        return self.prototype_activation(distances)

    def _initialize_weights(self):
        for module in self.add_on_layers.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

        self.set_last_layer_incorrect_connection()


def _make_rf_slices(feature_layer: str, rf_data, prototype_kernel_size: int):
    rf_layer = rf_data[feature_layer]
    rf_slices = []

    for h in range(rf_layer.shape[-2]):
        row = []

        for w in range(rf_layer.shape[-1]):
            rf = take_rf_from_bbox(
                rf_layer,
                h,
                w,
                prototype_kernel_size,
                prototype_kernel_size,
                ProtoNet.prototype_layer_stride,
            )

            cell = []

            for rf_slice in rf.as_slices(all_channels=True):
                _, _, h_slice, w_slice = rf_slice
                cell.append((h_slice, w_slice))

            row.append(cell)

        rf_slices.append(row)

    return rf_slices


def build_myth_protonet(config) -> MyTHProtoNet:
    metadata = get_metadata(config)
    model_config = config.model
    feature_layer = model_config.feature_layer

    if feature_layer is None:
        raise ValueError("MyTH ProtoPNet requires an explicit feature-layer.")

    features = get_feature_extractor(
        model_config.feature_extractor,
        pretrained=model_config.pretrained,
        last_module_name=feature_layer,
    )

    _, rf_data = compute_rf_data(
        model_config.feature_extractor,
        metadata.input_size,
        metadata.input_size,
        num_classes=1,
    )

    rf_slices = _make_rf_slices(
        feature_layer=feature_layer,
        rf_data=rf_data,
        prototype_kernel_size=model_config.prototype_kernel_size,
    )

    return MyTHProtoNet(
        features=features,
        feature_layer=feature_layer,
        rf_slices=rf_slices,
        num_prototypes=model_config.num_prototypes,
        prototype_dim=model_config.prototype_dim,
        prototype_kernel_size=model_config.prototype_kernel_size,
        num_classes=metadata.output_size,
        init_weights=model_config.init_weights,
        prototype_activation=model_config.prototype_activation,
        add_on_layers_type=model_config.add_on_layers_type,
        class_specific=model_config.class_specific,
        epsilon=model_config.epsilon,
        learn_prototypes=model_config.learn_prototypes,
        incorrect_strength=model_config.incorrect_strength,
        correct_strength=model_config.correct_strength,
        readout_type=model_config.readout_type,
        distance=model_config.distance,
    )


class MyTHProtoPNetModel(nn.Module):
    """
    Minimal wrapper preserving the same `model.*` state_dict namespace
    used by ProtoLitModel.
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.model = build_myth_protonet(config)

    @property
    def device(self):
        return self.model.prototype_vectors.device

    def forward(self, x, **kwargs):
        return self.model(x, **kwargs)


class MyTHProtoPNetClientRuntime:
    """
    Persistent local MyTH-GM / MyTH-PM client using ProtoPNet training.

    Optimizers follow the original MyTH implementation:

        warm:
            add-on      3e-3
            prototypes  3e-3

        joint:
            features    1e-4
            add-on      3e-3
            prototypes  3e-3

        last:
            last layer  1e-4

    No scheduler is used. Real prototype push is performed only in MyTH-PM after round 0.
    """

    def __init__(self, client_id: int, config, num_workers: int = 0) -> None:
        self.client_id = client_id
        self.config = config
        self.federation_mode = "myth_gm"
        configure_determinism(config)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        seed_everything(config.seed + client_id, workers=True) #add-on indipendently initialized

        self.model = MyTHProtoPNetModel(config)

        self.data = LitData(
            config,
            num_workers=num_workers,
            split_seed=config.seed,
            augment=True,
        )

        self.data.setup()

        self.train_loader = DataLoader(
            self.data.train,
            batch_size=config.train.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=getattr(config.train, "drop_last", False),
        )
        if len(self.train_loader) == 0:
            raise ValueError("Training would produce zero batches: reduce batch size or set train.drop-last=False.")

        if self.data.val is None or len(self.data.val) == 0:
            raise ValueError(f"Empty or missing validation set for client {client_id}.")
        self.val_loader = self.data.val_dataloader()
        # Do not consume the training RNG when creating validation iterators.
        self.val_loader.generator = torch.Generator().manual_seed(config.seed + client_id)

        self._make_optimizers()

    def _make_optimizers(self) -> None:
        net = self.model.model
        lr = self.config.optimizer.lr
        fine_tune_lr = self.config.optimizer.fine_tune_lr
        readout_lr = self.config.optimizer.readout_lr
        weight_decay = self.config.optimizer.weight_decay

        self.warm_optimizer = torch.optim.Adam(
            [
                {
                    "params": net.add_on_layers.parameters(),
                    "lr": lr,
                    "weight_decay": weight_decay,
                },
                {
                    "params": [net.prototype_vectors],
                    "lr": lr,
                },
            ]
        )

        self.joint_optimizer = torch.optim.Adam(
            [
                {
                    "params": net.features.parameters(),
                    "lr": fine_tune_lr,
                    "weight_decay": weight_decay,
                },
                {
                    "params": net.add_on_layers.parameters(),
                    "lr": lr,
                    "weight_decay": weight_decay,
                },
                {
                    "params": [net.prototype_vectors],
                    "lr": lr,
                },
            ]
        )

        self.last_optimizer = torch.optim.Adam(net.last_layer.parameters(), lr=readout_lr)

    @staticmethod
    def _move_optimizer(optimizer, device) -> None:
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)

    def _move_runtime(self, device) -> None:
        self.model.to(device)

        for optimizer in (
            self.warm_optimizer,
            self.joint_optimizer,
            self.last_optimizer,
        ):
            self._move_optimizer(optimizer, device)

    def load_global_state(self, global_state_dict) -> None:
        self.model.load_state_dict(global_state_dict, strict=True)

    def load_shared_state(self, shared_state_dict) -> None:
        expected_keys = {"model.prototype_vectors", "model.last_layer.weight"}

        if set(shared_state_dict) != expected_keys:
            raise ValueError("Invalid MyTH-PM shared state_dict keys.")

        self.model.load_state_dict(shared_state_dict, strict=False)

    def _set_phase(self, phase: str) -> None:
        net = self.model.model

        for parameter in net.features.parameters():
            parameter.requires_grad = phase == "joint"

        for parameter in net.add_on_layers.parameters():
            parameter.requires_grad = phase != "last"

        net.prototype_vectors.requires_grad = phase != "last"

        for parameter in net.last_layer.parameters():
            parameter.requires_grad = phase == "last"

    def _loss(self, x, target):
        result = self.model(x)
        logits = result["logits"]
        min_distances = result["min_distances"]
        net = self.model.model

        cross_entropy = F.cross_entropy(logits, target)
        max_dist = net.prototype_shape[1] * net.prototype_shape[2] * net.prototype_shape[3]

        correct = net.prototype_class_identity[:, target].T.to(min_distances.dtype)
        inverted_correct = (max_dist - min_distances) * correct
        cluster = (max_dist - inverted_correct.max(dim=1).values).mean()

        wrong = 1 - correct
        inverted_wrong = (max_dist - min_distances) * wrong
        separation = (max_dist - inverted_wrong.max(dim=1).values).mean()

        # MyTH calls train_or_test() with use_l1_mask=False.
        l1 = net.last_layer.weight.norm(p=1)
        coefs = self.config.loss

        loss = (
            coefs.xent * cross_entropy
            + coefs.cluster * cluster
            - coefs.separation * separation
            + coefs.l1 * l1
        )

        return loss, logits

    def _train_epoch(self, optimizer, phase: str) -> tuple[float, float]:
        if phase == "last":
            # Original MyTH reaches last training after joint evaluation,
            # therefore the network is in eval mode during last-only.
            self.model.eval()
        else:
            self.model.train()

        correct = 0
        total = 0
        total_loss = 0.0
        num_batches = 0

        for batch in self.train_loader:
            if len(batch) == 2:
                x, target = batch
            else:
                _, x, target = batch

            x = x.to(self.device, non_blocking=True)
            target = target.to(self.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            loss, logits = self._loss(x, target)
            loss.backward()
            optimizer.step()

            correct += (logits.argmax(dim=1) == target).sum().item()
            total += target.size(0)
            total_loss += loss.detach().item()
            num_batches += 1

        return correct / total, total_loss / num_batches

    @torch.inference_mode()
    def _validate_epoch(self) -> float:
        was_training = self.model.training
        self.model.eval()
        correct, total = 0, 0

        try:
            for x, target in self.val_loader:
                x = x.to(self.device, non_blocking=True)
                target = target.to(self.device, non_blocking=True)

                logits = self.model(x)["logits"]
                correct += (logits.argmax(dim=1) == target).sum().item()
                total += target.size(0)
        finally:
            self.model.train(was_training)

        return correct / total

    def _train_phase(self, phase: str, epochs: int) -> None:
        self._set_phase(phase)

        optimizers = {
            "warm": self.warm_optimizer,
            "joint": self.joint_optimizer,
            "last": self.last_optimizer,
        }
        optimizer = optimizers[phase]

        for epoch in range(epochs):
            accuracy, loss = self._train_epoch(optimizer=optimizer, phase=phase)
            val_accuracy = self._validate_epoch()

            print(
                f"[{self.federation_mode}][protopnet] "
                f"client={self.client_id} "
                f"phase={phase} "
                f"epoch={epoch + 1}/{epochs} "
                f"train_accuracy={accuracy:.4f} "
                f"val_accuracy={val_accuracy:.4f} "
                f"loss={loss:.6f}"
            )

    def _save_checkpoint(self, checkpoint_path: Path) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.model.state_dict()}, checkpoint_path)

    def train_preaggregation(self, round_index: int, checkpoint_path: str | Path) -> Path:
        """MyTH-PM local training before server aggregation."""
        self.federation_mode = "myth_pm"
        checkpoint_path = Path(checkpoint_path)

        self._move_runtime(self.device)

        if round_index == 0:
            self._train_phase(phase="warm", epochs=self.config.train.warm_epochs)
        else:
            self._train_phase(phase="joint", epochs=self.config.train.joint_epochs)

        self._move_runtime(torch.device("cpu"))
        self._save_checkpoint(checkpoint_path)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return checkpoint_path

    def personalize_round(self, round_index: int, checkpoint_path: str | Path) -> Path:
        """MyTH-PM local personalization after receiving aggregated parameters."""
        self.federation_mode = "myth_pm"
        checkpoint_path = Path(checkpoint_path)

        if round_index > 0:
            self._move_runtime(self.device)

            push_prototypes(
                dataloader=self.data.train_no_aug_dataloader(),
                protonet=self.model.model,
                class_specific=True,
                duplicate_filter="none",
            )

            projection_gaps = self.model.model._last_pre_push_projection_gaps
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(projection_gaps, checkpoint_path.parent / "pre_push_projection_gaps.pt")

            self._train_phase(phase="last", epochs=self.config.train.last_epochs)
            self._move_runtime(torch.device("cpu"))

        self._save_checkpoint(checkpoint_path)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return checkpoint_path

    def train_round(
        self,
        round_index: int,
        local_epochs: int,
        warmup_epochs_first_round: int,
        checkpoint_path: str | Path,
        federation_mode: str = "myth_gm",
    ) -> Path:
        del local_epochs
        del warmup_epochs_first_round

        if federation_mode != "myth_gm":
            raise NotImplementedError("ProtoPNet runtime currently supports only myth_gm.")

        checkpoint_path = Path(checkpoint_path)
        self._move_runtime(self.device)

        if round_index == 0:
            self._train_phase(phase="warm", epochs=self.config.train.warm_epochs)
        else:
            self._train_phase(phase="joint", epochs=self.config.train.joint_epochs)
            self._train_phase(phase="last", epochs=self.config.train.last_epochs)

        # Keep persistent clients on CPU between sequential local trainings.
        self._move_runtime(torch.device("cpu"))
        self._save_checkpoint(checkpoint_path)

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return checkpoint_path
