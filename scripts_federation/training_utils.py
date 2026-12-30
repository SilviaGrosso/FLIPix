from __future__ import annotations
import argparse
import copy
import gc
import math
import os
import os.path as osp
from pathlib import Path
from typing import Any
import configargparse
import torch
import torch.nn.functional as F
from pytorch_lightning import seed_everything, trainer
from pixpnet.lightning.lightning_data import LitData
from pixpnet.pipeline import create_trainer
from pixpnet.protonets.lit_model import ProtoFitLoop, ProtoLitModel, log_pairwise_prototype_distances
from pixpnet.protonets.loss import L1ReadoutLoss
from pixpnet.protonets.push import push_prototypes
from pixpnet.utils import NestedYAMLConfigFileParser, make_base_parser, ns_to_nested_ns
from scripts_federation.aggregation_utils import PARTIAL_AGGREGATION_MODES, select_shared_state_dict


def build_federated_model(config: argparse.Namespace):
    local_model = getattr(config, "local_model", "pixpnet")

    if local_model == "pixpnet":
        return ProtoLitModel(config)

    if local_model == "protopnet":
        from scripts_federation.myth_protopnet import MyTHProtoPNetModel
        return MyTHProtoPNetModel(config)

    if local_model == "fedadapterproto":
        from scripts_federation.fedadapterproto import FedAdapterProtoModel
        return FedAdapterProtoModel(config)

    raise ValueError(f"Unknown local model: {local_model}")


def build_protonet_parser(project_root: str | Path) -> configargparse.ArgParser:
    """
    Build the same parser used by scripts/run_protonet.py.
    Keeping this here lets run_federated.py load an ordinary PixPNet YAML
    file while preserving all repository defaults.
    """
    project_root = str(project_root)
    parser, dataset, train, test, optimizer = make_base_parser("Run federated ProtoPNet training", "protonet", project_root)
    parser.add(
        "--local-model",
        dest="local_model",
        choices=["pixpnet", "protopnet", "fedadapterproto"],
        default="pixpnet",
        help="Local prototype architecture used by each federated client.",
    )
    parser.add(
        "--tb-logging",
        action="store_true",
        help="Verbose TensorBoard logging of activations and gradients.",
    )

    # ==============================================================
    # MODEL

    # ==============================================================
    model = parser.add_argument_group("model")
    model.add("--model.name", required=True, choices=["protonet"])
    model.add("--model.feature-extractor", required=True)
    model.add("--model.feature-layer", default=None)
    model.add("--model.pretrained", action="store_true", default=True)
    model.add("--model.no-pretrained", action="store_false", dest="model.pretrained")
    model.add("--model.num-prototypes", type=int, default=500)
    model.add("--model.prototype-dim", type=int, default=512)
    model.add("--model.prototype-kernel-size", type=int, default=1)
    model.add("--model.init-weights", action="store_true", default=True)
    model.add("--model.no-init-weights", action="store_false", dest="model.init_weights")
    model.add("--model.prototype-activation", choices=["log", "linear"], default="log")
    model.add("--model.add-on-layers-type", choices=["regular", "bottleneck"], default="regular")
    model.add("--model.epsilon", type=float, default=1e-6)
    model.add("--model.learn-prototypes", action="store_true", default=True)
    model.add("--model.no-learn-prototypes", action="store_false", dest="model.learn_prototypes")
    model.add("--model.incorrect-strength", type=float, default=-0.5)
    model.add("--model.correct-strength", type=float, default=1.0)
    model.add("--model.class-specific", action="store_true", default=True)
    model.add("--model.no-class-specific", action="store_false", dest="model.class_specific")
    model.add("--model.readout-type", choices=["linear", "sparse", "proto"], default="linear")
    model.add("--model.distance", choices=["l2", "cosine"], default="l2")

    # ==============================================================
    # TRAIN

    # ==============================================================
    train.add("--train.push-prototypes", action="store_true", default=True)
    train.add("--train.no-push-prototypes", action="store_false", dest="train.push_prototypes")
    train.add("--train.push-every", type=int, default=10)
    train.add("--train.readout-push-epochs", type=int, default=20)
    # MyTH-like phase durations.
    #
    # None on purpose:
    # myth_gm must specify them explicitly in the local PixPNet YAML.
    # baseline_pixpnet does not use them.
    train.add("--train.warm-epochs", type=int, default=None)
    train.add("--train.joint-epochs", type=int, default=None)
    train.add("--train.last-epochs", type=int, default=None)
    train.add("--train.push-duplicate-filter", choices=["sample", "patch", "none"], default="sample")
    train.add(
        "--train.push-alpha", type=float, default=0.0,
        help="Weight of the distance to the global prototype, normalized during task-guided push.",
    )
    train.add("--train.push-beta", type=float, default=0.0)
    train.add("--train.push-top-k", type=int, default=5)
    train.add(
        "--train.push-task-weight", type=float, default=None,
        help="Enable task-guided local push using normalized distance plus weighted CE on all local training images. "
             "Use 0 to keep the configured push method.",
    )
    train.add(
        "--train.push-purity-weight", type=float, default=0.0,
        help="Penalize a drop in training purity@10 during task-guided push, excluding both patch sources.",
    )
    train.add(
        "--train.push-margin-guard", action="store_true",
        help="Require a CE decrease and a better positive-anchor versus hard-negative margin for swaps.",
    )

    # ==============================================================
    # OPTIMIZER

    # ==============================================================
    optimizer.add("--optimizer.fine-tune-lr", type=float, default=1e-4)
    optimizer.add("--optimizer.readout-lr", type=float, default=1e-4)
    optimizer.add("--optimizer.freeze-backbone", action="store_true", default=False)

    # ==============================================================
    # LOSSES

    # ==============================================================
    loss = parser.add_argument_group("loss")
    loss.add("--loss.xent", type=float, default=1.0)
    loss.add("--loss.cluster", type=float, default=0.8)
    loss.add("--loss.separation", type=float, default=0.08)
    loss.add("--loss.l1", type=float, default=1e-4)
    loss.add("--loss.lambda-fed", type=float, default=0.0)

    # These options are consumed only by run_fedadapterproto.py.
    method = parser.add_argument_group("fedadapter")
    method.add("--fedadapter.reduction-factor", type=int, default=16)
    method.add("--fedadapter.prox", type=float, default=0.01)
    method.add("--fedadapter.use-prox", type=int, choices=[0, 1], default=1)
    method.add("--fedadapter.adapter-aggregation", choices=["simple_agg", "weighted_agg", "fednova_agg", "fednova_weighted_agg"], default="simple_agg")
    method.add("--fedadapter.parameter-snapshot", choices=["last", "minibatch_mean"], default="last")

    return parser


def load_protonet_config(config_path: str | Path, project_root: str | Path) -> argparse.Namespace:
    """
    Parse a regular PixPNet YAML config and apply repository defaults.
    """
    parser = build_protonet_parser(project_root)
    flat_config = parser.parse_args(args=["--config", str(config_path)])
    config = ns_to_nested_ns(flat_config)
    config.dataset.needs_unaugmented = config.train.push_prototypes

    if not math.isfinite(config.loss.lambda_fed) or config.loss.lambda_fed < 0:
        raise ValueError("lambda_fed must be finite and nonnegative.")

    alpha, beta = config.train.push_alpha, config.train.push_beta
    if not all(math.isfinite(weight) and weight >= 0 for weight in (alpha, beta)):
        raise ValueError("Push weights must be finite and nonnegative.")
    if alpha > 0 or beta > 0:
        if not config.train.push_prototypes or config.model.distance != "l2":
            raise ValueError("Calibrated push requires push-prototypes=True and distance=l2.")
    if beta > 0 and (config.train.push_top_k < 2 or config.train.push_duplicate_filter not in {"sample", "none"}):
        raise ValueError("Representative push requires K >= 2 and duplicate_filter='sample' or 'none'.")

    task_weight = config.train.push_task_weight
    if task_weight is not None and (not math.isfinite(task_weight) or task_weight < 0):
        raise ValueError("train.push-task-weight must be finite and nonnegative.")
    purity_weight = config.train.push_purity_weight
    if not math.isfinite(purity_weight) or purity_weight < 0:
        raise ValueError("train.push-purity-weight must be finite and nonnegative.")
    if purity_weight and not task_weight:
        raise ValueError("train.push-purity-weight requires a positive train.push-task-weight.")
    if config.train.push_margin_guard and not task_weight:
        raise ValueError("train.push-margin-guard requires a positive train.push-task-weight.")
    if task_weight:
        if beta > 0:
            raise ValueError("Task-guided push requires train.push-beta=0.")
        if not config.train.push_prototypes or config.model.distance != "l2" or not config.model.class_specific:
            raise ValueError("Task-guided push requires class-specific L2 prototype push.")
        if config.train.push_top_k < 1 or config.train.push_duplicate_filter not in {"sample", "none"}:
            raise ValueError("Task-guided push requires K >= 1 and duplicate_filter='sample' or 'none'.")

    if config.test.batch_size is None:
        config.test.batch_size = config.train.batch_size

    return config


def make_client_config(
    base_config: argparse.Namespace,
    client_id: int,
    client_root_template: str,
    log_dir: str | Path,
    total_training_epochs: int,
    federation_mode: str = "baseline_pixpnet",
) -> argparse.Namespace:
    """
    Create an independent config object for one client.
    total_training_epochs is used as the cosine-scheduler horizon.
    baseline_pixpnet:
        identical existing behavior.
    myth_gm:
        automatic PixPNet prototype push is forcibly disabled irrespective
        of the value in the original local YAML.
    """
    config = copy.deepcopy(base_config)
    if getattr(config.loss, "lambda_fed", 0.0) > 0:
        if federation_mode != "baseline_pixpnet" and federation_mode not in PARTIAL_AGGREGATION_MODES:
            raise ValueError("Prototype FedProx is supported only in FedPixPNet and LightFedPixPNet.")
        if getattr(config, "local_model", "pixpnet") != "pixpnet":
            raise ValueError("Prototype FedProx requires local_model=pixpnet.")
        if not config.model.learn_prototypes:
            raise ValueError("Prototype FedProx requires learn_prototypes=True.")
    if getattr(config.train, "push_task_weight", None):
        if federation_mode != "baseline_pixpnet" and federation_mode not in PARTIAL_AGGREGATION_MODES:
            raise ValueError("Task-guided push is supported only in FedPixPNet and LightFedPixPNet.")
        if getattr(config, "local_model", "pixpnet") != "pixpnet":
            raise ValueError("Task-guided push requires local_model=pixpnet.")
    if getattr(config.train, "push_alpha", 0.0) > 0 or getattr(config.train, "push_beta", 0.0) > 0:
        if federation_mode != "baseline_pixpnet" and federation_mode not in PARTIAL_AGGREGATION_MODES:
            raise ValueError("Calibrated push is supported only in FedPixPNet and LightFedPixPNet.")
        if getattr(config, "local_model", "pixpnet") != "pixpnet":
            raise ValueError("Calibrated push requires local_model=pixpnet.")
    config.dataset.root = client_root_template.format(client_id=client_id)
    config.log_dir = str(log_dir)
    # Used by CosineAnnealingLR as T_max.
    config.train.epochs = total_training_epochs

    if federation_mode == "myth_gm":
        # Fundamental MyTH-GM invariant: NO real prototype projection/push during training.
        # This prevents ProtoFitLoop.on_advance_end() from running PixPNet's first/last/every-k automatic push.
        config.train.push_prototypes = False

        # No training-time push means the unaugmented push DataLoader is not needed during federated training.
        config.dataset.needs_unaugmented = False
    elif federation_mode == "myth_pm":
        config.train.push_prototypes = True
        config.dataset.needs_unaugmented = True

    # We explicitly save deterministic checkpoints ourselves.
    config.train.checkpoint = False

    return config

class LocalCheckpointFitLoop(ProtoFitLoop):
    def on_advance_end(self) -> None:
        current_epoch = self.trainer.current_epoch + 1
        n_pushes_before = self._n_pushes

        # Original PixPNet behavior, including push and readout optimization.
        super().on_advance_end()

        save_every = getattr(self.config.train, "save_local_every", 0)
        checkpoint_dir = getattr(self, "local_checkpoint_dir", None)

        if save_every > 0 and checkpoint_dir is not None:
            if current_epoch % save_every == 0 and current_epoch < self.max_epochs:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                checkpoint_path = checkpoint_dir / f"local_epoch_{current_epoch:03d}.ckpt"
                self.trainer.save_checkpoint(str(checkpoint_path), weights_only=True)

                # Save the projection gaps only if a real push occurred in this epoch.
                gap_path = checkpoint_dir / f"pre_push_projection_gaps_epoch_{current_epoch:03d}.pt"
                projection_gaps = getattr(self.model, "_last_pre_push_projection_gaps", None)

                if self._n_pushes > n_pushes_before and projection_gaps is not None:
                    torch.save(projection_gaps, gap_path)
                elif gap_path.exists():
                    gap_path.unlink()


def install_local_fit_loop(
    trainer,
    config: argparse.Namespace,
    data: LitData,
    local_epochs: int,
    phase: str | None = None,
) -> None:
    """
    Replace Lightning's fit loop with PixPNet's ProtoFitLoop for one local
    phase.
    phase=None:
        original PixPNet behavior.
    phase='warm' / 'joint' / 'last':
        explicit MyTH-like phase.
    """
    try:
        from pytorch_lightning.loops import FitLoop as _  # noqa: F401
        fit_loop_kwargs: dict[str, Any] = {}
    except ImportError:
        fit_loop_kwargs = {"trainer": trainer}

    if config.dataset.needs_unaugmented:
        fit_loop_kwargs["data_module"] = data

    fit_loop_cls = LocalCheckpointFitLoop if getattr(config.train, "save_local_every", 0) > 0 else ProtoFitLoop

    trainer.fit_loop = fit_loop_cls(
        config=config, min_epochs=local_epochs, max_epochs=local_epochs, phase=phase, **fit_loop_kwargs,
    )


class ClientRuntime:
    """
    Persistent in-memory state of one federated client.
    The ProtoLitModel object survives across communication rounds and across
    MyTH local phases.
    Therefore these objects are persistent and client-specific:
        self.model.optimizer
        self.model.readout_optimizer
        self.model.lr_scheduler
    They are created only the first time configure_optimizers() is called.
    At the beginning of every communication round only the model state_dict
    is overwritten by the newly received global model.
    """

    def __init__(self, client_id: int, config: argparse.Namespace, num_workers: int = 0) -> None:
        self.client_id = client_id
        self.config = config
        seed_everything(config.seed, workers=True)
        self.model = ProtoLitModel(config)
        self.data = LitData(config, num_workers=num_workers, split_seed=config.seed)

    def load_global_state(self, global_state_dict: dict[str, torch.Tensor]) -> None:
        """
        Replace model parameters/buffers only.
        Local optimizer states and scheduler state are deliberately untouched.
        """
        self.model.load_state_dict(global_state_dict, strict=True)

    def load_shared_state(self, shared_state_dict, mode):
        expected_keys = set(select_shared_state_dict(self.model.state_dict(), mode))

        if set(shared_state_dict) != expected_keys:
            raise ValueError(f"Invalid shared state_dict keys for federation.mode={mode}")

        self.model.load_state_dict(shared_state_dict, strict=False)

        # Local push indices do not describe the newly aggregated prototypes.
        with torch.no_grad():
            self.model.model.corresponding_sample_idxs.fill_(-1)
            self.model.model.min_fmap_idxs.fill_(-1)


    def save_personalized_checkpoint(self, checkpoint_path):
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        state_dict = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
        torch.save({"state_dict": state_dict}, checkpoint_path)

    def personalize_after_aggregation(self, checkpoint_path):
        """Real local push of aggregated prototypes followed by optional readout optimization."""
        if getattr(self.config.train, "push_alpha", 0.0) > 0 or getattr(self.config.train, "push_beta", 0.0) > 0:
            raise ValueError("Post-aggregation push is only supported with standard push (alpha=beta=0).")
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        if self.config.gpus > 1:
            raise NotImplementedError("Post-aggregation personalization currently supports a single GPU.")

        device = torch.device("cuda:0" if self.config.gpus > 0 else "cpu")
        protonet = self.model.model
        readout_epochs = self.config.train.readout_push_epochs
        optimizer = self.model.readout_optimizer

        self.model.to(device)
        self.model.eval()

        try:
            # 1. Real push of the aggregated prototypes onto local training patches.
            protonet._last_pre_push_projection_gaps = None
            log_pairwise_prototype_distances(protonet, label="before postagg push")

            push_prototypes(
                self.data.train_no_aug_dataloader(),
                protonet,
                class_specific=self.config.model.class_specific,
                duplicate_filter=self.config.train.push_duplicate_filter,
            )

            log_pairwise_prototype_distances(protonet, label="after postagg push")

            # Save the projection gaps measured before the post-aggregation push.
            projection_gaps = protonet._last_pre_push_projection_gaps
            if (protonet.corresponding_sample_idxs < 0).any() or (protonet.min_fmap_idxs < 0).any():
                raise RuntimeError(f"Missing post-aggregation push metadata for client {self.client_id}.")

            torch.save(projection_gaps, checkpoint_path.parent / "postagg_pre_push_projection_gaps.pt")

            # 2. Readout optimization, keeping the feature extractor and prototypes fixed.
            if readout_epochs > 0 and protonet.readout_type != "proto" and protonet.last_layer is not None:
                if optimizer is None:
                    raise RuntimeError("Readout optimizer has not been initialized.")

                self.model.train()

                if getattr(self.config.optimizer, "freeze_backbone", False):
                    protonet.features.eval()

                # Reuse the persistent local readout optimizer.
                for param, state in optimizer.state.items():
                    for key, value in state.items():
                        if torch.is_tensor(value) and value.ndim > 0:
                            state[key] = value.to(param.device)

                l1 = L1ReadoutLoss(class_specific=self.config.model.class_specific)
                coefs = self.config.loss
                train_loader = self.data.train_dataloader()

                for epoch in range(readout_epochs):
                    print(f"[postagg] client={self.client_id} readout epoch {epoch + 1}/{readout_epochs}")

                    for batch in train_loader:
                        x, y = batch[-2:]
                        x, y = x.to(device), y.to(device)

                        # Compute prototype activations without gradients.
                        with torch.no_grad():
                            _, distances = protonet.prototype_distances(x)
                            min_distances, _ = protonet.global_min_pool(distances)
                            activations = protonet.dist_2_sim(min_distances)

                        # Optimize only the readout weights.
                        optimizer.zero_grad(set_to_none=True)
                        logits = protonet.last_layer(activations)
                        loss = coefs.xent * F.cross_entropy(logits, y)

                        if coefs.l1 != 0:
                            loss += coefs.l1 * l1(protonet)

                        loss.backward()

                        if self.config.train.gradient_clip_norm is not None:
                            torch.nn.utils.clip_grad_norm_(
                                protonet.last_layer.parameters(), self.config.train.gradient_clip_norm,
                            )

                        optimizer.step()

        finally:
            # Keep persistent clients and optimizer states on CPU between trainings.
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                for state in optimizer.state.values():
                    for key, value in state.items():
                        if torch.is_tensor(value) and value.ndim > 0:
                            state[key] = value.cpu()

            self.model.cpu()

        # 3. Save the complete personalized model after push and readout optimization.
        self.save_personalized_checkpoint(checkpoint_path)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _readout_snapshot(self) -> dict[str, torch.Tensor]:
        """
        Clone all trainable readout parameters.
        Used as a runtime sanity check that warm/joint do not alter the
        classifier/readout.
        """
        last_layer = self.model.model.last_layer

        if last_layer is None:
            return {}
        return {name: parameter.detach().cpu().clone() for name, parameter in last_layer.named_parameters()}

    def _verify_readout_unchanged(self, before: dict[str, torch.Tensor], phase: str) -> None:
        after = self._readout_snapshot()

        if before.keys() != after.keys():
            raise RuntimeError(f"Readout parameter structure changed unexpectedly during phase={phase}.")

        for name, before_value in before.items():
            after_value = after[name]
            if not torch.equal(before_value, after_value):
                raise RuntimeError(
                    f"Readout parameter '{name}' changed during "
                    f"phase={phase} on client {self.client_id}. "
                    "This violates the MyTH-GM protocol."
                )

        print(f"[myth_gm] client={self.client_id} phase={phase} readout_unchanged=True")

    def _cleanup_trainer(self, trainer) -> None:
        """
        Detach the temporary Lightning Trainer without touching the persistent
        model/optimizer/scheduler objects.
        """
        for trainer_logger in trainer.loggers:
            finalize = getattr(trainer_logger, "finalize", None)
            if finalize is not None:
                finalize("success")

        self.model.trainer = None
        self.data.trainer = None

        del trainer

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _fit_phase(
        self,
        local_epochs: int,
        phase: str | None,
        checkpoint_path: str | Path | None = None,
        verify_readout_frozen: bool = False,
    ) -> None:
        """
        Run one training phase using the persistent ProtoLitModel.
        A fresh Lightning Trainer is created, but configure_optimizers() in
        ProtoLitModel does NOT recreate optimizer/scheduler objects once they
        already exist.
        """
        if local_epochs <= 0:
            raise ValueError(f"local_epochs must be > 0, got {local_epochs}.")
        readout_before = None

        if verify_readout_frozen:
            readout_before = self._readout_snapshot()

        trainer, _ = create_trainer(self.config, enable_logging=False, enable_checkpointing=False)

        install_local_fit_loop(
            trainer=trainer,
            config=self.config,
            data=self.data,
            local_epochs=local_epochs,
            phase=phase,
        )

        if getattr(self.config.train, "save_local_every", 0) > 0 and checkpoint_path is not None:
            trainer.fit_loop.local_checkpoint_dir = Path(checkpoint_path).parent

        # Clear possible projection-gap metadata left by a previous round.
        self.model.model._last_pre_push_projection_gaps = None

        trainer.fit(self.model, self.data)

        if readout_before is not None:
            self._verify_readout_unchanged(before=readout_before, phase=phase)

        if checkpoint_path is not None:

            checkpoint_path = Path(checkpoint_path)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(str(checkpoint_path), weights_only=True)

            projection_gap_path = (checkpoint_path.parent / "pre_push_projection_gaps.pt")
            projection_gaps = getattr(self.model.model,"_last_pre_push_projection_gaps", None)

            if projection_gaps is not None:
                torch.save(projection_gaps, projection_gap_path)

            elif projection_gap_path.exists():
                # Avoid accidentally reusing stale metadata if an experiment
                # directory is reused with push disabled.
                projection_gap_path.unlink()

        self._cleanup_trainer(trainer)

    def _train_baseline_round(
        self,
        round_index: int,
        local_epochs: int,
        warmup_epochs_first_round: int,
        checkpoint_path: Path,
    ) -> None:
        """
        Existing baseline PixPNet federated behavior.
        Intentionally kept separate from the MyTH path to avoid regressions.
        """
        self.config.optimizer.warmup_period = (warmup_epochs_first_round if round_index == 0 else 0)

        self._fit_phase(
            local_epochs=local_epochs, phase=None, checkpoint_path=checkpoint_path, verify_readout_frozen=False,
        )

    def _train_myth_gm_round(self, round_index: int, checkpoint_path: Path) -> None:
        """
        MyTH-GM-like local protocol.
        round 0:
            warm only
        round >= 1:
            joint
            then last-only
        No prototype push is performed here.
        """

        if round_index == 0:
            warm_epochs = self.config.train.warm_epochs
            print(
                f"[myth_gm][round {round_index}] "
                f"client={self.client_id} "
                f"phase=warm "
                f"epochs={warm_epochs}"
            )

            self._fit_phase(
                local_epochs=warm_epochs, phase="warm", checkpoint_path=checkpoint_path, verify_readout_frozen=True,
            )
            return

        joint_epochs = self.config.train.joint_epochs
        last_epochs = self.config.train.last_epochs

        print(
            f"[myth_gm][round {round_index}] "
            f"client={self.client_id} "
            f"phase=joint "
            f"epochs={joint_epochs}"
        )

        self._fit_phase(local_epochs=joint_epochs, phase="joint", checkpoint_path=None, verify_readout_frozen=True)

        print(f"[myth_gm][round {round_index}] client={self.client_id} phase=last epochs={last_epochs}")

        self._fit_phase(
            local_epochs=last_epochs, phase="last", checkpoint_path=checkpoint_path, verify_readout_frozen=False,
        )

    def train_round(
        self,
        round_index: int,
        local_epochs: int,
        warmup_epochs_first_round: int,
        checkpoint_path: str | Path,
        federation_mode: str = "baseline_pixpnet",
    ) -> Path:
        """
        Train one client for one communication round and save its final local
        checkpoint.
        """
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        alpha = getattr(self.config.train, "push_alpha", 0.0)
        beta = getattr(self.config.train, "push_beta", 0.0)
        if (alpha > 0 or beta > 0) and getattr(self.config.train, "post_aggregation_push", False):
            raise ValueError("Post-aggregation push is only supported with standard push (alpha=beta=0).")

        # Keep the global prototypes fixed throughout the local round for both push and FedProx loss.
        lambda_fed = getattr(self.config.loss, "lambda_fed", 0.0)
        if lambda_fed > 0 and getattr(self.config.train, "post_aggregation_push", False):
            raise ValueError("Prototype FedProx does not support post-aggregation push.")

        self.model.model._push_global_prototypes = None
        if round_index > 0 and (alpha > 0 or lambda_fed > 0):
            self.model.model._push_global_prototypes = self.model.model.prototype_vectors.detach().cpu().clone()

        if federation_mode == "baseline_pixpnet" or federation_mode in PARTIAL_AGGREGATION_MODES:
            self._train_baseline_round(
                round_index=round_index,
                local_epochs=local_epochs,
                warmup_epochs_first_round=warmup_epochs_first_round,
                checkpoint_path=checkpoint_path,
            )
        elif federation_mode == "myth_gm":
            self._train_myth_gm_round(round_index=round_index, checkpoint_path=checkpoint_path)
        elif federation_mode == "myth_pm":
            raise NotImplementedError("myth_pm local training is not implemented yet.")
        else:
            raise ValueError(f"Unknown federation mode: {federation_mode}")

        return checkpoint_path
