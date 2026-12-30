"""FedAdapterProto compatibility layer; training stays in the colleague's fork.

No generic ``models``/``utils`` imports or sys.path changes: the nested checkout
is loaded under a private namespace. Saved weights use the same canonical
``model.*`` names as the other prototype models, without duplicating tensors.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


VENDOR_ROOT = Path(__file__).resolve().parents[1] / "fed-adapter-pro-master" / "lib"
VENDOR_PACKAGE = "_pixpnet_fedadapterproto"
FEDADAPTER_MODE = "fedadapterproto"


def vendor_module(name):
    """Import only the required part of the nested checkout."""
    if VENDOR_PACKAGE not in sys.modules:
        package = types.ModuleType(VENDOR_PACKAGE)
        package.__path__ = [str(VENDOR_ROOT)]
        sys.modules[VENDOR_PACKAGE] = package
    if name == "models":
        module_name = VENDOR_PACKAGE + ".networks"
        if module_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(module_name, VENDOR_ROOT / "models" / "models.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        return sys.modules[module_name]
    return importlib.import_module(VENDOR_PACKAGE + "." + name)


def native_args(config, *, num_classes, pretrained=False):
    method = config.fedadapter
    return SimpleNamespace(
        seed=config.seed,
        num_classes=num_classes,
        proto_shape=(config.model.num_prototypes, config.model.prototype_dim, 1, 1),
        proto_activation=config.model.prototype_activation,
        red_factor=method.reduction_factor,
        init_weight_adapter=config.model.init_weights,
        init_weight_proto=config.model.init_weights,
        fine_tune=not config.optimizer.freeze_backbone,
        pretrained=pretrained,
        optimizer=config.optimizer.name,
        lr=config.optimizer.lr,
        momentum=config.optimizer.momentum,
        weight_decay=config.optimizer.weight_decay,
        prox=method.prox,
        use_prox=method.use_prox,
        parameter_snapshot=method.parameter_snapshot,
        train_ep=config.train.epochs,
        verbose=0,
    )


class FedAdapterProtoNet(nn.Module):
    """Expose the native ResNet's existing modules through the ProtoNet API.

    The native forward intentionally omits ResNet's maxpool after conv1. Keep
    that behavior here; using an ordinary torchvision feature extractor would
    change predictions and distance-map geometry.
    """

    def __init__(self, native):
        super().__init__()
        head = native.prototype_layer
        self.features = native.base_model
        self.adapters = native.adapters
        self.add_on_layers = head.add_on_layers
        self.prototype_vectors = head.prototypes
        self.ones = head.ones
        self.last_layer = head.last_layer
        self.register_buffer("prototype_class_identity", head.prototype_class_identity)
        self.prototype_shape = tuple(head.prototype_shape)
        self.num_prototypes = head.num_prototypes
        self.num_classes = head.num_classes
        self.prototype_kernel_size = self.prototype_layer_stride = 1
        self.distance = "l2"
        self.readout_type = "linear"
        self.class_specific = True
        self.epsilon = head.epsilon
        self.prototype_activation = head.prototype_activation_function
        # Evaluation-only nearest-patch search; these are not real push indices.
        self.register_buffer("corresponding_sample_idxs", torch.full((self.num_prototypes,), -1), persistent=False)
        self.register_buffer("min_fmap_idxs", torch.full((self.num_prototypes, 4), -1), persistent=False)

    def conv_features(self, images):
        net = self.features
        features = net.relu(net.bn1(net.conv1(images)))
        for name in ("layer1", "layer2", "layer3", "layer4"):
            features = self.adapters[name](getattr(net, name)(features))
        return self.add_on_layers(features)

    def prototype_distances(self, images):
        features = self.conv_features(images)
        squared = F.conv2d(features.square(), self.ones)
        cross = F.conv2d(features, self.prototype_vectors)
        norms = self.prototype_vectors.square().sum((1, 2, 3)).view(-1, 1, 1)
        return features, F.relu(squared + (-2 * cross + norms))

    def push_forward(self, images):
        return self.prototype_distances(images)

    def dist_2_sim(self, distances):
        if self.prototype_activation == "log":
            return torch.log((distances + 1) / (distances + self.epsilon))
        return -distances

    def forward(self, images, return_features=False):
        features, distances = self.prototype_distances(images)
        minimum, positions = distances.flatten(2).min(dim=2)
        similarities = self.dist_2_sim(minimum)
        output = {
            "logits": self.last_layer(similarities),
            "distances": distances,
            "min_distances": minimum,
            "min_dist_idxs": positions,
            "max_similarities": similarities,
        }
        if return_features:
            output["features"] = features
        return output

    def pixel_space_upscale(self, image, distances):
        if distances.ndim == 4:
            if distances.shape[0] != 1:
                raise ValueError("Heatmap upsampling expects one image")
            distances = distances[0]
        return F.interpolate(self.dist_2_sim(distances)[None], image.shape[-2:], mode="bicubic")[0]


class FedAdapterProtoModel(nn.Module):
    def __init__(self, config, *, pretrained=False, native_model=None, num_classes=None):
        super().__init__()
        if native_model is None:
            if num_classes is None:
                from pixpnet.data import get_metadata
                num_classes = get_metadata(config).output_size
            args = native_args(config, num_classes=num_classes, pretrained=pretrained)
            native_model = vendor_module("models").ResNet(args)
        self.model = FedAdapterProtoNet(native_model)

    @property
    def device(self):
        return self.model.prototype_vectors.device

    def forward(self, images, **kwargs):
        return self.model(images, **kwargs)


class FedAdapterProtoClient:
    """Fixed benchmark loaders plus the fork's native local loss/update loop."""

    def __init__(self, client_id, config, num_workers, device, logger):
        from pixpnet.data import get_datasets, get_metadata

        self.client_id = client_id
        self.config = config
        self.device = device
        self.logger = logger
        self.args = native_args(config, num_classes=get_metadata(config).output_size,
                                pretrained=config.model.pretrained)
        self.args.device = str(device)
        train, val, test = get_datasets(config)
        if not len(train) or val is None or not len(val) or not len(test):
            raise ValueError(f"Client {client_id} needs nonempty fixed train, val and test splits")
        self.sample_count = len(train.dataset)  # Do not count augmentation repeats.
        loader_options = dict(batch_size=config.train.batch_size, num_workers=num_workers)
        self.trainloader = DataLoader(train, shuffle=True, drop_last=False, **loader_options)
        self.validloader = DataLoader(val, shuffle=False, drop_last=False, **loader_options)
        self.native = vendor_module("models").ResNet(self.args)

    def train_round(self, round_index, global_prototypes, global_adapters):
        self.native.to(self.device)
        local = vendor_module("update").LocalUpdate(
            self.args, self.logger, trainloader=self.trainloader, validloader=self.validloader,
        )
        result = local.train_local(self.client_id, global_prototypes, global_adapters, self.native, round_index)
        # train_local restores the selected checkpoint in self.native.
        self.native.cpu()
        payloads = []
        for collection in (result[5], result[6]):
            payloads.append({key: values[0].detach().cpu().clone() for key, values in collection.items()})
        metrics = {"train_accuracy": result[2], "val_loss": result[3], "val_accuracy": result[4],
                   "local_steps": int(result[7]),
                   **{key: value for key, value in result[1].items() if isinstance(value, (int, float))}}
        return payloads[0], payloads[1], metrics

    def save_checkpoint(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        wrapped = FedAdapterProtoModel(self.config, native_model=self.native)
        state = {key: value.detach().cpu().clone() for key, value in wrapped.state_dict().items()}
        torch.save({"state_dict": state}, path)


def aggregate_parameters(payloads, weights=None):
    """Average matching payloads; structural tensors must agree exactly."""
    if not payloads or any(set(p) != set(payloads[0]) for p in payloads):
        raise ValueError("Client communication payloads must have identical keys")
    weights = [1.0] * len(payloads) if weights is None else weights
    if len(weights) != len(payloads) or any(w <= 0 for w in weights):
        raise ValueError("Aggregation weights must be positive and match clients")
    total = sum(weights)
    output = {}
    for key, value in payloads[0].items():
        structural = key.endswith(("prototype_class_identity", "ones")) or not value.is_floating_point()
        if structural:
            if any(not torch.equal(p[key], value) for p in payloads[1:]):
                raise ValueError(f"Clients disagree on structural tensor {key}")
            output[key] = value.clone()
        else:
            output[key] = sum(p[key] * (weight / total) for p, weight in zip(payloads, weights))
    return output


def canonical_shared_state(prototypes, adapters):
    """For checkpoint-only prototype analysis, never a complete global classifier."""
    names = {"prototypes": "prototype_vectors", "prototype_class_identity": "prototype_class_identity",
             "ones": "ones"}
    state = {}
    for key, value in prototypes.items():
        name = key.removeprefix("prototype_layer.")
        state["model." + names.get(name, name)] = value
    state.update({"model.adapters." + key: value for key, value in adapters.items()})
    return state
