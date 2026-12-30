from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Sequence

import torch


# These tensors describe where a prototype was pushed inside a specific
# client's dataset. They are not meaningful after averaging client models.
LOCAL_PUSH_METADATA_KEYS = {"model.corresponding_sample_idxs", "model.min_fmap_idxs"}

# These buffers define the model structure and must be identical across clients.
STRUCTURAL_BUFFER_KEYS = {"model.prototype_class_identity", "model.ones"}

MYTH_PM_SHARED_KEYS = {"model.prototype_vectors", "model.last_layer.weight"}

PARTIAL_AGGREGATION_MODES = {
    "proto": ("model.prototype_vectors",),
    "proto_readout": ("model.prototype_vectors", "model.last_layer.weight"),
    "addon_proto_readout": ("model.add_on_layers", "model.prototype_vectors", "model.last_layer.weight"),
}

def select_shared_state_dict(state_dict, mode):
    prefixes = PARTIAL_AGGREGATION_MODES[mode]
    shared_state = {
        key: value for key, value in state_dict.items()
        if any(key == prefix or key.startswith(prefix + ".") for prefix in prefixes)
    }

    if "model.prototype_vectors" not in shared_state:
        raise ValueError(f"Missing prototype vectors for federation.mode={mode}")

    return shared_state

def _normalise_weights(
    num_clients: int,
    weights: Sequence[float] | None,
) -> list[float]:
    if weights is None:
        return [1.0 / num_clients] * num_clients

    if len(weights) != num_clients:
        raise ValueError(
            f"Expected {num_clients} FedAvg weights, got {len(weights)}."
        )

    total = float(sum(weights))
    if total <= 0:
        raise ValueError("FedAvg weights must have a positive sum.")

    return [float(weight) / total for weight in weights]


def _validate_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
) -> None:
    if not state_dicts:
        raise ValueError("No client state_dicts were provided.")

    reference_keys = list(state_dicts[0].keys())

    for client_id, state_dict in enumerate(state_dicts[1:], start=1):
        if list(state_dict.keys()) != reference_keys:
            raise ValueError(
                f"Client {client_id} has different state_dict keys."
            )

        for key in reference_keys:
            if state_dict[key].shape != state_dicts[0][key].shape:
                raise ValueError(
                    f"Shape mismatch for key '{key}' in client {client_id}: "
                    f"{tuple(state_dict[key].shape)} != "
                    f"{tuple(state_dicts[0][key].shape)}"
                )


def fedavg_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> OrderedDict[str, torch.Tensor]:
    """
    Compute FedAvg over complete Lightning state_dicts.

    Floating tensors, including trainable parameters and floating BatchNorm
    buffers, are averaged.

    Integer/non-floating buffers are copied from client 0. Client-local push
    metadata is reset to -1 because it refers to private local datasets.
    """
    _validate_state_dicts(state_dicts)
    norm_weights = _normalise_weights(len(state_dicts), weights)

    averaged = OrderedDict()

    for key in state_dicts[0]:
        tensors = [state_dict[key].detach().cpu() for state_dict in state_dicts]
        reference = tensors[0]

        if key in LOCAL_PUSH_METADATA_KEYS:
            averaged[key] = torch.full_like(reference, fill_value=-1)
            continue

        if key in STRUCTURAL_BUFFER_KEYS:
            for client_id, tensor in enumerate(tensors[1:], start=1):
                if not torch.equal(reference, tensor):
                    raise ValueError(
                        f"Structural buffer '{key}' differs in client "
                        f"{client_id}."
                    )
            averaged[key] = reference.clone()
            continue

        if reference.is_floating_point() or reference.is_complex():
            accumulator = torch.zeros_like(reference)
            for weight, tensor in zip(norm_weights, tensors):
                accumulator.add_(tensor, alpha=weight)
            averaged[key] = accumulator
            continue

        # Example: BatchNorm num_batches_tracked.
        # It is bookkeeping rather than a learnable floating statistic.
        averaged[key] = reference.clone()

    return averaged


def load_client_checkpoints(
    checkpoint_paths: Iterable[str | Path],
) -> list[dict]:
    checkpoints = []

    for path in checkpoint_paths:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing client checkpoint: {path}")

        checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

        checkpoint.pop("optimizer_states", None)
        checkpoint.pop("lr_schedulers", None)

        checkpoints.append(checkpoint)

    return checkpoints


def aggregate_checkpoints(
    checkpoint_paths: Sequence[str | Path],
    output_checkpoint_path: str | Path,
    output_state_dict_path: str | Path,
    weights: Sequence[float] | None = None,
) -> tuple[Path, Path]:
    """
    Aggregate local Lightning checkpoints and save:

    1. a global Lightning-like checkpoint;
    2. the plain global state_dict.

    Optimizer and scheduler states are deliberately not aggregated. Each client
    keeps its own optimizer and scheduler state locally.
    """
    checkpoints = load_client_checkpoints(checkpoint_paths)
    state_dicts = [checkpoint["state_dict"] for checkpoint in checkpoints]

    global_state_dict = fedavg_state_dicts(
        state_dicts=state_dicts,
        weights=weights,
    )

    global_checkpoint = checkpoints[0]
    global_checkpoint["state_dict"] = global_state_dict

    # The global checkpoint represents only the aggregated model.
    # Optimizer/scheduler states remain private and client-specific.
    global_checkpoint["optimizer_states"] = []
    global_checkpoint["lr_schedulers"] = []

    del state_dicts
    del checkpoints[1:]

    output_checkpoint_path = Path(output_checkpoint_path)
    output_state_dict_path = Path(output_state_dict_path)

    output_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    output_state_dict_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(global_checkpoint, output_checkpoint_path)
    torch.save(global_state_dict, output_state_dict_path)

    return output_checkpoint_path, output_state_dict_path

def aggregate_myth_pm_checkpoints(
    checkpoint_paths: Sequence[str | Path],
    output_state_dict_path: str | Path,
) -> dict[str, torch.Tensor]:
    """Equal-weight averaging of the shared MyTH-PM parameters."""
    checkpoints = load_client_checkpoints(checkpoint_paths)

    shared_states = [
        {key: checkpoint["state_dict"][key] for key in MYTH_PM_SHARED_KEYS}
        for checkpoint in checkpoints
    ]

    shared_state = fedavg_state_dicts(shared_states)

    output_state_dict_path = Path(output_state_dict_path)
    output_state_dict_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(shared_state, output_state_dict_path)

    return shared_state

def aggregate_partial_checkpoints(checkpoint_paths, output_state_dict_path, mode, weights=None):
    checkpoints = load_client_checkpoints(checkpoint_paths)
    shared_states = [select_shared_state_dict(ckpt["state_dict"], mode) for ckpt in checkpoints]

    shared_state = fedavg_state_dicts(state_dicts=shared_states, weights=weights)

    output_state_dict_path = Path(output_state_dict_path)
    output_state_dict_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(shared_state, output_state_dict_path)

    return shared_state
