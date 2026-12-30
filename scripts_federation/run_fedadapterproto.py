#!/usr/bin/env python3
"""Train FedAdapterProto on the benchmark's existing client folders."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixpnet.data import uses_explicit_splits
from pixpnet.utils import nested_ns_to_nested_dict
from scripts_federation.fedadapterproto import (
    FEDADAPTER_MODE, VENDOR_ROOT, FedAdapterProtoClient,
    aggregate_parameters, canonical_shared_state,
)
from scripts_federation.training_utils import load_protonet_config


def load_config(path):
    """Use ordinary local-model defaults; reject incompatible architecture options."""
    config = load_protonet_config(path, PROJECT_ROOT)
    if config.local_model != FEDADAPTER_MODE:
        raise ValueError("The local config must set local-model: fedadapterproto")
    if not uses_explicit_splits(config):
        raise ValueError("FedAdapterProto requires explicit EMOJI or CUB3 client train/val/test splits")
    if (config.model.feature_extractor != "resnet50" or config.model.feature_layer != "layer4"
            or config.model.prototype_kernel_size != 1
            or config.model.distance != "l2" or config.model.readout_type != "linear"
            or config.model.add_on_layers_type != "regular" or config.model.epsilon != 1e-4
            or not config.model.class_specific or not config.model.learn_prototypes):
        raise ValueError("FedAdapterProto supports ResNet50, learned class-specific 1x1 L2 prototypes and linear readout")
    if config.train.push_prototypes:
        raise ValueError("FedAdapterProto has no training-time push; set train.no-push-prototypes: true")
    if config.fedadapter.reduction_factor < 1 or config.fedadapter.reduction_factor > 256:
        raise ValueError("Adapter reduction factor must be between 1 and 256")
    if config.fedadapter.prox < 0 or config.train.batch_size < 1 or config.dataset.augment_factor < 1:
        raise ValueError("Invalid proximal coefficient, batch size or augmentation factor")
    if config.optimizer.name not in {"adam", "sgd"}:
        raise ValueError("FedAdapterProto supports adam and sgd")
    if config.seed is None:
        raise ValueError("Set an explicit local-model seed")
    from pixpnet.data import get_metadata
    if (config.model.num_prototypes < 1 or config.model.prototype_dim < 1
            or config.model.num_prototypes % get_metadata(config).output_size):
        raise ValueError("Prototype dimensions must be positive, with an equal number of prototypes per class")
    config.dataset.needs_unaugmented = False
    return config


def run(fed_config_path, *, device=None, num_workers=None):
    with Path(fed_config_path).open() as file:
        federation = yaml.safe_load(file)
    if federation.get("federation", {}).get("mode") != FEDADAPTER_MODE:
        raise ValueError("The federation config must set federation.mode: fedadapterproto")
    config = load_config(federation["config"])
    num_clients = int(federation["num-clients"])
    num_rounds = int(federation["num-rounds"])
    local_epochs = int(federation["local-epochs"])
    workers = int(federation.get("num-workers", 0) if num_workers is None else num_workers)
    if min(num_clients, num_rounds, local_epochs) < 1 or workers < 0:
        raise ValueError("Client/round/epoch counts must be positive and worker count nonnegative")
    template = federation["client-root-template"]
    if "{client_id}" not in template:
        raise ValueError("client-root-template must contain {client_id}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    root = Path(federation.get("output-root", "logs/federated")) / federation["experiment-name"]
    # Never mix stale rounds/checkpoints with a new run.
    root.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger("fedadapterproto")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(root / "training.log")
    logger.addHandler(handler)
    try:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        config.train.epochs = local_epochs
        config.dataset.root = template.format(client_id=0)
        federation["num-workers"] = workers
        federation["federation"]["global-model"] = False
        with (root / "fed_config.yaml").open("w") as file:
            yaml.safe_dump(federation, file, sort_keys=False)
        with (root / "local_client_config.yaml").open("w") as file:
            yaml.safe_dump(nested_ns_to_nested_dict(config), file, sort_keys=False)
        assignments = federation.get("assignments-json")
        if assignments:
            (root / "assignments.json").write_bytes(Path(assignments).read_bytes())
        metadata = {
            "upstream_reference": "berenslab/FedAdapterProto@2d37b3b56892e88d73c60e579729d41bd71938de",
            "implementation": "fed-adapter-pro-master (colleague adaptation)",
            "source_sha256": {name: hashlib.sha256((VENDOR_ROOT / name).read_bytes()).hexdigest()
                              for name in ("models/models.py", "update.py")},
            "parameter_snapshot": config.fedadapter.parameter_snapshot,
            "client_initialization": "independent adapters and heads, as in upstream",
            "communication": "server targets enter the next local loss; no hard broadcast or training-time push",
            "device": str(device),
        }
        (root / "baseline_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        clients = []
        for client_id in range(num_clients):
            local = copy.deepcopy(config)
            local.dataset.root = template.format(client_id=client_id)
            clients.append(FedAdapterProtoClient(client_id, local, workers, device, logger))
        prototypes, adapters = {}, {}
        for round_index in range(num_rounds):
            round_dir = root / f"round_{round_index:03d}"
            adapter_payloads, prototype_payloads, steps = [], [], []
            metrics = {}
            for client in clients:
                adapter, prototype, values = client.train_round(round_index, prototypes, adapters)
                client.save_checkpoint(round_dir / f"client_{client.client_id}" / "local_last.ckpt")
                adapter_payloads.append(adapter)
                prototype_payloads.append(prototype)
                steps.append(values["local_steps"])
                metrics[str(client.client_id)] = values
                logger.info("round=%d client=%d metrics=%s", round_index, client.client_id, values)
            prototypes = aggregate_parameters(prototype_payloads)
            sizes = [client.sample_count for client in clients]
            # These names preserve the upstream weighting implementations.
            # Its 'fednova' variants amount to step-weighted parameter averages.
            weights = {
                "simple_agg": None,
                "weighted_agg": sizes,
                "fednova_agg": steps,
                "fednova_weighted_agg": [n * s for n, s in zip(sizes, steps)],
            }[config.fedadapter.adapter_aggregation]
            adapters = aggregate_parameters(adapter_payloads, weights)
            torch.save(canonical_shared_state(prototypes, adapters), round_dir / "global_shared.pt")
            (round_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            print(f"FedAdapterProto: round {round_index + 1}/{num_rounds}", flush=True)
        print(f"Saved experiment: {root}")
        return root
    finally:
        logger.removeHandler(handler)
        handler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--fed-config", type=Path, required=True)
    parser.add_argument("--device", default=None, help="Default: CUDA when available, otherwise CPU")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    run(args.fed_config, device=args.device, num_workers=args.num_workers)


if __name__ == "__main__":
    main()
