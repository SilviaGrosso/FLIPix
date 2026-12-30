#!/usr/bin/env python3

#RUN:
# python scripts_federation/12_eval_local_only.py -e "$EXP" --split val/test (val is default)

from __future__ import annotations

import argparse
import atexit
import gc
import sys
from importlib import import_module
from pathlib import Path
from statistics import fmean, pstdev

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

eval_utils = import_module("scripts_federation.5_evaluate_federated")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate independently trained local models.")
    parser.add_argument("-e", "--experiment-dir", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=11)
    parser.add_argument("--split", choices=["val", "test"], default="val", help="Evaluation split.")
    args = parser.parse_args()

    experiment_root = args.experiment_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tee = eval_utils.TeeOutput(experiment_root / f"evaluation_local_only_{args.split}.txt")
    tee.start()
    atexit.register(tee.stop)

    print(f"Evaluation split: {args.split}")

    with (experiment_root / "fed_config.yaml").open("r", encoding="utf-8") as file:
        fed_config = yaml.safe_load(file)

    num_clients = int(fed_config["num-clients"])
    local_epochs = int(fed_config["local-epochs"])
    client_root_template = fed_config["client-root-template"]

    if int(fed_config["num-rounds"]) != 1:
        raise ValueError("Local-only evaluation expects a single training round.")

    base_config = eval_utils.load_saved_client_config(experiment_root / "local_client_config.yaml")
    model = eval_utils.build_federated_model(base_config).to(device)
    model.eval()

    save_every = getattr(base_config.train, "save_local_every", 0)
    epochs = {local_epochs}

    if save_every > 0:
        epochs.update(range(save_every, local_epochs, save_every))

    epochs = sorted(epochs)
    accuracies = {epoch: [] for epoch in epochs}
    xents = {epoch: [] for epoch in epochs}

    for client_id in range(num_clients):
        print(f"\n{'=' * 60}")
        print(f"LOCAL CLIENT {client_id}")
        print("=" * 60)

        eval_loader = eval_utils.make_eval_loader(base_config, client_id, client_root_template, args.num_workers, args.split)
        client_dir = experiment_root / "round_000" / f"client_{client_id}"

        for epoch in epochs:
            filename = "local_last.ckpt" if epoch == local_epochs else f"local_epoch_{epoch:03d}.ckpt"
            checkpoint_path = client_dir / filename

            eval_utils.load_local_checkpoint(model, checkpoint_path)
            accuracy, xent, _ = eval_utils.evaluate(model, eval_loader, device)

            accuracies[epoch].append(accuracy)
            xents[epoch].append(xent)

            print(f"epoch {epoch:03d} | accuracy={accuracy:.4f} | xent={xent:.6f}")

        del eval_loader
        gc.collect()

    print(f"\n{'=' * 60}")
    print(f"LOCAL ACCURACY SUMMARY ACROSS CLIENT {args.split.upper()} SETS")
    print("=" * 60)

    for epoch in epochs:
        mean_acc, std_acc = fmean(accuracies[epoch]), pstdev(accuracies[epoch])
        mean_xent, std_xent = fmean(xents[epoch]), pstdev(xents[epoch])

        print(f"epoch {epoch:03d} | accuracy={mean_acc:.4f} ± {std_acc:.4f} | xent={mean_xent:.6f} ± {std_xent:.6f}")

    tee.stop()


if __name__ == "__main__":
    main()
