#!/usr/bin/env python3

# RUN:
# python scripts_federation/5_evaluate_federated.py -e logs/federated/NAME_EXPERIMENT_FOLDER --split val/test (val is default)

from __future__ import annotations

import argparse
import atexit
import copy
import gc
import os
import sys
import threading
from pathlib import Path
from statistics import fmean, pstdev

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixpnet.lightning.lightning_data import LitData
from pixpnet.utils import flatten_nested_dict, ns_to_nested_ns
from scripts_federation.training_utils import build_federated_model
from scripts_federation.aggregation_utils import PARTIAL_AGGREGATION_MODES


# =====================================================================
# OUTPUT CAPTURE
# =====================================================================

class TeeOutput:
    """

    Mirror stdout/stderr to both the terminal and the evaluation output file.

    """

    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self._started = False

    def start(self) -> None:
        if self._started:
            return

        sys.stdout.flush()
        sys.stderr.flush()

        self._stdout_fd = os.dup(sys.stdout.fileno())
        self._stderr_fd = os.dup(sys.stderr.fileno())
        self._read_fd, write_fd = os.pipe()
        self._output_file = self.output_path.open("wb", buffering=0)
        self._thread = threading.Thread(target=self._forward_output, daemon=True)
        self._thread.start()

        os.dup2(write_fd, sys.stdout.fileno())
        os.dup2(write_fd, sys.stderr.fileno())
        os.close(write_fd)
        self._started = True

    def _forward_output(self) -> None:
        while True:
            chunk = os.read(self._read_fd, 8192)
            if not chunk:
                break

            os.write(self._stdout_fd, chunk)
            self._output_file.write(chunk)

    def stop(self) -> None:
        if not self._started:
            return

        sys.stdout.flush()
        sys.stderr.flush()

        os.dup2(self._stdout_fd, sys.stdout.fileno())
        os.dup2(self._stderr_fd, sys.stderr.fileno())
        self._thread.join()

        os.close(self._read_fd)
        os.close(self._stdout_fd)
        os.close(self._stderr_fd)
        self._output_file.close()
        self._started = False


# =====================================================================
# CLI
# =====================================================================

def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate local and global federated prototype models.")
    parser.add_argument(
        "-e",
        "--experiment-dir",
        type=Path,
        required=True,
        help="Experiment directory containing saved configs and round directories.",
    )
    parser.add_argument("--num-workers", type=int, default=11, metavar="INT")
    parser.add_argument("--split", choices=["val", "test"], default="val", help="Evaluation split.")
    return parser.parse_args()


def load_saved_client_config(config_path: Path) -> argparse.Namespace:
    """

    Load local_client_config.yaml exactly as saved by 4_run_federated.py.

    """
    with config_path.open("r", encoding="utf-8") as file:
        config_dict = yaml.safe_load(file)

    if not isinstance(config_dict, dict):
        raise ValueError(f"Invalid saved client config: {config_path}")

    return ns_to_nested_ns(flatten_nested_dict(config_dict))


# =====================================================================
# DATA
# =====================================================================

def make_eval_loader(
    base_config: argparse.Namespace, client_id: int, client_root_template: str, num_workers: int, split: str
) -> DataLoader:
    """

    Build the local validation or test loader for one client.

    """
    if split not in ("val", "test"):
        raise ValueError(f"Invalid evaluation split: {split}")

    config = copy.deepcopy(base_config)
    config.dataset.root = client_root_template.format(client_id=client_id)
    config.dataset.needs_unaugmented = False

    data = LitData(config, num_workers=num_workers)
    data.setup()
    eval_dataset = data.val if split == "val" else data.test
    if eval_dataset is None or len(eval_dataset) == 0:
        raise ValueError(f"Empty or missing {split} dataset for client {client_id}.")

    return DataLoader(
        eval_dataset,
        batch_size=config.test.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=False,
    )


# =====================================================================
# CHECKPOINT LOADING
# =====================================================================

def load_local_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint


def load_global_state_dict(model: torch.nn.Module, state_dict_path: Path) -> None:
    state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    del state_dict


# =====================================================================
# EVALUATION
# =====================================================================

@torch.inference_mode()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, int]:
    """

    Return accuracy, mean cross-entropy and number of evaluation samples.

    """
    model.eval()

    correct = 0
    total = 0
    total_xent = 0.0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        result = model(x)
        logits = result["logits"]

        total_xent += F.cross_entropy(logits, y, reduction="sum").item()
        predictions = logits.argmax(dim=1)
        correct += (predictions == y).sum().item()
        total += y.size(0)

        del result
        del logits
        del predictions

    accuracy = correct / total
    mean_xent = total_xent / total
    return accuracy, mean_xent, total


def evaluate_preagg_personalized(
    model: torch.nn.Module,
    base_config: argparse.Namespace,
    experiment_root: Path,
    client_root_template: str,
    num_clients: int,
    num_rounds: int,
    num_workers: int,
    device: torch.device,
    federation_mode: str,
    split: str,
) -> None:
    """Evaluate complete pre-aggregation and personalized client checkpoints."""
    variants = ("preagg", "personalized")
    results = {variant: {r: [] for r in range(num_rounds)} for variant in variants}

    for client_id in range(num_clients):
        print(f"\n{'=' * 60}\n{split.upper()} CLIENT {client_id}\n{'=' * 60}")

        eval_loader = make_eval_loader(
            base_config=base_config,
            client_id=client_id,
            client_root_template=client_root_template,
            num_workers=num_workers,
            split=split,
        )

        for round_index in range(num_rounds):
            for variant in variants:
                checkpoint_path = (
                    experiment_root / f"round_{round_index:03d}" /
                    f"client_{client_id}" / f"local_{variant}.ckpt"
                )

                if not checkpoint_path.is_file():
                    raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

                load_local_checkpoint(model=model, checkpoint_path=checkpoint_path)
                accuracy, xent, _ = evaluate(model=model, loader=eval_loader, device=device)
                results[variant][round_index].append((accuracy, xent))

                print(
                    f"round {round_index:03d} | {variant} client {client_id} -> {split} client {client_id} | "
                    f"accuracy={accuracy:.4f} | xent={xent:.6f}"
                )

        del eval_loader
        gc.collect()

    mode_label = "MYTH-PM" if federation_mode == "myth_pm" else federation_mode.upper()
    print(f"\n{'=' * 60}\n{mode_label} ACCURACY SUMMARY ACROSS CLIENT {split.upper()} SETS\n{'=' * 60}")

    for round_index in range(num_rounds):
        for variant in variants:
            accuracies = [value[0] for value in results[variant][round_index]]
            xents = [value[1] for value in results[variant][round_index]]

            print(
                f"round {round_index:03d} | {variant} | "
                f"accuracy={fmean(accuracies):.4f} ± {pstdev(accuracies):.4f} | "
                f"xent={fmean(xents):.6f} ± {pstdev(xents):.6f}"
            )

# =====================================================================
# MAIN
# =====================================================================

def main() -> None:
    args = parse_cli()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    experiment_root = args.experiment_dir

    if not experiment_root.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_root}")

    output_path = experiment_root / f"evaluation_{args.split}.txt"
    tee = TeeOutput(output_path)
    tee.start()
    atexit.register(tee.stop)

    # -----------------------------------------------------------------
    # Saved federation configuration.
    # -----------------------------------------------------------------

    fed_config_path = experiment_root / "fed_config.yaml"
    if not fed_config_path.is_file():
        raise FileNotFoundError(f"Saved federation config not found: {fed_config_path}")

    with fed_config_path.open("r", encoding="utf-8") as file:
        fed_config = yaml.safe_load(file)

    federation_mode = fed_config.get("federation", {}).get("mode", "baseline_pixpnet")

    try:
        num_clients = int(fed_config["num-clients"])
        num_rounds = int(fed_config["num-rounds"])
        client_root_template = fed_config["client-root-template"]
    except KeyError as exc:
        raise KeyError(f"Missing required key in saved federation config {fed_config_path}: {exc.args[0]}") from exc

    # -----------------------------------------------------------------
    # Saved resolved local-model configuration.
    # -----------------------------------------------------------------

    client_config_path = experiment_root / "local_client_config.yaml"
    if not client_config_path.is_file():
        raise FileNotFoundError(f"Saved local client config not found: {client_config_path}")

    base_config = load_saved_client_config(client_config_path)
    local_model = getattr(base_config, "local_model", "pixpnet")

    print(f"Experiment: {experiment_root}")
    print(f"Evaluation split: {args.split}")
    print(f"Device: {device}")
    print(f"Local model: {local_model}")
    print(f"Clients: {num_clients}")
    print(f"Rounds: {num_rounds}")
    print(f"DataLoader workers: {args.num_workers}")

    # -----------------------------------------------------------------
    # Create ONE model and repeatedly replace its state_dict.
    # -----------------------------------------------------------------

    model_config = copy.deepcopy(base_config)
    model_config.dataset.root = client_root_template.format(client_id=0)
    model_config.dataset.needs_unaugmented = False
    model = build_federated_model(model_config).to(device)
    model.eval()

    if federation_mode == "myth_pm" or federation_mode in PARTIAL_AGGREGATION_MODES:
        evaluate_preagg_personalized(
            model=model,
            base_config=base_config,
            experiment_root=experiment_root,
            client_root_template=client_root_template,
            num_clients=num_clients,
            num_rounds=num_rounds,
            num_workers=args.num_workers,
            device=device,
            federation_mode=federation_mode,
            split=args.split,
        )

        print(f"\nSaved evaluation results to:\n{output_path}")
        tee.stop()
        return

    local_accuracies = {r: [] for r in range(num_rounds)}
    local_xents = {r: [] for r in range(num_rounds)}
    global_accuracies: dict[int, list[float]] = {round_index: [] for round_index in range(num_rounds)}
    global_xents: dict[int, list[float]] = {round_index: [] for round_index in range(num_rounds)}

    # =================================================================
    # EVALUATE CLIENT BY CLIENT
    # =================================================================

    for client_id in range(num_clients):
        print(
            f"\n"
            f"============================================================\n"
            f"{args.split.upper()} CLIENT {client_id}\n"
            f"============================================================"
        )

        eval_loader = make_eval_loader(
            base_config=base_config,
            client_id=client_id,
            client_root_template=client_root_template,
            num_workers=args.num_workers,
            split=args.split,
        )

        # ==============================================================
        # LOCAL MODELS
        # ==============================================================

        print("\nLOCAL MODELS")

        for round_index in range(num_rounds):
            checkpoint_path = (
                experiment_root / f"round_{round_index:03d}" / f"client_{client_id}" / "local_last.ckpt"
            )

            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Missing local checkpoint: {checkpoint_path}")

            load_local_checkpoint(model=model, checkpoint_path=checkpoint_path)
            accuracy, xent, _ = evaluate(model=model, loader=eval_loader, device=device)

            local_accuracies[round_index].append(accuracy)
            local_xents[round_index].append(xent)

            print(
                f"round {round_index:03d} | local client {client_id} -> {args.split} client {client_id} | "
                f"accuracy={accuracy:.4f} | xent={xent:.6f}"
            )

        # ==============================================================
        # GLOBAL MODELS
        # ==============================================================

        if federation_mode == "fedadapterproto":
            # Its server state is a regularization target, not a classifier.
            del eval_loader
            gc.collect()
            continue

        print("\nGLOBAL MODELS")

        for round_index in range(num_rounds):
            state_dict_path = experiment_root / f"round_{round_index:03d}" / "global.state_dict.pt"

            if not state_dict_path.is_file():
                raise FileNotFoundError(f"Missing global state_dict: {state_dict_path}")

            load_global_state_dict(model=model, state_dict_path=state_dict_path)
            accuracy, xent, _ = evaluate(model=model, loader=eval_loader, device=device)

            print(
                f"round {round_index:03d} | GLOBAL -> {args.split} client {client_id} | "
                f"accuracy={accuracy:.4f} | xent={xent:.6f}"
            )

            global_accuracies[round_index].append(accuracy)
            global_xents[round_index].append(xent)

        del eval_loader
        gc.collect()

    # =================================================================
    # LOCAL AND GLOBAL SUMMARY
    # =================================================================

    for model_type, accuracies_by_round, xents_by_round in (
        ("LOCAL", local_accuracies, local_xents),
        ("GLOBAL", global_accuracies, global_xents),
    ):
        if federation_mode == "fedadapterproto" and model_type == "GLOBAL":
            continue
        print(
            "\n"
            "============================================================\n"
            f"{model_type} ACCURACY SUMMARY ACROSS CLIENT {args.split.upper()} SETS\n"
            "============================================================"
        )

        for round_index in range(num_rounds):
            accuracies = accuracies_by_round[round_index]
            xents = xents_by_round[round_index]

            mean_accuracy = fmean(accuracies)
            std_accuracy = pstdev(accuracies)
            mean_xent = fmean(xents)
            std_xent = pstdev(xents)

            print(
                f"round {round_index:03d} | {model_type.lower()} accuracy = {mean_accuracy:.4f} ± {std_accuracy:.4f} | "
                f"xent = {mean_xent:.6f} ± {std_xent:.6f}"
            )

    print("\n" f"Saved evaluation results to:\n" f"{output_path}")
    tee.stop()


if __name__ == "__main__":
    main()
