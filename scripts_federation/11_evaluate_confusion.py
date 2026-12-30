#!/usr/bin/env python3

# RUN:
# python scripts_federation/11_evaluate_confusion.py -e logs/federated/NAME_EXPERIMENT_FOLDER --round 2 --split val/test (val is default)

"""Compare pre-aggregation and personalized checkpoints on each client's own evaluation set."""

from __future__ import annotations

import argparse
import copy
import gc
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixpnet.data import get_metadata
from pixpnet.lightning.lightning_data import LitData
from pixpnet.utils import flatten_nested_dict, ns_to_nested_ns
from scripts_federation.aggregation_utils import PARTIAL_AGGREGATION_MODES
from scripts_federation.training_utils import build_federated_model


@dataclass
class Evaluation:
    confusion: torch.Tensor
    xent: float

    @property
    def support(self) -> torch.Tensor:
        return self.confusion.sum(dim=1)

    @property
    def accuracy(self) -> float:
        return self.confusion.diag().sum().item() / self.confusion.sum().item()

    @property
    def recalls(self) -> list[float | None]:
        support = self.support.tolist()
        correct = self.confusion.diag().tolist()
        return [correct[i] / support[i] if support[i] else None for i in range(len(support))]

    @property
    def balanced_accuracy(self) -> float:
        # Macro-average over the classes present in this client's evaluation set.
        return fmean(recall for recall in self.recalls if recall is not None)


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local confusion matrices: preagg vs personalized, one FL round.")
    parser.add_argument("-e", "--experiment-dir", type=Path, required=True, help="Saved federated experiment directory.")
    parser.add_argument("--round", type=int, required=True, dest="round_index", help="Zero-based round index.")
    parser.add_argument("--num-workers", type=int, default=11)
    parser.add_argument("--split", choices=["val", "test"], default="val", help="Evaluation split.")
    return parser.parse_args()


def load_saved_client_config(config_path: Path) -> argparse.Namespace:
    with config_path.open("r", encoding="utf-8") as file:
        config_dict = yaml.safe_load(file)
    if not isinstance(config_dict, dict):
        raise ValueError(f"Invalid saved client config: {config_path}")
    return ns_to_nested_ns(flatten_nested_dict(config_dict))


def make_eval_loader(base_config: argparse.Namespace, client_id: int, root_template: str, num_workers: int, split: str) -> DataLoader:
    # Same local evaluation reconstruction used by 5_evaluate_federated.py.
    if split not in ("val", "test"):
        raise ValueError(f"Invalid evaluation split: {split}")
    config = copy.deepcopy(base_config)
    config.dataset.root = root_template.format(client_id=client_id)
    config.dataset.needs_unaugmented = False
    data = LitData(config, num_workers=num_workers)
    data.setup()
    eval_dataset = data.val if split == "val" else data.test
    if eval_dataset is None or len(eval_dataset) == 0:
        raise ValueError(f"Empty or missing {split} dataset for client {client_id}.")
    return DataLoader(
        eval_dataset, batch_size=config.test.batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0, drop_last=False,
    )


def load_local_checkpoint(model: torch.nn.Module, path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint


@torch.inference_mode()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> Evaluation:
    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)
    total_xent = 0.0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)["logits"]

        if logits.ndim != 2 or logits.shape[1] != num_classes:
            raise ValueError(f"Expected logits of shape [batch, {num_classes}], got {tuple(logits.shape)}")
        if ((targets < 0) | (targets >= num_classes)).any().item():
            raise ValueError("Evaluation labels are outside the expected class range.")

        predictions = logits.argmax(dim=1)
        total_xent += F.cross_entropy(logits, targets, reduction="sum").item()
        confusion += torch.bincount(targets * num_classes + predictions, minlength=num_classes**2).cpu().reshape(
            num_classes, num_classes
        )

    total = confusion.sum().item()
    if total == 0:
        raise ValueError("Empty local evaluation set: cannot compute confusion matrix.")
    return Evaluation(confusion=confusion, xent=total_xent / total)


def pct(value: float | None) -> str:
    return "N/A" if value is None else f"{100 * value:.2f}%"


def delta_pp(before: float | None, after: float | None) -> str:
    return "N/A" if before is None or after is None else f"{100 * (after - before):+.2f}"


def format_matrix(confusion: torch.Tensor, normalized: bool = False) -> list[str]:
    num_classes = confusion.shape[0]
    width = max(9, len(str(int(confusion.max().item()))) + 3)
    lines = ["True \\ Pred".ljust(15) + "".join(f"{i:>{width}}" for i in range(num_classes))]

    for class_id in range(num_classes):
        row = confusion[class_id].tolist()
        support = sum(row)
        if normalized:
            values = [f"{100 * value / support:.1f}%" if support else "N/A" for value in row]
        else:
            values = [str(value) for value in row]
        lines.append(f"{class_id:<15}" + "".join(f"{value:>{width}}" for value in values))
    return lines


def format_client_report(client_id: int, root_template: str, pre: Evaluation, post: Evaluation,
                         class_names: list[str], split: str) -> list[str]:
    if not torch.equal(pre.support, post.support):
        raise ValueError(f"Inconsistent {split}-set class counts for client {client_id}.")

    lines = [
        "", "=" * 100, f"CLIENT {client_id} -> {split.upper()} CLIENT {client_id}", "=" * 100,
        f"Client dataset root: {root_template.format(client_id=client_id)}",
        f"{split.upper()} samples: {int(pre.confusion.sum().item())}",
    ]

    for variant, result in (("PREAGG", pre), ("PERSONALIZED", post)):
        lines.extend([
            "", f"[{variant}]",
            f"Accuracy: {pct(result.accuracy)} | Balanced accuracy: {pct(result.balanced_accuracy)} "
            f"| Cross-entropy: {result.xent:.6f}",
            "Confusion matrix (counts; rows=true, columns=predicted):",
            *format_matrix(result.confusion),
            "Confusion matrix (row-normalized percentages):",
            *format_matrix(result.confusion, normalized=True),
        ])

    lines.extend([
        "", "[PER-CLASS COMPARISON: PREAGG -> PERSONALIZED]",
        "Delta recall is measured in percentage points (pp). Negative delta errors means improvement.",
        f"{'Class':<8} {'Name':<30} {'Support':>8} {'Recall pre':>12} {'Recall post':>12} {'Delta pp':>10} "
        f"{'Err% pre':>10} {'Err% post':>10} {'Errors pre':>11} {'Errors post':>12} {'Delta errors':>13}",
    ])

    for i, (before_recall, after_recall) in enumerate(zip(pre.recalls, post.recalls)):
        support = int(pre.support[i].item())
        pre_errors = support - int(pre.confusion[i, i].item())
        post_errors = support - int(post.confusion[i, i].item())
        pre_error_rate = None if before_recall is None else 1 - before_recall
        post_error_rate = None if after_recall is None else 1 - after_recall
        lines.append(
            f"{i:<8} {class_names[i]:<30} {support:>8} {pct(before_recall):>12} {pct(after_recall):>12} "
            f"{delta_pp(before_recall, after_recall):>10} {pct(pre_error_rate):>10} {pct(post_error_rate):>10} "
            f"{pre_errors:>11} {post_errors:>12} {post_errors - pre_errors:>+13}"
        )

    confusions = [
        (int(pre.confusion[i, j]), int(post.confusion[i, j]), i, j)
        for i in range(len(class_names)) for j in range(len(class_names))
        if i != j and (pre.confusion[i, j].item() or post.confusion[i, j].item())
    ]
    confusions.sort(key=lambda item: (-max(item[0], item[1]), -item[0], item[2], item[3]))
    lines.extend(["", "[MOST COMMON MISCLASSIFICATIONS: PREAGG -> PERSONALIZED]"])
    if not confusions:
        lines.append("No misclassifications in either checkpoint.")
    else:
        for pre_count, post_count, true_class, predicted_class in confusions:
            lines.append(
                f"True {true_class} -> Pred {predicted_class}: {pre_count:>5} -> {post_count:<5} "
                f"(delta={post_count - pre_count:+d})"
            )

    lines.extend([
        "", "[OVERALL CHANGE]",
        f"Accuracy:          {pct(pre.accuracy)} -> {pct(post.accuracy)} "
        f"(delta={delta_pp(pre.accuracy, post.accuracy)} pp)",
        f"Balanced accuracy: {pct(pre.balanced_accuracy)} -> {pct(post.balanced_accuracy)} "
        f"(delta={delta_pp(pre.balanced_accuracy, post.balanced_accuracy)} pp)",
    ])
    return lines


def build_report(experiment_root: Path, round_index: int, federation_mode: str, dataset_name: str,
                 root_template: str, class_names: list[str], results: dict[int, dict[str, Evaluation]], split: str) -> str:
    lines = [
        "FEDERATED CONFUSION REPORT — LOCAL -> LOCAL", "=" * 100,
        f"Experiment: {experiment_root}", f"Federation mode: {federation_mode}",
        f"Dataset: {dataset_name}", f"Evaluation split: {split}", f"Round: {round_index:03d} (zero-based)",
        f"Clients evaluated: {len(results)}", "Variants: local_preagg.ckpt, local_personalized.ckpt",
        "Class mapping: " + "; ".join(f"{i}={name}" for i, name in enumerate(class_names)),
        f"Balanced accuracy = mean recall over classes with support > 0 on the local {split} set.",
        "", "[SUMMARY BY CLIENT]",
        f"{'Client':<9} {('N ' + split):>8} {'Acc pre':>11} {'Acc post':>11} {'Delta pp':>10} "
        f"{'Bal pre':>11} {'Bal post':>11} {'Delta pp':>10}",
    ]

    for client_id, variants in results.items():
        pre, post = variants["preagg"], variants["personalized"]
        lines.append(
            f"{client_id:<9} {int(pre.confusion.sum()):>8} {pct(pre.accuracy):>11} {pct(post.accuracy):>11} "
            f"{delta_pp(pre.accuracy, post.accuracy):>10} {pct(pre.balanced_accuracy):>11} "
            f"{pct(post.balanced_accuracy):>11} {delta_pp(pre.balanced_accuracy, post.balanced_accuracy):>10}"
        )

    pre_acc = fmean(v["preagg"].accuracy for v in results.values())
    post_acc = fmean(v["personalized"].accuracy for v in results.values())
    pre_bal = fmean(v["preagg"].balanced_accuracy for v in results.values())
    post_bal = fmean(v["personalized"].balanced_accuracy for v in results.values())
    lines.append(
        f"{'MEAN':<9} {'':>8} {pct(pre_acc):>11} {pct(post_acc):>11} {delta_pp(pre_acc, post_acc):>10} "
        f"{pct(pre_bal):>11} {pct(post_bal):>11} {delta_pp(pre_bal, post_bal):>10}"
    )
    lines.append(f"MEAN is an unweighted arithmetic mean across clients (not pooled {split} accuracy).")

    for client_id, variants in results.items():
        lines.extend(format_client_report(client_id, root_template, variants["preagg"],
                                          variants["personalized"], class_names, split))
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_cli()
    experiment_root = args.experiment_dir
    if not experiment_root.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_root}")

    fed_config_path = experiment_root / "fed_config.yaml"
    client_config_path = experiment_root / "local_client_config.yaml"
    with fed_config_path.open("r", encoding="utf-8") as file:
        fed_config = yaml.safe_load(file)
    federation_mode = fed_config.get("federation", {}).get("mode", "baseline_pixpnet")
    is_fedadapter = federation_mode == "fedadapterproto"
    if federation_mode not in ("myth_pm", "fedadapterproto", *PARTIAL_AGGREGATION_MODES):
        raise ValueError(f"Expected a partial-aggregation mode with preagg/personalized checkpoints; got {federation_mode}")

    num_clients = int(fed_config["num-clients"])
    num_rounds = int(fed_config["num-rounds"])
    root_template = fed_config["client-root-template"]
    if not 0 <= args.round_index < num_rounds:
        raise ValueError(f"Round must be between 0 and {num_rounds - 1}, got {args.round_index}.")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be nonnegative.")

    round_dir = experiment_root / f"round_{args.round_index:03d}"
    if not round_dir.is_dir():
        raise FileNotFoundError(f"Missing round directory: {round_dir}")

    base_config = load_saved_client_config(client_config_path)
    metadata = get_metadata(base_config)
    num_classes = metadata.output_size
    class_names = list(metadata.label_names) if metadata.label_names else [f"class_{i}" for i in range(num_classes)]
    if len(class_names) != num_classes:
        raise ValueError(f"Expected {num_classes} class names, found {len(class_names)}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = copy.deepcopy(base_config)
    model_config.dataset.root = root_template.format(client_id=0)
    model_config.dataset.needs_unaugmented = False
    model = build_federated_model(model_config).to(device)
    model.eval()

    print(f"Experiment: {experiment_root} | Round: {args.round_index:03d} | Split: {args.split} | Device: {device}")
    results: dict[int, dict[str, Evaluation]] = {}
    for client_id in range(num_clients):
        print(f"Evaluating client {client_id}/{num_clients - 1} on its own {args.split} set...")
        loader = make_eval_loader(base_config, client_id, root_template, args.num_workers, args.split)
        results[client_id] = {}

        for variant in (("last",) if is_fedadapter else ("preagg", "personalized")):
            path = round_dir / f"client_{client_id}" / f"local_{variant}.ckpt"
            load_local_checkpoint(model, path)
            results[client_id][variant] = evaluate(model, loader, device, num_classes)
            print(f"  {variant:<12} accuracy={pct(results[client_id][variant].accuracy)}")

        del loader
        gc.collect()

    if is_fedadapter:
        lines = ["FEDADAPTERPROTO LOCAL CONFUSION REPORT", f"Round: {args.round_index:03d}",
                 f"Evaluation split: {args.split}",
                 "Class mapping: " + "; ".join(f"{i}={name}" for i, name in enumerate(class_names))]
        for client_id, variants in results.items():
            value = variants["last"]
            lines.extend([f"\nLOCAL CLIENT {client_id}",
                          f"Accuracy: {pct(value.accuracy)} | Balanced accuracy: {pct(value.balanced_accuracy)} | Cross-entropy: {value.xent:.6f}",
                          "Confusion matrix (rows=true, columns=predicted):", *format_matrix(value.confusion),
                          "Row-normalized percentages:", *format_matrix(value.confusion, normalized=True)])
        lines.append(f"\nMean client accuracy: {pct(fmean(v['last'].accuracy for v in results.values()))}")
        report = "\n".join(lines) + "\n"
    else:
        report = build_report(experiment_root, args.round_index, federation_mode, base_config.dataset.name,
                              root_template, class_names, results, args.split)
    output_path = round_dir / f"confusion_report_{args.split}.txt"
    output_path.write_text(report, encoding="utf-8")
    print(f"\nSaved confusion report to: {output_path}")


if __name__ == "__main__":
    main()
