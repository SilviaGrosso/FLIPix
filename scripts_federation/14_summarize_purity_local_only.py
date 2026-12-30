#!/usr/bin/env python3
# RUN: python scripts_federation/14_summarize_purity_local_only.py -e logs/federated/NAME_EXPERIMENT_FOLDER --split val/test (val is default)

import argparse
import sys
from importlib import import_module
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args(include_split=True):
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--experiment-dir", type=Path, required=True)
    if include_split:
        parser.add_argument("--split", choices=["val", "test"], default="val", help="Evaluation split.")
    return parser.parse_args()


def summarize(root, metric, reader, title, ylabel, ylim, decimals, suffix="", *, split=None):
    """Same population statistics as 7_/8_, indexed by local training epoch."""
    with (root / "fed_config.yaml").open("r", encoding="utf-8") as file:
        num_clients = int(yaml.safe_load(file)["num-clients"])

    split_suffix = f"_{split}" if split is not None else ""
    source_name = f"{metric}{split_suffix}.txt"
    output_dir = root / "explainability_local_only"
    sources = sorted(output_dir.glob(f"epoch_*/{source_name}"), key=lambda p: int(p.parent.name.split("_")[1]))
    if not sources:
        raise FileNotFoundError(f"No {source_name} found under {output_dir}")

    lines = [f"{title.upper()} SUMMARY", "Per client: mean ± std across prototypes.",
             "Per epoch: mean ± std across client means.", "Missing values are excluded, not replaced by zero.", ""]
    if split is not None:
        lines.insert(1, f"Evaluation split: {split}")
    plot_title = f"{title} across local training epochs"
    if split is not None:
        plot_title += f" ({split})"
    epochs, means, stds = [], [], []

    for path in sources:
        epoch = int(path.parent.name.split("_")[1])
        rows = reader(path)
        client_means = []
        lines.append(f"EPOCH {epoch:03d}")

        for client_id in range(num_clients):
            values = rows.get(("local", client_id))
            if values is None or not len(values):
                lines.append(f"Client {client_id}: NA")
                continue
            client_means.append(values.mean())
            lines.append(f"Client {client_id}: {values.mean():.{decimals}f}{suffix} ± {values.std():.{decimals}f}{suffix}")

        epochs.append(epoch)
        mean = float(np.mean(client_means)) if client_means else np.nan
        std = float(np.std(client_means)) if client_means else np.nan
        means.append(mean)
        stds.append(std)
        summary = f"{mean:.{decimals}f}{suffix} ± {std:.{decimals}f}{suffix}" if client_means else "NA"
        lines.extend([f"Across clients Local: {summary} ({len(client_means)}/{num_clients} clients)", ""])

    summary_path = output_dir / f"{metric}_summary{split_suffix}.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 5))
    if np.isfinite(means).any():
        ax.errorbar(epochs, means, yerr=stds, marker="o", capsize=4, label="Local")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No available measurements", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="Local training epoch", ylabel=ylabel, title=plot_title, ylim=ylim)
    ax.set_xticks(epochs)
    ax.tick_params(axis="x", labelrotation=45 if len(epochs) > 10 else 0)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = output_dir / f"{metric}_trend{split_suffix}.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVE] {summary_path}\n[SAVE] {plot_path}")


def main():
    reader = import_module("scripts_federation.7_summarize_purity").read_purity
    args = parse_args()
    summarize(args.experiment_dir, "purity", reader, "Prototype purity", "Prototype purity (%)", (0, 100), 1, "%",
              split=args.split)


if __name__ == "__main__":
    main()
