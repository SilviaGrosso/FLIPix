#!/usr/bin/env python3
"""
Prototype analysis for federated PixPNet: usage, distances, and latent PCA.
For analysis of all rounds and clients, run:
    python scripts_federation/9_prototype_analysis.py -e logs/federated/NAME_EXP --split val/test (val is default)
Specific rounds/clients:
    python scripts_federation/9_prototype_analysis.py -e logs/federated/NAME_EXP --round x x --clients x x
"""

from __future__ import annotations

import argparse
import copy
import sys
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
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


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze federated PixPNet prototypes.")
    parser.add_argument("-e", "--experiment-dir", type=Path, required=True)
    parser.add_argument("--round", type=int, nargs="+", default=None, help="Default: all rounds.")
    parser.add_argument("--clients", type=int, nargs="+", default=None, help="Default: all clients.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--split", choices=["val", "test"], default="val", help="Evaluation split.")
    return parser.parse_args()


def load_config(path):
    with path.open("r", encoding="utf-8") as file:
        return ns_to_nested_ns(flatten_nested_dict(yaml.safe_load(file)))


def make_eval_loader(config, client_id, template, num_workers, split):
    if split not in ("val", "test"):
        raise ValueError(f"Invalid evaluation split: {split}")
    config = copy.deepcopy(config)
    config.dataset.root = template.format(client_id=client_id)
    config.dataset.needs_unaugmented = False

    data = LitData(config, num_workers=num_workers)
    data.setup()
    eval_dataset = data.val if split == "val" else data.test
    if eval_dataset is None or len(eval_dataset) == 0:
        raise ValueError(f"Empty or missing {split} dataset for client {client_id}.")

    return DataLoader(
        eval_dataset, batch_size=config.test.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=False,
    )


def load_state_dict(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint


def load_model(model, path):
    state_dict = load_state_dict(path)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return state_dict


def checkpoint_paths(round_dir, client_id, is_full, mode=None):
    client_dir = round_dir / f"client_{client_id}"

    if mode == "fedadapterproto":
        return client_dir / "local_last.ckpt", None

    if is_full:
        return client_dir / "local_last.ckpt", round_dir / "global.state_dict.pt"

    return client_dir / "local_preagg.ckpt", client_dir / "local_personalized.ckpt"


def shared_checkpoint_path(round_dir, is_full):
    return round_dir / ("global.state_dict.pt" if is_full else "global_shared.pt")


def analysis_selection(rounds, client_ids):
    return f"Rounds: {','.join(map(str, rounds))}\nClients: {','.join(map(str, client_ids))}\n"


def outputs_current(paths, sources):
    if not all(path.is_file() and path.stat().st_size > 0 for path in paths):
        return False
    return (all(path.is_file() for path in sources)
            and min(path.stat().st_mtime_ns for path in paths) >= max(path.stat().st_mtime_ns for path in sources))


@torch.inference_mode()
def analyze_model(model, loader, device):
    """Compute own-class contribution, dominance, and one PCA patch per image."""
    protonet = model.model

    if protonet.prototype_kernel_size != 1:
        raise ValueError("This script requires prototype_kernel_size=1.")

    n_protos = protonet.num_prototypes
    n_classes = protonet.num_classes
    proto_classes = protonet.prototype_class_identity.argmax(dim=1)
    proto_indices = torch.arange(n_protos, device=device)

    if protonet.readout_type == "sparse":
        weights = protonet.last_layer.weight.flatten()
    elif protonet.readout_type == "linear":
        weights = protonet.last_layer.weight[proto_classes, proto_indices]
    elif protonet.readout_type == "proto":
        # GroupedSum: each own-class prototype contributes its similarity with implicit weight 1.
        weights = torch.ones(n_protos, device=device)
    else:
        raise ValueError(f"Unsupported readout type: {protonet.readout_type}")

    contribution_sum = torch.zeros(n_protos, device=device)
    class_counts = torch.zeros(n_protos, device=device)
    dominant_counts = torch.zeros(n_protos, device=device)
    correct_class_counts = torch.zeros(n_classes, device=device)

    features_all = []
    labels_all = []
    predictions_all = []

    model.eval()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        output = protonet(x, return_features=True)
        activations = output["max_similarities"]
        logits = output["logits"]
        feature_maps = output["features"]
        predictions = logits.argmax(dim=1)

        contributions = activations * weights[None, :]

        # Mean contribution over all evaluation images of the prototype's class.
        class_mask = y[:, None] == proto_classes[None, :]
        contribution_sum += (contributions * class_mask).sum(dim=0)
        class_counts += class_mask.sum(dim=0)

        # Most influential prototype of the predicted class.
        valid = proto_classes[None, :] == predictions[:, None]
        best_proto = contributions.masked_fill(~valid, -torch.inf).argmax(dim=1)

        correct = predictions == y
        dominant_counts += torch.bincount(best_proto[correct], minlength=n_protos)
        correct_class_counts += torch.bincount(y[correct], minlength=n_classes)

        # Same decision-driving latent patch selection as script 11.
        positions = output["min_dist_idxs"].gather(1, best_proto[:, None]).squeeze(1)
        batch_size, channels, height, width = feature_maps.shape

        if tuple(protonet.prototype_vectors.shape) != (n_protos, channels, 1, 1):
            raise ValueError("Prototype and feature-map dimensions do not match.")

        row_idx = torch.div(positions, width, rounding_mode="floor")
        col_idx = positions.remainder(width)
        batch_idx = torch.arange(batch_size, device=device)

        patches = feature_maps[batch_idx, :, row_idx, col_idx]

        features_all.append(patches.cpu().numpy())
        labels_all.append(y.cpu().numpy())
        predictions_all.append(predictions.cpu().numpy())

    if not features_all:
        raise ValueError("Empty evaluation dataset.")

    if (class_counts == 0).any():
        raise ValueError("At least one prototype class is absent from the evaluation set.")

    dominance = 100 * dominant_counts / correct_class_counts[proto_classes].clamp_min(1)

    return {
        "patches": np.concatenate(features_all),
        "labels": np.concatenate(labels_all),
        "predictions": np.concatenate(predictions_all),
        "prototypes": protonet.prototype_vectors.detach().flatten(start_dim=1).cpu().numpy().copy(),
        "proto_classes": proto_classes.cpu().numpy(),
        "contribution": (contribution_sum / class_counts).cpu().numpy(),
        "dominant_pct": dominance.cpu().numpy(),
    }


# =====================================================================
# LATENT PCA — adapted from 11_visualize_latent_pca.py
# =====================================================================

def fit_shared_pca(first, second):
    joined = np.concatenate(
        [first["patches"], second["patches"], first["prototypes"], second["prototypes"]], axis=0
    ).astype(np.float64)

    center = joined.mean(axis=0)
    _, singular_values, vt = np.linalg.svd(joined - center, full_matrices=False)

    basis = vt[:2].T
    explained = singular_values[:2] ** 2 / np.sum(singular_values ** 2)

    projected = {}
    for name, data in (("first", first), ("second", second)):
        projected[name] = {
            "patch_xy": (data["patches"] - center) @ basis,
            "proto_xy": (data["prototypes"] - center) @ basis,
        }

    return projected, explained


def draw_pca_panel(ax, data, coords, title, class_names, colors, xlim, ylim):
    labels = data["labels"]
    predictions = data["predictions"]
    correct = labels == predictions

    for class_id, class_name in enumerate(class_names):
        good = (labels == class_id) & correct
        bad = (labels == class_id) & ~correct

        ax.scatter(
            *coords["patch_xy"][good].T, s=13, alpha=0.42,
            color=colors[class_id], label=f"{class_name} (correct)", rasterized=True,
        )

        if bad.any():
            ax.scatter(
                *coords["patch_xy"][bad].T, s=24, alpha=0.75,
                color=colors[class_id], marker="x", label=f"{class_name} (wrong)", rasterized=True,
            )

    for proto_id, (px, py) in enumerate(coords["proto_xy"]):
        class_id = int(data["proto_classes"][proto_id])

        ax.scatter(
            px, py, s=230, marker="*", color=colors[class_id],
            edgecolors="black", linewidths=0.9, zorder=5,
        )
        ax.annotate(
            f"P{proto_id + 1}", (px, py), xytext=(5, 5),
            textcoords="offset points", fontsize=8, fontweight="bold",
        )

    ax.set(
        title=f"{title} | accuracy={correct.mean():.3f}",
        xlabel="PC1", ylabel="PC2", xlim=xlim, ylim=ylim,
    )
    ax.grid(alpha=0.18)


def save_pca_comparison(client_id, first, second, titles, class_names, output_path, split):
    projected, explained = fit_shared_pca(first, second)

    points = np.concatenate(
        [projected[variant][key] for variant in ("first", "second") for key in ("patch_xy", "proto_xy")],
        axis=0,
    )

    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    padding = np.maximum((maximum - minimum) * 0.07, 0.05)

    xlim = (minimum[0] - padding[0], maximum[0] + padding[0])
    ylim = (minimum[1] - padding[1], maximum[1] + padding[1])

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7), sharex=True, sharey=True)

    draw_pca_panel(axes[0], first, projected["first"], titles[0], class_names, colors, xlim, ylim)
    draw_pca_panel(axes[1], second, projected["second"], titles[1], class_names, colors, xlim, ylim)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(handles), 4), fontsize=9)

    fig.suptitle(
        f"Client {client_id} | {split.upper()} | joint PCA | PC1 {explained[0]:.1%}, PC2 {explained[1]:.1%}"
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_local_pca(client_id, data, class_names, output_path, split):
    """One client model; do not manufacture a post-aggregation classifier."""
    points = np.concatenate([data["patches"], data["prototypes"]]).astype(np.float64)
    center = points.mean(axis=0)
    _, singular, vt = np.linalg.svd(points - center, full_matrices=False)
    basis = vt[:2].T
    coords = {"patch_xy": (data["patches"] - center) @ basis,
              "proto_xy": (data["prototypes"] - center) @ basis}
    projected = (points - center) @ basis
    low, high = projected.min(axis=0), projected.max(axis=0)
    padding = np.maximum((high - low) * 0.07, 0.05)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(7, 5.7))
    draw_pca_panel(ax, data, coords, "Local", class_names, colors,
                   (low[0] - padding[0], high[0] + padding[0]),
                   (low[1] - padding[1], high[1] + padding[1]))
    ax.legend(fontsize=8)
    explained = singular[:2] ** 2 / max(float(np.sum(singular ** 2)), np.finfo(float).eps)
    fig.suptitle(f"Client {client_id} | {split.upper()} | PC1 {explained[0]:.1%}, PC2 {explained[1]:.1%}")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# PROTOTYPE CONTRIBUTIONS — TXT
# =====================================================================

def write_usage_table(file, title, client_ids, results, proto_classes, class_names):
    cell_width = 22

    file.write(f"\n{title}\n")
    file.write("Each cell = mean contribution (dominant %)\n")
    file.write(f"{'Proto':<12}" + "".join(f"{'Client ' + str(c):>{cell_width}}" for c in client_ids) + "\n")
    file.write("-" * (12 + cell_width * len(client_ids)) + "\n")

    last_class = None

    for proto_id, class_id in enumerate(proto_classes):
        if class_id != last_class:
            file.write(f"\n[{class_names[int(class_id)]}]\n")
            last_class = class_id

        row = f"P{proto_id + 1:<11}"

        for client_id in client_ids:
            result = results[client_id]
            contribution = float(result["contribution"][proto_id])
            dominance = float(result["dominant_pct"][proto_id])
            cell = f"{contribution:+.4f} ({dominance:.1f}%)"
            row += f"{cell:>{cell_width}}"

        file.write(row + "\n")


def write_usage_summary(file, client_ids, results, proto_classes, round_index, variant="POST"):
    file.write(f"\nFINAL ROUND {round_index:03d} — POSSIBLE LOW-USE PROTOTYPES ({variant})\n")
    file.write(
        "Rule: dominant < 5% and absolute mean contribution < 10% "
        "of the largest absolute contribution in the same class.\n"
    )

    for client_id in client_ids:
        result = results[client_id]
        low_use = []

        for class_id in np.unique(proto_classes):
            indices = np.flatnonzero(proto_classes == class_id)
            max_contribution = np.abs(result["contribution"][indices]).max()

            for proto_id in indices:
                contribution = abs(result["contribution"][proto_id])
                dominance = result["dominant_pct"][proto_id]

                if max_contribution < 1e-8 or (
                    dominance < 5 and contribution < 0.1 * max_contribution
                ):
                    low_use.append(f"P{proto_id + 1}")

        file.write(f"Client {client_id}: {', '.join(low_use) if low_use else 'none'}\n")

    file.write("This is a screening heuristic, not proof that a prototype is unused.\n")


# =====================================================================
# PROTOTYPE DISTANCES — TXT + PNG
# =====================================================================

def prototype_distance_matrix(prototypes):
    vectors = np.asarray(prototypes, dtype=np.float64).reshape(len(prototypes), -1)
    return np.linalg.norm(vectors[:, None, :] - vectors[None, :, :], axis=2)


def distance_stats(matrix, proto_classes):
    rows, cols = np.triu_indices(len(proto_classes), k=1)
    same_class = proto_classes[rows] == proto_classes[cols]
    stats = {}

    for name, mask in (("intra", same_class), ("inter", ~same_class)):
        pair_rows, pair_cols = rows[mask], cols[mask]

        if not len(pair_rows):
            raise ValueError(f"No {name}-class prototype pairs.")

        distances = matrix[pair_rows, pair_cols]
        closest = int(distances.argmin())

        stats[name] = (
            float(distances.mean()),
            float(distances[closest]),
            f"P{pair_rows[closest] + 1}-P{pair_cols[closest] + 1}",
        )

    return stats


def write_distance_table(file, round_index, client_ids, matrices, proto_classes, shared_label="Global"):
    file.write(f"\nROUND {round_index:03d}\n")
    file.write(
        f"{'Model':<11} {'Intra mean':>11} {'Intra min (pair)':>22} "
        f"{'Inter mean':>12} {'Inter min (pair)':>22}\n"
    )
    file.write("-" * 84 + "\n")

    for name in [f"Client {c}" for c in client_ids] + ["Global"]:
        stats = distance_stats(matrices[name], proto_classes)
        intra_mean, intra_min, intra_pair = stats["intra"]
        inter_mean, inter_min, inter_pair = stats["inter"]

        file.write(
            f"{shared_label if name == 'Global' else name:<14} {intra_mean:>11.4f} {f'{intra_min:.4f} ({intra_pair})':>22} "
            f"{inter_mean:>12.4f} {f'{inter_min:.4f} ({inter_pair})':>22}\n"
        )


def save_distance_figure(rounds, client_ids, matrices_by_round, proto_classes, output_path, shared_label="Global"):
    names = [f"Client {c}" for c in client_ids] + ["Global"]
    nrows, ncols = len(rounds), len(names)

    all_matrices = [matrices_by_round[r][name] for r in rounds for name in names]
    vmax = max(float(matrix.max()) for matrix in all_matrices)
    vmax = max(vmax, 1e-8)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(2.7 * ncols + 1, 2.7 * nrows + 1), squeeze=False,
    )

    labels = [f"P{i + 1}" for i in range(len(proto_classes))]
    class_breaks = np.flatnonzero(np.diff(proto_classes)) + 0.5

    for row, round_index in enumerate(rounds):
        for col, name in enumerate(names):
            ax = axes[row, col]
            image = ax.imshow(
                matrices_by_round[round_index][name], cmap="magma", vmin=0, vmax=vmax,
            )

            ax.set_xticks(range(len(labels)), labels=labels, rotation=90, fontsize=6)
            ax.set_yticks(range(len(labels)), labels=labels, fontsize=6)
            ax.tick_params(length=0)

            for boundary in class_breaks:
                ax.axvline(boundary, color="white", linewidth=1)
                ax.axhline(boundary, color="white", linewidth=1)

            if row == 0:
                ax.set_title(shared_label if name == "Global" else name, fontsize=11)
            if col == 0:
                ax.set_ylabel(f"Round {round_index:03d}", fontsize=10)

    fig.suptitle(
        "Euclidean distances between prototype vectors (original latent space)", fontsize=13,
    )
    fig.subplots_adjust(
        left=0.055, right=0.91, top=0.94, bottom=0.055, wspace=0.35, hspace=0.38,
    )

    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.014, pad=0.02)
    colorbar.set_label("Euclidean distance")

    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_prototype_distances(root, rounds, client_ids, is_full, mode, distance_path, figure_path):
    """Compute intra/inter-class distances directly from checkpoints, independently of evaluation data."""
    selection = analysis_selection(rounds, client_ids)
    sources = [shared_checkpoint_path(root / f"round_{r:03d}", is_full) for r in rounds] + [
        checkpoint_paths(root / f"round_{r:03d}", c, is_full, mode)[0] for r in rounds for c in client_ids
    ]
    if outputs_current([distance_path, figure_path], sources):
        existing = distance_path.read_text(encoding="utf-8")
        if f"Mode: {mode}\n" + selection in existing and all(f"\nROUND {r:03d}\n" in existing for r in rounds):
            print(f"[skip] Already saved: {distance_path}, {figure_path}")
            return

    matrices_by_round = {}
    proto_classes = None
    report = StringIO()
    report.write(f"Experiment: {root}\nMode: {mode}\n" + selection)
    report.write(
        "Un-squared Euclidean distances in the original latent space.\n"
        "Intra = same-class pairs; inter = different-class pairs.\n"
        "Numerical proximity does not necessarily imply semantic collapse.\n"
    )

    for round_index in rounds:
        round_dir = root / f"round_{round_index:03d}"
        shared_state = load_state_dict(shared_checkpoint_path(round_dir, is_full))
        # For FedAdapterProto this is a shared target dictionary, not a model.
        matrices = {"Global": prototype_distance_matrix(shared_state["model.prototype_vectors"].detach().cpu().numpy())}
        if mode == "fedadapterproto":
            report.write("Global distances below refer to server prototype targets, not a global classifier.\n")
        del shared_state

        for client_id in client_ids:
            first_path, _ = checkpoint_paths(round_dir, client_id, is_full, mode)
            state = load_state_dict(first_path)
            classes = state["model.prototype_class_identity"].argmax(dim=1).cpu().numpy()
            if proto_classes is None:
                proto_classes = classes
            elif not np.array_equal(classes, proto_classes):
                raise ValueError(f"Inconsistent prototype classes: {first_path}")
            matrices[f"Client {client_id}"] = prototype_distance_matrix(state["model.prototype_vectors"].detach().cpu().numpy())
            del state

        matrices_by_round[round_index] = matrices
        write_distance_table(report, round_index, client_ids, matrices, proto_classes,
                             shared_label="Shared targets" if mode == "fedadapterproto" else "Global")

    save_distance_figure(rounds, client_ids, matrices_by_round, proto_classes, figure_path,
                         shared_label="Shared targets" if mode == "fedadapterproto" else "Global")
    distance_path.write_text(report.getvalue(), encoding="utf-8")
    print(f"[saved] {distance_path}, {figure_path}")


# =====================================================================
# INTER-CLIENT PROTOTYPE SET DISTANCES — TXT
# =====================================================================

def save_clients_proto_distances(root, rounds, client_ids, is_full, mode, output_path):
    """Write mean index-wise L2 distances between pre-aggregation prototype sets."""
    selection = analysis_selection(rounds, client_ids)
    sources = [checkpoint_paths(root / f"round_{r:03d}", c, is_full, mode)[0] for r in rounds for c in client_ids]

    if outputs_current([output_path], sources):
        existing = output_path.read_text(encoding="utf-8")
        if f"Mode: {mode}\n" in existing and selection in existing and existing.count("Mean pairwise distance:") == len(rounds):
            print(f"[skip] Already saved: {output_path}")
            return

    label_width = 12
    cell_width = 13

    with output_path.open("w", encoding="utf-8") as file:
        file.write(f"Experiment: {root}\nMode: {mode}\n")
        file.write("Distance = mean Euclidean (L2) distance between same-index prototypes, before aggregation.\n")
        file.write(selection + "\n")

        for round_index in rounds:
            round_dir = root / f"round_{round_index:03d}"
            prototypes = {}

            for client_id in client_ids:
                checkpoint_path, _ = checkpoint_paths(round_dir, client_id, is_full, mode)
                state = load_state_dict(checkpoint_path)
                vectors = state["model.prototype_vectors"].detach().cpu().numpy()
                prototypes[client_id] = np.asarray(vectors, dtype=np.float64).reshape(len(vectors), -1)
                del state

            distances = np.zeros((len(client_ids), len(client_ids)), dtype=np.float64)
            pairs = []

            for i, client_a in enumerate(client_ids):
                for j in range(i + 1, len(client_ids)):
                    client_b = client_ids[j]
                    first, second = prototypes[client_a], prototypes[client_b]
                    if first.shape != second.shape:
                        raise ValueError(f"Prototype shapes differ: client {client_a} vs {client_b}")
                    distance = float(np.linalg.norm(first - second, axis=1).mean())
                    distances[i, j] = distance
                    pairs.append((distance, client_a, client_b))

            header = f"{'':<{label_width}}" + "".join(f"{'Client ' + str(c):>{cell_width}}" for c in client_ids)
            file.write(f"ROUND {round_index:03d}\n{header}\n{'-' * len(header)}\n")

            for i, client_id in enumerate(client_ids):
                values = ["" if j < i else "-" if j == i else f"{distances[i, j]:.4f}" for j in range(len(client_ids))]
                file.write(f"{'Client ' + str(client_id):<{label_width}}" +
                           "".join(f"{value:>{cell_width}}" for value in values) + "\n")

            if pairs:
                minimum = min(pairs)
                maximum = max(pairs)
                file.write(f"\nMean pairwise distance: {np.mean([p[0] for p in pairs]):.4f}"
                           f" | Min: {minimum[0]:.4f} (Client {minimum[1]}-{minimum[2]})"
                           f" | Max: {maximum[0]:.4f} (Client {maximum[1]}-{maximum[2]})\n\n")
            else:
                file.write("\nMean pairwise distance: N/A (fewer than two clients)\n\n")

    print(f"[saved] {output_path}")


# =====================================================================
# MAIN
# =====================================================================

def main():
    args = parse_args()
    root = args.experiment_dir

    with (root / "fed_config.yaml").open("r", encoding="utf-8") as file:
        fed_config = yaml.safe_load(file)

    base_config = load_config(root / "local_client_config.yaml")
    federation_mode = fed_config.get("federation", {}).get("mode", "baseline_pixpnet")
    is_full = federation_mode in ("baseline_pixpnet", "myth_gm")
    is_fedadapter = federation_mode == "fedadapterproto"

    post_aggregation_push = getattr(
        base_config.train, "post_aggregation_push",
        fed_config.get("federation", {}).get("post-aggregation-push", False),
    )
    has_personalized_prototypes = federation_mode == "myth_pm" or (
        federation_mode in PARTIAL_AGGREGATION_MODES and post_aggregation_push
    )

    if not is_full and federation_mode not in PARTIAL_AGGREGATION_MODES and federation_mode not in {"myth_pm", "fedadapterproto"}:
        raise ValueError(f"Unsupported federation mode: {federation_mode}")

    if base_config.model.readout_type not in ("sparse", "linear", "proto"):
        raise ValueError("Only sparse, linear and proto readouts are supported.")

    n_clients = int(fed_config["num-clients"])
    n_rounds = int(fed_config["num-rounds"])

    client_ids = (
        list(range(n_clients)) if args.clients is None
        else list(dict.fromkeys(args.clients))
    )
    rounds = list(range(n_rounds)) if args.round is None else sorted(set(args.round))

    if not client_ids or any(not 0 <= c < n_clients for c in client_ids):
        raise ValueError("Invalid client selection.")
    if not rounds or any(not 0 <= r < n_rounds for r in rounds):
        raise ValueError("Invalid round selection.")

    output_dir = root / f"prototype_analysis_{args.split}"
    output_dir.mkdir(parents=True, exist_ok=True)
    usage_path = output_dir / "prototype_contributions.txt"
    distance_path = root / "prototype_distances.txt"
    figure_path = root / "prototype_distances.png"
    client_distance_path = root / "clients_proto_distances.txt"

    # Checkpoint-only computations: no model construction and no dataset inference.
    save_prototype_distances(root, rounds, client_ids, is_full, federation_mode, distance_path, figure_path)
    save_clients_proto_distances(root, rounds, client_ids, is_full, federation_mode, client_distance_path)

    # Usage and PCA depend on the evaluation split; check their outputs independently.
    selection = analysis_selection(rounds, client_ids)
    expected_files = [usage_path] + [
        output_dir / "latent_pca" / f"round_{r:03d}" / f"client_{c}_{'local' if is_fedadapter else 'comparison'}.png"
        for r in rounds for c in client_ids
    ]
    sources = [root / "fed_config.yaml", root / "local_client_config.yaml"] + [
        shared_checkpoint_path(root / f"round_{r:03d}", is_full) for r in rounds
    ] + [
        p for r in rounds for c in client_ids
        for p in checkpoint_paths(root / f"round_{r:03d}", c, is_full, federation_mode) if p is not None
    ]
    if outputs_current(expected_files, sources):
        usage_text = usage_path.read_text(encoding="utf-8")
        if (f"Mode: {federation_mode}\nEvaluation split: {args.split}\n" + selection in usage_text
                and all(f"\nROUND {r:03d}\n" in usage_text for r in rounds)
                and usage_text.endswith("This is a screening heuristic, not proof that a prototype is unused.\n")):
            print(f"[skip] Usage and PCA already saved for {args.split}.")
            return

    template = fed_config["client-root-template"]
    model_config = copy.deepcopy(base_config)
    model_config.dataset.root = template.format(client_id=client_ids[0])
    model_config.dataset.needs_unaugmented = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_federated_model(model_config).to(device).eval()

    proto_classes = model.model.prototype_class_identity.argmax(dim=1).cpu().numpy()
    metadata = get_metadata(base_config)
    class_names = (
        list(metadata.label_names) if metadata.label_names is not None
        else [str(c) for c in range(model.model.num_classes)]
    )

    first_title, second_title = (
        ("Local", "Global") if is_full else ("Preagg", "Personalized")
    )
    if is_fedadapter:
        first_title, second_title = "Local", None

    with usage_path.open("w", encoding="utf-8") as usage_file:
        usage_file.write(f"Experiment: {root}\nMode: {federation_mode}\nEvaluation split: {args.split}\n" + selection)
        if base_config.model.readout_type == "proto":
            usage_file.write(
                "Contribution = mean prototype similarity (implicit readout weight = 1), "
                f"over ALL {args.split} images of the prototype's class.\n"
            )
        else:
            usage_file.write(
                "Contribution = mean activation x own-class readout weight, "
                f"over ALL {args.split} images of the prototype's class.\n"
            )
        usage_file.write(
            "Dominant % = percentage of CORRECTLY classified images "
            "where the prototype has the largest own-class contribution.\n"
        )
        if base_config.model.readout_type == "linear":
            usage_file.write(
                "NOTE: with linear readout, other-class prototypes "
                "can also contribute to the class logit.\n"
            )

        last_post_results = None

        for round_index in rounds:
            print(f"\n=== ROUND {round_index:03d} ===", flush=True)
            round_dir = root / f"round_{round_index:03d}"

            shared_path = shared_checkpoint_path(round_dir, is_full)
            shared_state = load_state_dict(shared_path)
            global_protos = shared_state["model.prototype_vectors"].detach().cpu().numpy().copy()
            del shared_state

            pre_results = {}
            post_results = {}

            for client_id in client_ids:
                print(f"  Client {client_id}: {first_title}" + (f" / {second_title}" if second_title else ""), flush=True)

                loader = make_eval_loader(base_config, client_id, template, args.num_workers, args.split)
                first_path, second_path = checkpoint_paths(round_dir, client_id, is_full, federation_mode)

                first_state = load_model(model, first_path)
                del first_state
                first = analyze_model(model, loader, device)

                if is_fedadapter:
                    pre_results[client_id] = post_results[client_id] = first
                    save_local_pca(
                        client_id, first, class_names,
                        output_dir / "latent_pca" / f"round_{round_index:03d}" / f"client_{client_id}_local.png",
                        args.split,
                    )
                    del loader
                    continue

                second_state = load_model(model, second_path)
                # Post-aggregation push may move personalized prototypes away from global prototypes.
                if not has_personalized_prototypes and not np.array_equal(
                    second_state["model.prototype_vectors"].cpu().numpy(), global_protos
                ):
                    raise RuntimeError(f"Global prototype mismatch: round {round_index}, client {client_id}")
                del second_state

                second = analyze_model(model, loader, device)

                pre_results[client_id] = first
                post_results[client_id] = second

                pca_path = (
                    output_dir / "latent_pca" / f"round_{round_index:03d}"
                    / f"client_{client_id}_comparison.png"
                )
                save_pca_comparison(
                    client_id, first, second, (first_title, second_title),
                    class_names, pca_path, args.split,
                )

                del loader

            usage_file.write(f"\n{'=' * 100}\nROUND {round_index:03d}\n{'=' * 100}\n")
            write_usage_table(
                usage_file, first_title.upper(), client_ids,
                pre_results, proto_classes, class_names,
            )
            if second_title is not None:
                write_usage_table(
                    usage_file, second_title.upper(), client_ids,
                    post_results, proto_classes, class_names,
                )

            last_post_results = post_results
            usage_file.flush()

        write_usage_summary(
            usage_file, client_ids, last_post_results, proto_classes, rounds[-1],
            variant="LOCAL" if is_fedadapter else "POST",
        )

    print(
        f"\nSaved:\n"
        f"  {usage_path}\n"
        f"  {distance_path}\n"
        f"  {figure_path}\n"
        f"  {output_dir / 'latent_pca'}\n"
        f"  {client_distance_path}"
    )


if __name__ == "__main__":
    main()
