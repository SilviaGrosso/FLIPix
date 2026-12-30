#!/usr/bin/env python3
"""Visualize Prototype Purity@10 using the official federated explainability pipeline.

Example:
    python scripts_federation/18_visualize_purity.py -e logs/federated/NAME_EXP \
        --round 9 --client 0 --variant preagg --proto 5 --split test
"""

from __future__ import annotations

import argparse
import copy
import re
import sys
from importlib import import_module
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.patches import Rectangle
from torch.utils.data import SequentialSampler, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixpnet.data import get_datasets, get_metadata
from pixpnet.symbolic.models import compute_rf_data
from pixpnet.utils_torch import slices_to_bboxes, take_rf
from scripts_federation.aggregation_utils import PARTIAL_AGGREGATION_MODES
from scripts_federation.training_utils import build_federated_model

# Reuse the official explainability script (not the MyTH-PM-specific script 16).
expl = import_module("scripts_federation.6_evaluate_explainability")

TOP_K = 10
SAME_CLASS_COLOR = "#228B45"
WRONG_CLASS_COLOR = "#C62828"


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize Prototype Purity@10 for a federated PixPNet checkpoint.")
    parser.add_argument("-e", "--experiment-dir", type=Path, required=True, help="Experiment folder containing saved YAML files.")
    parser.add_argument("--round", type=int, required=True, help="Zero-based round index (e.g. 9 for the tenth round).")
    parser.add_argument("--client", "--client-id", type=int, required=True, help="Zero-based client ID.")
    parser.add_argument("--variant", choices=["preagg", "post", "postagg", "personalized", "local", "global"], required=True)
    parser.add_argument("--proto", "--protos", type=int, nargs="+", required=True, help="One-based prototype IDs (e.g. 1 5 8).")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def resolve_checkpoint(round_dir, client_id, mode, variant):
    """Resolve pre/post-aggregation aliases to complete model checkpoints."""
    client_dir = round_dir / f"client_{client_id}"
    if mode in PARTIAL_AGGREGATION_MODES:
        variant = "preagg" if variant == "local" else variant
        variant = "personalized" if variant in {"post", "postagg"} else variant
        if variant not in {"preagg", "personalized"}:
            raise ValueError(f"Use preagg or post/personalized for partial aggregation, not {variant}.")
        path = client_dir / f"local_{variant}.ckpt"
    elif mode == "baseline_pixpnet":
        variant = "local" if variant == "preagg" else variant
        variant = "global" if variant in {"post", "postagg"} else variant
        if variant not in {"local", "global"}:
            raise ValueError(f"Use preagg/local or post/global for full aggregation, not {variant}.")
        path = round_dir / "global.state_dict.pt" if variant == "global" else client_dir / "local_last.ckpt"
    else:
        raise ValueError(f"Unsupported federation mode: {mode}. This script is intended for federated PixPNet.")

    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    return variant, path


def dataset_samples(dataset):
    """Recover the ordered ImageFolder samples, including any debug subset."""
    if isinstance(dataset, Subset):
        samples = dataset_samples(dataset.dataset)
        return [samples[int(i)] for i in dataset.indices]
    return dataset.samples


def make_data(base_config, client_id, client_root_template, num_workers, split):
    data, train_raw, train_norm = expl.make_client_data(base_config, client_id, client_root_template, num_workers)
    eval_loader = data.val_dataloader() if split == "val" else data.test_dataloader()
    eval_norm = eval_loader.dataset

    # Exactly the same deterministic preprocessing, without normalization for display.
    _, _, val_raw, test_raw = get_datasets(data.config, normalize=False, augment=False)
    eval_raw = val_raw if split == "val" else test_raw
    if dataset_samples(eval_raw) != dataset_samples(eval_norm):
        raise ValueError("Raw and normalized evaluation datasets do not have the same samples in the same order.")
    if not isinstance(eval_loader.sampler, SequentialSampler) or eval_loader.drop_last:
        raise ValueError("Retrieval requires the official sequential evaluation loader without drop_last.")
    if len(eval_norm) < TOP_K:
        raise ValueError(f"The {split} split contains only {len(eval_norm)} images; at least {TOP_K} are required.")

    return data, train_raw, train_norm, eval_loader, eval_raw, eval_norm


@torch.inference_mode()
def collect_topk_retrievals(model, eval_loader):
    """Same ranking as prototype_purity() in script 6, retaining sample and patch indices.

    Keep all prototypes in the batched topk operation, exactly as in the purity
    metric, so that even distance ties are handled by the same ranking algorithm.
    """
    protonet = model.model
    protonet.eval()
    device = protonet.prototype_vectors.device
    num_prototypes = protonet.num_prototypes

    top_distances = torch.empty((num_prototypes, 0), device=device)
    top_labels = torch.empty((num_prototypes, 0), dtype=torch.long, device=device)
    top_sample_ids = torch.empty_like(top_labels)
    top_patch_ids = torch.empty_like(top_labels)
    offset = 0
    fmap_width = None

    for x, y in eval_loader:
        x, y = x.to(device), y.to(device)
        _, distances = protonet.prototype_distances(x)

        # One nearest spatial patch per image and prototype (class-independent).
        image_distances, image_patch_ids = distances.flatten(start_dim=2).min(dim=2)
        per_image_distances = image_distances.T
        if fmap_width is not None and fmap_width != distances.shape[-1]:
            raise ValueError("Inconsistent distance-map width across evaluation batches.")
        fmap_width = distances.shape[-1]
        batch_labels = y[None, :].expand(num_prototypes, -1)
        batch_ids = torch.arange(offset, offset + len(y), device=device)[None, :].expand(num_prototypes, -1)

        candidate_distances = torch.cat([top_distances, per_image_distances], dim=1)
        candidate_labels = torch.cat([top_labels, batch_labels], dim=1)
        candidate_ids = torch.cat([top_sample_ids, batch_ids], dim=1)
        candidate_patch_ids = torch.cat([top_patch_ids, image_patch_ids.T], dim=1)

        keep = min(TOP_K, candidate_distances.shape[1])
        top_distances, indices = torch.topk(candidate_distances, k=keep, dim=1, largest=False)
        top_labels = candidate_labels.gather(dim=1, index=indices)
        top_sample_ids = candidate_ids.gather(dim=1, index=indices)
        top_patch_ids = candidate_patch_ids.gather(dim=1, index=indices)
        offset += len(y)

    if offset != len(eval_loader.dataset):
        raise RuntimeError("The evaluation loader did not visit every sample exactly once.")

    return top_distances.cpu(), top_labels.cpu(), top_sample_ids.cpu(), top_patch_ids.cpu(), fmap_width


@torch.inference_mode()
def source_metadata(model, data, config, fed_config, variant):
    """Use actual push metadata when valid for the selected checkpoint."""
    protonet = model.model
    real_push = variant in {"local", "preagg"} and bool(getattr(config.train, "push_prototypes", False))
    if variant == "personalized":
        real_push = bool(getattr(config.train, "post_aggregation_push",
                                 fed_config.get("federation", {}).get("post-aggregation-push", False)))

    if real_push:
        sample_idxs = protonet.corresponding_sample_idxs.detach().cpu().long()
        fmap_idxs = protonet.min_fmap_idxs.detach().cpu().long()
        return sample_idxs, fmap_idxs, "Prototype source (train)"

    # Aggregated/unprojected prototypes do not necessarily correspond to a real
    # training patch. Use the same class-specific fake push as script 6.
    duplicate_filter = getattr(config.train, "push_duplicate_filter", "sample")
    sample_idxs, fmap_idxs, _ = expl.fake_push_metadata(model, data.train_no_aug_dataloader(), duplicate_filter)
    return sample_idxs, fmap_idxs, "Training representative"


def class_name(metadata, label):
    return str(metadata.label_names[label]) if metadata.label_names is not None else str(label)


def receptive_field_boxes(rf_layer, fmap_box):
    """Exact pixel-space receptive field, using the same functions as script 6."""
    h0, h1, w0, w1 = map(int, fmap_box)
    if min(h0, w0) < 0 or h1 <= h0 or w1 <= w0:
        raise ValueError(f"Invalid feature-map patch coordinates: {(h0, h1, w0, w1)}")
    rf_feat = take_rf(rf_layer, h0, h1, w0, w1)
    return slices_to_bboxes(rf_feat.as_slices(all_channels=True))


def patch_id_to_fmap_box(protonet, patch_id, fmap_width):
    """Map a flattened distance-map argmin to the feature patch it represents."""
    h, w = divmod(int(patch_id), int(fmap_width))
    stride = protonet.prototype_layer_stride
    proto_h, proto_w = protonet.prototype_shape[-2:]
    h, w = h * stride, w * stride
    return h, h + proto_h, w, w + proto_w


@torch.inference_mode()
def heatmap_overlay(model, x_raw, x_norm, proto_idx):
    """Original PixPNet pixel-space max heatmap, as implemented in script 6."""
    device = model.model.prototype_vectors.device
    _, proto_dists = model.model.prototype_distances(x_norm[None].to(device))
    heatmaps = expl.get_pixel_heatmaps(model, "pixpnet", x_norm, proto_dists)
    heatmap = heatmaps[proto_idx].copy()

    # Same per-image min-max normalization, with a guard for constant heatmaps.
    if not np.isfinite(heatmap).all():
        raise ValueError(f"Non-finite heatmap for prototype P{proto_idx + 1}.")
    if heatmap.max() > heatmap.min():
        heatmap = expl.min_max_norm(heatmap)
    else:
        heatmap = np.zeros_like(heatmap)

    return expl.overlay_heatmap(x_raw.numpy(), heatmap, heatmap_weight=0.4)


def get_source_overlay(model, train_raw, train_norm, train_positions, sample_idx, proto_idx):
    if sample_idx < 0:
        raise ValueError(f"Missing source patch for P{proto_idx + 1} in this checkpoint.")
    if sample_idx not in train_positions:
        raise ValueError(f"P{proto_idx + 1}: train index {sample_idx} is outside the saved training subset.")
    pos = train_positions[sample_idx]
    idx_raw, x_raw, y_raw = train_raw[pos]
    idx_norm, x_norm, y_norm = train_norm[pos]
    if int(idx_raw) != sample_idx or int(idx_norm) != sample_idx or int(y_raw) != int(y_norm):
        raise ValueError(f"Inconsistent source sample for P{proto_idx + 1}.")
    return heatmap_overlay(model, x_raw, x_norm, proto_idx), int(y_raw)


def get_retrieval_overlays(model, eval_raw, eval_norm, top_distances, top_labels, top_ids, top_patch_ids,
                           fmap_width, rf_layer, proto_idx):
    records = []
    ids = top_ids[proto_idx].tolist()
    if len(ids) != TOP_K or len(set(ids)) != TOP_K:
        raise RuntimeError(f"P{proto_idx + 1}: expected {TOP_K} distinct evaluation images.")

    for rank, (idx, label, distance, patch_id) in enumerate(zip(ids, top_labels[proto_idx].tolist(),
                                                                top_distances[proto_idx].tolist(),
                                                                top_patch_ids[proto_idx].tolist()), start=1):
        x_raw, raw_label = eval_raw[idx]
        x_norm, norm_label = eval_norm[idx]
        if int(raw_label) != label or int(norm_label) != label:
            raise ValueError(f"Inconsistent label for evaluation index {idx}.")
        fmap_box = patch_id_to_fmap_box(model.model, patch_id, fmap_width)
        bboxes = receptive_field_boxes(rf_layer, fmap_box)
        records.append({"rank": rank, "index": idx, "label": label, "distance": distance, "fmap_box": fmap_box,
                        "overlay": heatmap_overlay(model, x_raw, x_norm, proto_idx), "bboxes": bboxes})
    return records


def verify_logged_purity(round_dir, split, variant, client_id, proto_idx, purity):
    """Compare with the official script-6 log when a matching @10 log exists."""
    path = round_dir / "explainability" / f"purity_{split}.txt"
    if not path.is_file():
        return
    content = path.read_text(encoding="utf-8")
    topk = re.search(r"^Top-k:\s*(\d+)", content, re.MULTILINE)
    if topk is None or int(topk.group(1)) != TOP_K:
        return
    active_header = None

    for line in content.splitlines():
        header = re.fullmatch(r"([A-Z_]+) CLIENT (\d+)", line.strip())
        if header:
            active_header = (header.group(1).lower(), int(header.group(2)))
        if active_header != (variant, client_id):
            continue
        match = re.match(r"P(\d+)\b.*?purity=([\d.]+)%", line.strip())
        if match and int(match.group(1)) == proto_idx + 1:
            logged = float(match.group(2))
            if abs(logged - purity) > 0.05:
                print(f"WARNING: P{proto_idx + 1}: recomputed purity={purity:.1f}%, official log={logged:.1f}%.")
            else:
                print(f"Official purity log verified: {logged:.1f}%")
            return


def show_overlay(ax, overlay, bboxes, border_color=None, linewidth=2.7):
    ax.imshow(overlay, interpolation="none")
    ax.set_xticks([])
    ax.set_yticks([])
    # White inner rectangle: the receptive field of the selected latent patch.
    # Coordinates are already in the unrescaled input image's pixel space.
    for bbox in bboxes:
        ax.add_patch(Rectangle(*bbox, linewidth=1.5, edgecolor="white", facecolor="none"))
    for spine in ax.spines.values():
        spine.set_visible(border_color is not None)
        if border_color is not None:
            spine.set_color(border_color)
            spine.set_linewidth(linewidth)


def save_figure(source_overlay, source_bboxes, source_title, source_label, records, prototype_id, prototype_class,
                metadata, split, out_path):
    proto_label = class_name(metadata, prototype_class)
    correct = sum(rec["label"] == prototype_class for rec in records)
    purity = 100.0 * correct / len(records)

    fig = plt.figure(figsize=(14.5, 5.2), facecolor="white")
    gs = fig.add_gridspec(3, 6, width_ratios=[1.6, 1, 1, 1, 1, 1],
                         height_ratios=[0.14, 1, 1], wspace=0.16, hspace=0.24)
    fig.subplots_adjust(left=0.025, right=0.975, top=0.96, bottom=0.09)

    ax_source_header = fig.add_subplot(gs[0, 0])
    ax_source_header.text(0.5, 0.5, source_title, ha="center", va="center", fontsize=12, fontweight="bold")
    ax_source_header.axis("off")

    ax_retrieval_header = fig.add_subplot(gs[0, 1:])
    title = f"Top-{len(records)} nearest {split} patches   |   Purity@{len(records)} = {purity:.0f}% ({correct}/{len(records)})"
    ax_retrieval_header.text(0.5, 0.5, title, ha="center", va="center", fontsize=13, fontweight="bold")
    ax_retrieval_header.axis("off")

    ax_source = fig.add_subplot(gs[1:, 0])
    show_overlay(ax_source, source_overlay, source_bboxes)
    ax_source.set_title(f"P{prototype_id} — {proto_label}", fontsize=12, pad=8)
    ax_source.set_xlabel(f"Train: {class_name(metadata, source_label)}", fontsize=10, labelpad=5)

    for i, record in enumerate(records):
        row, col = divmod(i, 5)
        ax = fig.add_subplot(gs[row + 1, col + 1])
        same_class = record["label"] == prototype_class
        show_overlay(ax, record["overlay"], record["bboxes"], SAME_CLASS_COLOR if same_class else WRONG_CLASS_COLOR)
        ax.set_title(f"{record['rank']}. {class_name(metadata, record['label'])}", fontsize=10, pad=5)

    fig.text(0.49, 0.035, "Same class", ha="center", va="center", fontsize=10, color=SAME_CLASS_COLOR, fontweight="bold")
    fig.text(0.65, 0.035, "Different class", ha="center", va="center", fontsize=10, color=WRONG_CLASS_COLOR, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        path = out_path.with_suffix(suffix)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        print(f"Saved: {path}")
    plt.close(fig)
    return purity


def main():
    args = parse_args()
    root = args.experiment_dir
    fed_config = yaml.safe_load((root / "fed_config.yaml").read_text(encoding="utf-8"))
    base_config = expl.load_saved_client_config(root / "local_client_config.yaml")
    mode = fed_config.get("federation", {}).get("mode", "baseline_pixpnet")
    local_model = getattr(base_config, "local_model", "pixpnet")
    if local_model != "pixpnet":
        raise ValueError(f"This script uses original PixPNet heatmaps; found local_model={local_model!r}.")

    if not 0 <= args.round < int(fed_config["num-rounds"]):
        raise ValueError(f"Invalid zero-based round: {args.round}")
    if not 0 <= args.client < int(fed_config["num-clients"]):
        raise ValueError(f"Invalid zero-based client ID: {args.client}")

    round_dir = root / f"round_{args.round:03d}"
    variant, checkpoint = resolve_checkpoint(round_dir, args.client, mode, args.variant)
    data, train_raw, train_norm, eval_loader, eval_raw, eval_norm = make_data(
        base_config, args.client, fed_config["client-root-template"], args.num_workers, args.split
    )
    config = copy.deepcopy(data.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_federated_model(config).to(device)
    if variant == "global":
        expl.load_global(model, checkpoint)
    else:
        expl.load_local(model, checkpoint)
    model.eval()

    protonet = model.model
    proto_ids = list(dict.fromkeys(p - 1 for p in args.proto))
    if any(p < 0 or p >= protonet.num_prototypes for p in proto_ids):
        raise ValueError(f"Valid one-based prototype IDs: 1 to {protonet.num_prototypes}.")

    print(f"Checkpoint: {checkpoint}")
    print(f"Client: {args.client} | Round: {args.round} | Variant: {variant} | Split: {args.split}")
    print(f"Training images: {len(train_norm)} | Evaluation images: {len(eval_norm)} | Device: {device}")

    top_distances, top_labels, top_ids, top_patch_ids, fmap_width = collect_topk_retrievals(model, eval_loader)
    sample_idxs, fmap_idxs, source_title = source_metadata(model, data, config, fed_config, variant)
    train_positions = {int(idx): pos for pos, idx in enumerate(train_norm.indices)}
    metadata = get_metadata(config)
    _, rf_data = compute_rf_data(config.model.feature_extractor, metadata.input_size, metadata.input_size, num_classes=1)
    rf_layer = rf_data[protonet.features.last_module_name]
    proto_classes = protonet.prototype_class_identity.argmax(dim=1).cpu().tolist()

    out_dir = args.output_dir or round_dir / "purity_visualizations" / args.split / f"client_{args.client}" / variant

    for p in proto_ids:
        source_overlay, source_label = get_source_overlay(
            model, train_raw, train_norm, train_positions, int(sample_idxs[p]), p
        )
        source_bboxes = receptive_field_boxes(rf_layer, fmap_idxs[p])
        records = get_retrieval_overlays(model, eval_raw, eval_norm, top_distances, top_labels, top_ids, top_patch_ids,
                                         fmap_width, rf_layer, p)
        out_path = out_dir / f"P{p + 1:02d}_purity_top{TOP_K}"
        purity = save_figure(source_overlay, source_bboxes, source_title, source_label, records, p + 1,
                             proto_classes[p], metadata, args.split, out_path)
        print(f"P{p + 1}: purity@{TOP_K}={purity:.1f}% | class={class_name(metadata, proto_classes[p])}")
        print(f"  Train source: idx={int(sample_idxs[p])}, fmap_box={tuple(map(int, fmap_idxs[p]))}")
        for rec in records:
            print(f"  Rank {rec['rank']:2d}: idx={rec['index']:5d}, class={class_name(metadata, rec['label'])}, "
                  f"distance={rec['distance']:.6f}, fmap_box={rec['fmap_box']}")
        verify_logged_purity(round_dir, args.split, variant, args.client, p, purity)


if __name__ == "__main__":
    main()
