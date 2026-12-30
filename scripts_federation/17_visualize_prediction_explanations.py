#!/usr/bin/env python3
"""Explain predictions of a saved federated PixPNet or MyTH checkpoint.

Examples (run from the project root):
    python scripts_federation/17_visualize_prediction_explanations.py -e logs/* --client-id 0 --n-images 3 (--variant local)

    python scripts_federation/17_visualize_prediction_explanations.py -e logs/* --client-id 0 --test-index 17
"""

from __future__ import annotations

import argparse
import copy
import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixpnet.data import get_datasets, get_metadata, uses_explicit_splits
from pixpnet.lightning.lightning_data import LitData
from pixpnet.symbolic.models import compute_rf_data
from pixpnet.utils_torch import slices_to_bboxes, take_rf
from scripts_federation.aggregation_utils import PARTIAL_AGGREGATION_MODES
from scripts_federation.training_utils import build_federated_model

# Reuse the same visualization and fake-push functions as the existing analysis.
viz = importlib.import_module("scripts_federation.6_evaluate_explainability")


def parse_cli():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-e", "--experiment-dir", type=Path, required=True)
    parser.add_argument("--client-id", type=int, default=0)
    parser.add_argument("--variant", choices=["final", "local", "preagg", "global", "personalized"], default="final")
    parser.add_argument("--n-images", type=int, default=3, help="Number of correctly classified examples to select.")
    parser.add_argument("--test-index", type=int, nargs="+", help="Explicit test indices; preserves incorrect predictions too.")
    parser.add_argument("--class-id", type=int, help="Restrict automatic selection to this ground-truth class.")
    parser.add_argument("--selection-seed", type=int, default=23, help="Independent seed for selecting test examples.")
    parser.add_argument("--num-workers", type=int, default=11)
    parser.add_argument("--output-dir", type=Path, help="Override the default prediction_explanations output folder.")
    args = parser.parse_args()
    if args.n_images < 1:
        parser.error("--n-images must be positive.")
    if args.test_index is not None and args.class_id is not None:
        parser.error("--class-id is only used for automatic selection, not with --test-index.")
    return args


def resolve_checkpoint(round_dir, client_id, mode, variant):
    """Use complete checkpoints, never the incomplete shared prototype state."""
    client_dir = round_dir / f"client_{client_id}"
    partial = mode in PARTIAL_AGGREGATION_MODES or mode == "myth_pm"
    if mode not in {"baseline_pixpnet", "myth_gm", "myth_pm", *PARTIAL_AGGREGATION_MODES}:
        raise ValueError(f"Unsupported federation mode: {mode}")

    if variant == "final":
        variant = "personalized" if partial else "global"
    if variant == "local" and partial:
        variant = "preagg"

    if partial:
        if variant not in {"preagg", "personalized"}:
            raise ValueError(f"Use preagg or personalized for {mode}; there is no complete global model.")
        path = client_dir / f"local_{variant}.ckpt"
    else:
        if variant not in {"local", "global"}:
            raise ValueError(f"Use local or global for {mode}.")
        path = round_dir / "global.state_dict.pt" if variant == "global" else client_dir / "local_last.ckpt"

    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    return variant, path


def make_data(config, num_workers):
    """Recover the original few-shot train subset and the unchanged local test set."""
    if not uses_explicit_splits(config):
        raise ValueError("This script requires the explicit train/val/test splits of CUB3 or EMOJI.")
    config.dataset.needs_unaugmented = True
    viz.seed_everything(config.seed, workers=True)
    data = LitData(config, num_workers=num_workers)
    data.setup()
    _, train_raw, _, test_raw = get_datasets(config, normalize=False, augment=False)
    train_norm, test_norm = data.train_no_aug, data.test

    if list(train_raw.indices) != list(train_norm.indices) or train_raw.dataset.samples != train_norm.dataset.samples:
        raise ValueError("Raw and normalized training datasets have different sample indices.")
    if test_raw.samples != test_norm.samples:
        raise ValueError("Raw and normalized test datasets have different sample indices.")
    return data, train_raw, train_norm, test_raw, test_norm


def uses_real_push(mode, variant, round_index, config, fed_config):
    """Real-push metadata must describe the prototypes in the selected checkpoint."""
    if mode == "myth_pm":
        return variant == "personalized" and round_index > 0
    if mode == "myth_gm" or variant == "global":
        return False
    if variant in {"local", "preagg"}:
        return bool(config.train.push_prototypes)
    if mode in PARTIAL_AGGREGATION_MODES and variant == "personalized":
        return bool(getattr(config.train, "post_aggregation_push",
                            fed_config.get("federation", {}).get("post-aggregation-push", False)))
    return False


def source_metadata(model, data, config, mode, variant, round_index, fed_config):
    protonet = model.model
    if uses_real_push(mode, variant, round_index, config, fed_config):
        sample_idxs = protonet.corresponding_sample_idxs.detach().cpu().long().clone()
        fmap_idxs = protonet.min_fmap_idxs.detach().cpu().long().clone()
        if (sample_idxs < 0).any() or (fmap_idxs < 0).any():
            raise ValueError("Real-push checkpoint is missing source indices; cannot recover its actual prototype patches.")
        return sample_idxs, fmap_idxs, "real push"

    local_model = getattr(config, "local_model", "pixpnet")
    duplicate_filter = "none" if local_model == "protopnet" else getattr(config.train, "push_duplicate_filter", "sample")
    sample_idxs, fmap_idxs, _ = viz.fake_push_metadata(model, data.train_no_aug_dataloader(), duplicate_filter)
    if (sample_idxs < 0).any() or (fmap_idxs < 0).any():
        raise ValueError("Nearest-patch retrieval failed to assign a training patch to every prototype.")
    return sample_idxs, fmap_idxs, "nearest train patch"


@torch.inference_mode()
def select_test_examples(model, dataset, args, device, batch_size):
    """Sample correct predictions in a reproducible order, or use explicit test indices."""
    if args.test_index is not None:
        if any(not 0 <= idx < len(dataset) for idx in args.test_index):
            raise ValueError(f"Test indices must be between 0 and {len(dataset) - 1}.")
        return list(dict.fromkeys(args.test_index))

    if args.class_id is not None and args.class_id not in dataset.targets:
        raise ValueError(f"Class {args.class_id} is absent from the local test set.")

    generator = torch.Generator().manual_seed(args.selection_seed)
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    if args.class_id is not None:
        indices = [idx for idx in indices if dataset.targets[idx] == args.class_id]

    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=args.num_workers)
    chosen, offset = [], 0
    for x, y in loader:
        logits = model(x.to(device))["logits"]
        correct = (logits.argmax(dim=1).cpu() == y).tolist()
        for i, is_correct in enumerate(correct):
            if is_correct:
                chosen.append(indices[offset + i])
                if len(chosen) == args.n_images:
                    return chosen
        offset += len(y)

    if not chosen:
        raise RuntimeError("No correctly classified test examples found with the current selection constraints.")
    print(f"Only {len(chosen)} correctly classified test examples found (requested {args.n_images}).")
    return chosen


def class_label(metadata, class_id):
    return str(metadata.label_names[class_id]) if metadata.label_names is not None else str(class_id)


def predicted_class_contributions(protonet, result, predicted):
    """Decompose the predicted-class logit into actual prototype contributions."""
    sims = result["max_similarities"][0].detach()
    proto_classes = protonet.prototype_class_identity.argmax(dim=1)
    own_class = proto_classes == predicted
    weights = torch.zeros_like(sims)

    if protonet.readout_type == "proto":
        weights[own_class] = 1.0
        ids = torch.where(own_class)[0]
    elif protonet.readout_type == "sparse":
        weights[own_class] = protonet.last_layer.weight[predicted]
        ids = torch.where(own_class)[0]
    elif protonet.readout_type == "linear":
        weights = protonet.last_layer.weight[predicted].detach()
        ids = torch.arange(protonet.num_prototypes, device=sims.device)
    else:
        raise ValueError(f"Unsupported readout: {protonet.readout_type}")

    contributions = sims * weights
    bias_tensor = getattr(protonet.last_layer, "bias", None)
    bias = float(bias_tensor[predicted].detach()) if bias_tensor is not None else 0.0
    logit = result["logits"][0, predicted].detach()
    torch.testing.assert_close(contributions.sum() + bias, logit, rtol=1e-4, atol=1e-5)
    ids = ids[torch.argsort(contributions[ids], descending=True)]
    return ids.cpu().tolist(), sims.cpu(), weights.cpu(), contributions.cpu(), bias, float(logit)


def rf_crop(x_raw, rf_layer, fmap_box):
    rf = take_rf(rf_layer, *map(int, fmap_box))
    crop = rf.take_from(x_raw[None], all_channels=True).squeeze(0)
    return crop.permute(1, 2, 0).numpy(), slices_to_bboxes(rf.as_slices(all_channels=True))


def high_activation_crop(image, activation):
    y0, y1, x0, x1 = viz.find_high_activation_crop(activation)
    return image[y0:y1, x0:x1], [((x0, y0), x1 - x0, y1 - y0)]


def normalize_heatmap(heatmap):
    heatmap = heatmap - heatmap.min()
    peak = heatmap.max()
    return heatmap / peak if peak > 0 else np.zeros_like(heatmap)


@torch.inference_mode()
def prototype_crops(model, local_model, train_raw, train_norm, sample_idxs, fmap_idxs, rf_layer, prototype_ids, cache):
    """Extract the training representative of each prototype, as in script 6."""
    positions = {int(idx): pos for pos, idx in enumerate(train_norm.indices)}
    device = model.model.prototype_vectors.device

    for j in prototype_ids:
        if j in cache:
            continue
        idx = int(sample_idxs[j])
        if idx not in positions:
            raise ValueError(f"Prototype {j}: training index {idx} is outside the saved few-shot subset.")
        pos = positions[idx]
        idx_raw, x_raw, y = train_raw[pos]
        idx_norm, x_norm, y_norm = train_norm[pos]
        if int(idx_raw) != idx or int(idx_norm) != idx or int(y) != int(y_norm):
            raise ValueError(f"Prototype {j}: inconsistent source indices.")

        if local_model == "pixpnet":
            crop, _ = rf_crop(x_raw, rf_layer, fmap_idxs[j])
        else:
            result = model(x_norm[None].to(device), return_features=True)
            activation = viz.get_pixel_heatmaps(model, local_model, x_norm, result["distances"])[j]
            image, _ = viz.myth_overlay_heatmap(x_raw, activation)
            crop, _ = high_activation_crop(image, activation)
        cache[j] = crop


def show_image(ax, image, bboxes=None, color="red"):
    if image.ndim == 3 and image.shape[-1] == 1:
        ax.imshow(image[..., 0], cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(np.clip(image, 0, 1))
    for bbox in bboxes or []:
        ax.add_patch(patches.Rectangle(*bbox, linewidth=1.6, edgecolor=color, facecolor="none"))
    ax.axis("off")


@torch.inference_mode()
def explain_test_image(model, local_model, metadata, data_name, train_raw, train_norm, test_raw, test_norm,
                       sample_idxs, fmap_idxs, source_type, rf_layer, test_idx, client_id, variant, output_dir, cache):
    device = model.model.prototype_vectors.device
    x_raw, label = test_raw[test_idx]
    x_norm, label_norm = test_norm[test_idx]
    if int(label) != int(label_norm):
        raise ValueError(f"Inconsistent test label for index {test_idx}.")
    label = int(label)
    result = model(x_norm[None].to(device), return_features=True)
    predicted = int(result["logits"].argmax(dim=1)[0])
    protonet = model.model
    ids, sims, weights, contributions, bias, logit = predicted_class_contributions(protonet, result, predicted)
    proto_classes = protonet.prototype_class_identity.argmax(dim=1).cpu()

    prototype_crops(model, local_model, train_raw, train_norm, sample_idxs, fmap_idxs, rf_layer, ids, cache)
    heatmaps = viz.get_pixel_heatmaps(model, local_model, x_norm, result["distances"])
    test_img = x_raw.permute(1, 2, 0).numpy()
    fmap_w = result["distances"].shape[-1]

    fig, axes = plt.subplots(len(ids), 5, figsize=(10.5, 1.75 * len(ids) + 1.0), squeeze=False,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 0.8]})
    for row, j in enumerate(ids):
        if local_model == "pixpnet":
            h, w = divmod(int(result["min_dist_idxs"][0, j]), fmap_w)
            stride, kernel = protonet.prototype_layer_stride, protonet.prototype_kernel_size
            h, w = h * stride, w * stride
            patch, bboxes = rf_crop(x_raw, rf_layer, (h, h + kernel, w, w + kernel))
            overlay = viz.overlay_heatmap(x_raw.numpy(), normalize_heatmap(heatmaps[j]), heatmap_weight=0.4)
            image = test_img
        else:
            image, overlay = viz.myth_overlay_heatmap(x_raw, heatmaps[j])
            patch, bboxes = high_activation_crop(image, heatmaps[j])

        show_image(axes[row, 0], image, bboxes)
        show_image(axes[row, 1], cache[j])
        show_image(axes[row, 2], patch)
        show_image(axes[row, 3], overlay, bboxes, color="white")
        contribution = float(contributions[j])
        text = f"P{j + 1}: {class_label(metadata, int(proto_classes[j]))}\n" \
               f"s = {float(sims[j]):.3f}, w = {float(weights[j]):.3f}\n{contribution:+.3f}"
        axes[row, 4].text(0.5, 0.5, text, ha="center", va="center", fontsize=9,
                          color="darkred" if contribution < 0 else "black")
        axes[row, 4].axis("off")

    for ax, title in zip(axes[0], ("Sample", "Prototype", "Corresponding\nimage patch", "Overlaid heatmap", "Contribution")):
        ax.set_title(title, fontsize=11, pad=5)

    filename = Path(test_norm.samples[test_idx][0]).name
    status = "correct" if predicted == label else "incorrect"
    fig.suptitle(f"{data_name} | client {client_id} | {variant} | test index {test_idx}\n"
                 f"True: {class_label(metadata, label)} | Predicted: {class_label(metadata, predicted)} | {status}",
                 fontsize=11)
    fig.text(0.5, 0.012, f"Source: {source_type} | Predicted-class logit: {logit:.3f} | Bias: {bias:+.3f}",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0.01, 0.035, 0.99, 0.93), h_pad=0.45, w_pad=0.65)
    stem = f"test_{test_idx:05d}_{Path(filename).stem}"
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Test index {test_idx} ({filename}) | true={label} | predicted={predicted} | {status} | logit={logit:.5f}")


def main():
    args = parse_cli()
    root = args.experiment_dir
    fed_config = yaml.safe_load((root / "fed_config.yaml").read_text())
    config = copy.deepcopy(viz.load_saved_client_config(root / "local_client_config.yaml"))
    mode = fed_config["federation"]["mode"]
    round_index = int(fed_config["num-rounds"]) - 1
    if round_index < 0 or not 0 <= args.client_id < int(fed_config["num-clients"]):
        raise ValueError("Invalid final round or client ID.")

    round_dir = root / f"round_{round_index:03d}"
    variant, checkpoint = resolve_checkpoint(round_dir, args.client_id, mode, args.variant)
    config.dataset.root = fed_config["client-root-template"].format(client_id=args.client_id)
    local_model = getattr(config, "local_model", "pixpnet")
    if local_model not in {"pixpnet", "protopnet"}:
        raise ValueError(f"Unsupported local model: {local_model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, train_raw, train_norm, test_raw, test_norm = make_data(config, args.num_workers)
    model = build_federated_model(config).to(device)
    if variant == "global":
        viz.load_global(model, checkpoint)
    else:
        viz.load_local(model, checkpoint)
    model.eval()

    metadata = get_metadata(config)
    rf_layer = None
    if local_model == "pixpnet":
        _, rf_data = compute_rf_data(config.model.feature_extractor, metadata.input_size, metadata.input_size, num_classes=1)
        rf_layer = rf_data[model.model.features.last_module_name]

    budget = getattr(config.dataset, "few_examples", 0)
    setting = f"few{budget}" if budget > 0 else "full"
    data_name = f"{config.dataset.name} {setting}"
    print(f"Checkpoint: {checkpoint}\nDataset: {data_name} | train images: {len(train_norm)} | test images: {len(test_norm)}")
    chosen = select_test_examples(model, test_norm, args, device, config.test.batch_size)
    print(f"Selected test indices: {chosen}")
    sample_idxs, fmap_idxs, source_type = source_metadata(model, data, config, mode, variant, round_index, fed_config)

    output_dir = args.output_dir or round_dir / "prediction_explanations" / f"{variant}_client_{args.client_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for test_idx in chosen:
        explain_test_image(model, local_model, metadata, data_name, train_raw, train_norm, test_raw, test_norm,
                           sample_idxs, fmap_idxs, source_type, rf_layer, test_idx, args.client_id, variant, output_dir, cache)
    print(f"Saved figures in {output_dir}")


if __name__ == "__main__":
    main()
