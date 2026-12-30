#!/usr/bin/env python3

# RUN:
# python scripts_federation/6_eval_explainability_NEWHEATMAPS.py -e logs/federated/NAME_EXPERIMENT_FOLDER --split val
# Final round only; all generated files are isolated in explainability_NEWHM.

from __future__ import annotations

import argparse
import copy
import gc
import os.path as osp
import sys
from pathlib import Path
from typing import Tuple, Union

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from pytorch_lightning import seed_everything
from skimage.transform import resize
from torchvision.transforms import functional as TVF


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from pixpnet.data import get_datasets, get_metadata, uses_explicit_splits
from pixpnet.lightning.lightning_data import LitData
from pixpnet.protonets.push import (_update_prototypes_on_batch, normalized_projection_gaps)
from pixpnet.symbolic.models import compute_rf_data
from pixpnet.utils import flatten_nested_dict, ns_to_nested_ns
from pixpnet.utils_torch import slices_to_bboxes, take_rf
from scripts_federation.training_utils import build_federated_model
from scripts_federation.aggregation_utils import MYTH_PM_SHARED_KEYS, PARTIAL_AGGREGATION_MODES


# =====================================================================
# CLI
# =====================================================================


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate final-round explainability and reconstruct MyTH-PM pre-push heatmaps.')
    parser.add_argument(
        '-e',
        '--experiment-dir',
        type=Path,
        required=True,
        help='Experiment directory containing fed_config.yaml and local_client_config.yaml.',
    )
    parser.add_argument('--num-workers', type=int, default=11)
    parser.add_argument('--purity-k', type=int, default=10)
    parser.add_argument('--split', choices=['val', 'test'], default='val', help='Evaluation split for prototype purity.')
    args = parser.parse_args()
    if args.purity_k < 1:
        parser.error('--purity-k must be positive.')
    return args


def load_saved_client_config(config_path: Path) -> argparse.Namespace:
    """
    Load local_client_config.yaml exactly as saved by 4_run_federated.py.
    """
    with config_path.open('r', encoding='utf-8') as file:
        config_dict = yaml.safe_load(file)
    if not isinstance(config_dict, dict):
        raise ValueError(f'Invalid saved client config: {config_path}')
    return ns_to_nested_ns(flatten_nested_dict(config_dict))


# =====================================================================
# CHECKPOINTS
# =====================================================================


def load_local(model: torch.nn.Module, path: Path) -> None:
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    del checkpoint


def load_global(model: torch.nn.Module, path: Path) -> None:
    state_dict = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    del state_dict


def load_myth_pm_postagg_prepush(model: torch.nn.Module, preagg_path: Path, shared_path: Path) -> None:
    """Restore the local model after server broadcast, before real push and last-layer training."""
    checkpoint = torch.load(preagg_path, map_location='cpu', weights_only=False)
    shared_state = torch.load(shared_path, map_location='cpu', weights_only=True)
    if set(shared_state) != set(MYTH_PM_SHARED_KEYS):
        raise ValueError(f'Unexpected MyTH-PM shared state keys in {shared_path}: {set(shared_state)}')
    state_dict = checkpoint['state_dict']
    state_dict.update(shared_state)
    model.load_state_dict(state_dict, strict=True)
    model.eval()


# =====================================================================
# DATA
# =====================================================================


def make_client_data(base_config, client_id: int, client_root_template: str, num_workers: int):
    """
    Create:

      - the fixed local train, validation and test datasets;
      - unaugmented train datasets for push and visualization.

    The same preprocessing pipeline is used for PixPNet and ProtoPNet.
    """
    config = copy.deepcopy(base_config)
    config.dataset.root = client_root_template.format(client_id=client_id)
    # Explainability needs deterministic unaugmented local TRAIN data.
    config.dataset.needs_unaugmented = True
    seed_everything(config.seed, workers=True)
    if not uses_explicit_splits(config):
        raise ValueError('Federated explainability requires explicit train/val/test splits (CUB3 or EMOJI).')
    data = LitData(config, num_workers=num_workers)
    data.setup()
    _, train_raw, _, _ = get_datasets(config, normalize=False, augment=False)
    train_norm = data.train_no_aug

    # Stored push indices refer to positions in the original train ImageFolder.
    if (list(train_raw.indices) != list(train_norm.indices)
            or train_raw.dataset.samples != train_norm.dataset.samples):
        raise ValueError(f'Inconsistent train visualization indices for client {client_id}.')
    return (data, train_raw, train_norm)


# =====================================================================
# VISUALIZATION HELPERS
# =====================================================================


def rescale_image(img: Union[torch.Tensor, np.ndarray, Tuple], meta_size: int, max_size: int=256):
    if meta_size < max_size:
        return img
    scaler = max_size / meta_size
    if isinstance(img, torch.Tensor):
        _, h, w = img.size()
        return TVF.resize(img, [round(h * scaler), round(w * scaler)])
    if isinstance(img, np.ndarray):
        h, w, _ = img.shape
        return resize(img, [round(h * scaler), round(w * scaler)])
    if isinstance(img, tuple):
        (x, y), width, height = img
        return ((x * scaler, y * scaler), width * scaler, height * scaler)
    raise NotImplementedError(type(img))


def min_max_norm(arr, min=None, max=None, inplace=True):
    if not inplace:
        arr = arr.copy()
    arr -= arr.min() if min is None else min
    arr /= arr.max() if max is None else max - min
    return arr


def overlay_heatmap(
    img: np.ndarray,
    heatmap: np.ndarray,
    heatmap_weight: float=0.4,
    cmap: str='jet',
    data_format: str='channels_first',
):
    if data_format == 'channels_first':
        img = img.transpose((1, 2, 0))
        if heatmap.ndim == 3:
            heatmap = heatmap.transpose((1, 2, 0))
    if heatmap.ndim == 3:
        heatmap = heatmap.squeeze(axis=2)
    cmap = mpl.colormaps[cmap]
    overlay = cmap(heatmap)[:, :, :3] * heatmap_weight + img * (1.0 - heatmap_weight)
    return np.clip(overlay, 0.0, 1.0)


def find_high_activation_crop(activation_map, percentile=95):
    """Original ProtoPNet/MyTH percentile-based bounding box (exclusive upper bounds)."""
    threshold = np.percentile(activation_map, percentile)
    ys, xs = np.where(activation_map >= threshold)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def myth_overlay_heatmap(x_raw, activation_map):
    """MyTH-style image normalization and overlay using Matplotlib JET."""

    img = x_raw.detach().cpu().numpy().transpose(1, 2, 0)
    img_range = np.ptp(img)
    img = (img - img.min()) / img_range if img_range > 0 else np.zeros_like(img)

    heatmap = activation_map - activation_map.min()
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    heatmap = mpl.colormaps['jet'](np.uint8(255 * heatmap))[..., :3].astype(np.float32)
    overlay = 0.5 * img + 0.3 * heatmap
    return img, overlay


def safe_filename(dataset, idx: int) -> str:
    """
    Best-effort filename lookup for ImageFolder-like datasets.
    """
    base = dataset
    real_idx = idx
    while hasattr(base, 'dataset'):
        if hasattr(base, 'indices'):
            real_idx = int(base.indices[real_idx])
        base = base.dataset
    for attr in ('samples', 'imgs'):
        if hasattr(base, attr):
            try:
                return osp.basename(getattr(base, attr)[real_idx][0])
            except (IndexError, TypeError):
                pass
    return '<unknown>'


# =====================================================================
# DRY / FAKE PUSH
# =====================================================================


@torch.inference_mode()
def fake_push_metadata(model: torch.nn.Module, train_loader, duplicate_filter: str):
    """
    Find the nearest local TRAIN patch for every prototype without replacing
    prototype_vectors.
    PixPNet can use its configured duplicate filter.
    ProtoPNet uses duplicate_filter='none', matching the original nearest-patch search.
    """
    protonet = model.model
    was_training = protonet.training
    protonet.eval()
    device = protonet.prototype_vectors.device
    dtype = protonet.prototype_vectors.dtype
    min_proto_dists = torch.full((protonet.num_prototypes,), torch.inf, dtype=dtype, device=device)
    min_fmap_patches = torch.zeros(protonet.prototype_shape, dtype=dtype, device=device)
    min_sample_idxs = torch.full_like(protonet.corresponding_sample_idxs, -1)
    min_fmap_idxs = torch.full_like(protonet.min_fmap_idxs, -1)
    for sample_idxs, x, y in train_loader:
        _update_prototypes_on_batch(
            sample_idxs=sample_idxs,
            x=x.to(device),
            y=y.to(device),
            protonet=protonet,
            min_proto_dists=min_proto_dists,
            min_fmap_patches=min_fmap_patches,
            min_sample_idxs=min_sample_idxs,
            min_fmap_idxs=min_fmap_idxs,
            class_specific=protonet.class_specific,
            preprocess_func=None,
            proto_layer_stride=protonet.prototype_layer_stride,
            duplicate_filter=duplicate_filter,
        )
    projection_gaps = normalized_projection_gaps(protonet, min_fmap_patches)
    if was_training:
        protonet.train()
    return (
        min_sample_idxs.detach().cpu().long(),
        min_fmap_idxs.detach().cpu().long(),
        projection_gaps.detach().cpu().float(),
    )

def load_pre_push_projection_gaps(path: Path, num_prototypes: int):
    if not path.is_file():
        return None

    gaps = torch.load(path, map_location="cpu", weights_only=True).float()

    if gaps.shape != (num_prototypes,):
        raise ValueError(f"Invalid projection-gap shape in {path}: {tuple(gaps.shape)}")

    return gaps


# =====================================================================
# PURITY
# =====================================================================


@torch.inference_mode()


def prototype_purity(model: torch.nn.Module, eval_loader, k: int):
    """
    Class-independent top-k retrieval on the local validation or test set.

    Each image contributes only its closest spatial patch to each prototype.
    """
    protonet = model.model
    protonet.eval()
    device = protonet.prototype_vectors.device
    num_prototypes = protonet.num_prototypes
    top_distances = torch.empty((num_prototypes, 0), device=device)
    top_labels = torch.empty((num_prototypes, 0), dtype=torch.long, device=device)
    for x, y in eval_loader:
        x = x.to(device)
        y = y.to(device)
        _, distances = protonet.prototype_distances(x)
        # B x P x H x W -> P x B
        per_image_distances = distances.flatten(start_dim=2).min(dim=2).values.T
        batch_labels = y[None, :].expand(num_prototypes, -1)
        candidate_distances = torch.cat([top_distances, per_image_distances], dim=1)
        candidate_labels = torch.cat([top_labels, batch_labels], dim=1)
        keep = min(k, candidate_distances.shape[1])
        top_distances, indices = torch.topk(candidate_distances, k=keep, dim=1, largest=False)
        top_labels = candidate_labels.gather(dim=1, index=indices)
    proto_classes = protonet.prototype_class_identity.argmax(dim=1).to(device)
    purity = (top_labels == proto_classes[:, None]).float().mean(dim=1)
    assert torch.all(purity >= 0.0)
    assert torch.all(purity <= 1.0)
    return (purity.cpu(), top_labels.cpu())


# =====================================================================
# HEATMAP
# =====================================================================


def get_pixel_heatmaps(
    model: torch.nn.Module,
    local_model: str,
    x_norm: torch.Tensor,
    proto_dists: torch.Tensor,
) -> np.ndarray:
    """
    Map latent prototype similarities to pixel space.

    PixPNet:
        receptive-field-aware pixel_space_map()

    ProtoPNet:
        standard bicubic upsampling of the latent activation map (PyTorch)
    """
    protonet = model.model
    device = protonet.prototype_vectors.device
    x_norm = x_norm.to(device)
    if local_model in {'protopnet', 'fedadapterproto'}:
        heatmaps = protonet.pixel_space_upscale(x_norm, proto_dists)
    elif local_model == 'pixpnet':
        heatmaps = protonet.pixel_space_map(x_norm, proto_dists, sigma_factor=1.0)[0]
    else:
        raise ValueError(f'Unknown local model: {local_model}')
    return heatmaps.detach().cpu().numpy()


# =====================================================================
# PROTOTYPE FIGURE
# =====================================================================


@torch.inference_mode()


def save_prototype_figure(
    model: torch.nn.Module,
    local_model: str,
    metadata,
    train_raw,
    train_norm,
    rf_layer,
    sample_idxs: torch.Tensor,
    fmap_idxs: torch.Tensor,
    projection_gaps: torch.Tensor | None,
    output_path: Path,
    title: str,
):
    """
    Show prototype information, nearest source image, model-specific patch
    and heatmap (receptive field for PixPNet, high activation crop for ProtoPNet).
    """
    if output_path.is_file():
        print(f'Skipping existing figure: {output_path}')
        return

    protonet = model.model
    protonet.eval()
    device = protonet.prototype_vectors.device
    num_prototypes = protonet.num_prototypes
    proto_classes = protonet.prototype_class_identity.argmax(dim=1).cpu()
    fig, axes = plt.subplots(num_prototypes, 4, figsize=(14, 3 * num_prototypes), squeeze=False)
    patch_header = 'High activation crop' if local_model in {'protopnet', 'fedadapterproto'} else 'Nearest train patch'
    headers = ['Proto info', 'Train image + bbox', patch_header, 'Heatmap overlay']
    for col, header in enumerate(headers):
        axes[0, col].set_title(header)
    # Push stores original ImageFolder indices; the reduced train has different positions.
    train_positions = {int(idx): pos for pos, idx in enumerate(train_norm.indices)}
    for p in range(num_prototypes):
        ax_info, ax_img, ax_patch, ax_heat = axes[p]
        idx = int(sample_idxs[p])
        if idx < 0:
            ax_info.text(0.02, 0.5, f'P{p + 1}\nno matching sample', va='center', family='monospace')
            for ax in (ax_info, ax_img, ax_patch, ax_heat):
                ax.axis('off')
            continue
        if idx not in train_positions:
            raise ValueError(f'Prototype P{p + 1}: original train index {idx} is outside the effective training subset.')
        pos = train_positions[idx]
        idx_raw, x_raw, y = train_raw[pos]
        idx_norm, x_norm, y_norm = train_norm[pos]
        assert int(idx_raw) == idx
        assert int(idx_norm) == idx
        assert y == y_norm

        # -------------------------------------------------------------
        # Prototype info
        # -------------------------------------------------------------

        proto_class = int(proto_classes[p])
        proto_class_txt = metadata.label_names[proto_class] if metadata.label_names is not None else str(proto_class)
        y_txt = metadata.label_names[y] if metadata.label_names is not None else str(y)
        fname = safe_filename(train_raw, pos)
        projection_gap_txt = (
            f"{float(projection_gaps[p]):.6f}"
            if projection_gaps is not None
            else "n/a"
        )

        info = (
            f'P{p + 1}\n'
            f'proto_idx: {p}\n'
            f'proto_cls: {proto_class_txt}\n'
            f'train_idx: {idx}\n'
            f'train_y: {y_txt}\n'
            f'file: {fname}\n'
            f'proj_gap: {projection_gap_txt}'
        )

        ax_info.text(0.02, 0.5, info, va='center', ha='left', fontsize=10, family='monospace')
        ax_info.axis('off')

        # -------------------------------------------------------------
        # ProtoPNet/MyTH-style visualization
        # -------------------------------------------------------------

        if local_model in {'protopnet', 'fedadapterproto'}:
            # Use the prototypes of the supplied model state (pre-push or post-push).
            result = model(x_norm[None].to(device), return_features=True)
            heatmaps = get_pixel_heatmaps(model=model, local_model=local_model, x_norm=x_norm, proto_dists=result['distances'])
            activation_map = heatmaps[p]
            y0, y1, x0, x1 = find_high_activation_crop(activation_map)

            img, overlay = myth_overlay_heatmap(x_raw, activation_map)
            bbox = ((x0, y0), x1 - x0, y1 - y0)
            patch = img[y0:y1, x0:x1]

            ax_img.imshow(img[..., 0] if img.shape[2] == 1 else img, cmap='gray' if img.shape[2] == 1 else None)
            ax_img.add_patch(patches.Rectangle(*bbox, linewidth=2, edgecolor='r', facecolor='none'))
            ax_img.axis('off')

            ax_patch.imshow(patch[..., 0] if patch.shape[2] == 1 else patch, cmap='gray' if patch.shape[2] == 1 else None)
            ax_patch.axis('off')

            ax_heat.imshow(overlay)
            ax_heat.add_patch(patches.Rectangle(*bbox, linewidth=1.5, edgecolor='w', facecolor='none'))
            ax_heat.axis('off')
            continue

        # -------------------------------------------------------------
        # Full source image + receptive-field bbox (PixPNet)
        # -------------------------------------------------------------

        fmap_h_start, fmap_h_end, fmap_w_start, fmap_w_end = [int(v) for v in fmap_idxs[p]]
        rf_feat = take_rf(rf_layer, fmap_h_start, fmap_h_end, fmap_w_start, fmap_w_end)
        bboxes = slices_to_bboxes(rf_feat.as_slices(all_channels=True))

        img = rescale_image(x_raw, metadata.input_size).numpy().transpose(1, 2, 0)
        ax_img.imshow(img[..., 0] if img.shape[2] == 1 else img, cmap='gray' if img.shape[2] == 1 else None)
        for bbox in bboxes:
            bbox = rescale_image(bbox, metadata.input_size)
            ax_img.add_patch(patches.Rectangle(*bbox, linewidth=2, edgecolor='r', facecolor='none'))
        ax_img.axis('off')

        # -------------------------------------------------------------
        # Corresponding pixel-space receptive-field patch
        # -------------------------------------------------------------

        patch = rf_feat.take_from(x_raw[None], all_channels=True).squeeze(0)
        patch = rescale_image(patch, metadata.input_size).numpy().transpose(1, 2, 0)
        ax_patch.imshow(patch[..., 0] if patch.shape[2] == 1 else patch, cmap='gray' if patch.shape[2] == 1 else None)
        ax_patch.axis('off')

        # -------------------------------------------------------------
        # Model-specific heatmap on selected train image
        # -------------------------------------------------------------

        result = model(x_norm[None].to(device), return_features=True)
        proto_dists = result['distances']
        heatmaps = get_pixel_heatmaps(model=model, local_model=local_model, x_norm=x_norm, proto_dists=proto_dists)
        heatmap = min_max_norm(heatmaps[p][None, ...])
        overlay = overlay_heatmap(x_raw.numpy(), heatmap, heatmap_weight=0.4)
        overlay = rescale_image(overlay, metadata.input_size)
        ax_heat.imshow(overlay)
        for bbox in bboxes:
            bbox = rescale_image(bbox, metadata.input_size)
            ax_heat.add_patch(patches.Rectangle(*bbox, linewidth=1.5, edgecolor='w', facecolor='none'))
        ax_heat.axis('off')
    fig.suptitle(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.995))
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# =====================================================================
# PURITY + ProjectionGap LOG
# =====================================================================


def append_purity(
    output_path: Path,
    model: torch.nn.Module,
    model_type: str,
    client_id: int,
    purities: torch.Tensor,
    retrieved_labels: torch.Tensor,
):
    proto_classes = model.model.prototype_class_identity.argmax(dim=1).cpu()
    lines = [f'\n{model_type.upper()} CLIENT {client_id}\n']
    for p in range(model.model.num_prototypes):
        labels = retrieved_labels[p]
        proto_class = proto_classes[p]
        purity_check = (labels == proto_class).float().mean().item()
        purity = float(purities[p])
        assert 0.0 <= purity <= 1.0
        assert abs(purity - purity_check) < 1e-06, (
            f'Purity mismatch for P{p + 1}: computed={purity}, from_labels={purity_check}'
        )
        lines.append(
            f'P{p + 1} proto_idx={p} class={int(proto_class)} '
            f'purity={100 * purity:.1f}% retrieved_labels={labels.tolist()}\n'
        )
    with output_path.open('a', encoding='utf-8') as file:
        file.write(''.join(lines))

def append_projection_gap(
    output_path: Path,
    model: torch.nn.Module,
    model_type: str,
    client_id: int,
    projection_gaps: torch.Tensor | None,
    source: str,
):
    proto_classes = (model.model.prototype_class_identity.argmax(dim=1).cpu())

    lines = [f"\n{model_type.upper()} CLIENT {client_id}\n"]

    for p in range(model.model.num_prototypes):
        if projection_gaps is None:
            gap_txt = "NA"
        else:
            gap_txt = f"{float(projection_gaps[p]):.8g}"

        lines.append(
            f"P{p + 1} "
            f"proto_idx={p} "
            f"class={int(proto_classes[p])} "
            f"projection_gap={gap_txt} "
            f"source={source}\n"
        )

    with output_path.open('a', encoding='utf-8') as file:
        file.write(''.join(lines))


# =====================================================================
# MAIN
# =====================================================================


def main() -> None:
    args = parse_cli()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    experiment_root = args.experiment_dir
    if not experiment_root.is_dir():
        raise FileNotFoundError(f'Experiment directory not found: {experiment_root}')
    fed_config_path = experiment_root / 'fed_config.yaml'
    if not fed_config_path.is_file():
        raise FileNotFoundError(f'Saved federation config not found: {fed_config_path}')
    with fed_config_path.open('r', encoding='utf-8') as file:
        fed_config = yaml.safe_load(file)
    federation_mode = fed_config.get('federation', {}).get('mode', 'baseline_pixpnet')
    if federation_mode not in {'baseline_pixpnet', 'myth_gm', 'myth_pm', 'fedadapterproto', *PARTIAL_AGGREGATION_MODES}:
        raise ValueError(f'Unknown federation mode in {fed_config_path}: {federation_mode}')
    try:
        num_clients = int(fed_config['num-clients'])
        num_rounds = int(fed_config['num-rounds'])
        client_root_template = fed_config['client-root-template']
    except KeyError as exc:
        raise KeyError(f'Missing required key in saved federation config {fed_config_path}: {exc.args[0]}') from exc
    if num_rounds < 1:
        raise ValueError('num-rounds must be positive.')
    round_indices = (num_rounds - 1,)
    print(f'Evaluating final round only: {round_indices[0]:03d}')
    client_config_path = experiment_root / 'local_client_config.yaml'
    if not client_config_path.is_file():
        raise FileNotFoundError(f'Saved local client config not found: {client_config_path}')
    base_config = load_saved_client_config(client_config_path)
    local_model = getattr(base_config, 'local_model', 'pixpnet')
    if local_model not in {'pixpnet', 'protopnet', 'fedadapterproto'}:
        raise ValueError(f'Unknown local model: {local_model}')
    # ProtoPNet follows the original nearest-patch search, without
    # PixPNet's duplicate filtering.
    fake_push_duplicate_filter = 'none' if local_model in {'protopnet', 'fedadapterproto'} else base_config.train.push_duplicate_filter
    print(f'Local model: {local_model}')
    print(f'Evaluation split: {args.split} (purity only; push and projection gap use train)')

    is_partial = federation_mode in PARTIAL_AGGREGATION_MODES

    # --------------------------------------------------------------
    # Build one model and repeatedly replace its state_dict.
    # --------------------------------------------------------------

    model_config = copy.deepcopy(base_config)
    model_config.dataset.root = client_root_template.format(client_id=0)
    model = build_federated_model(model_config).to(device)
    model.eval()

    # --------------------------------------------------------------
    # Receptive-field information.
    # --------------------------------------------------------------

    metadata = get_metadata(base_config)
    rf_layer = None
    if local_model != 'fedadapterproto':
        _, rf_data = compute_rf_data(
            base_config.model.feature_extractor,
            metadata.input_size,
            metadata.input_size,
            num_classes=1,
        )
        assert model.model.features.last_module_name == base_config.model.feature_layer
        rf_layer = rf_data[model.model.features.last_module_name]

    # --------------------------------------------------------------
    # Initialize separate purity and projection-gap logs for the final round.
    # --------------------------------------------------------------

    for round_index in round_indices:
        explain_dir = experiment_root / f'round_{round_index:03d}' / 'explainability_NEWHM'
        explain_dir.mkdir(parents=True, exist_ok=True)
        purity_path = explain_dir / f'purity_{args.split}_NEWHM.txt'
        purity_path.write_text(
            (
                f'ROUND {round_index:03d}\n'
                f'Federation mode: {federation_mode}\n'
                f'Local model: {local_model}\n'
                f'Top-k: {args.purity_k}\n'
                f'Evaluation split: {args.split}\n'
                f'Purity retrieval: class-independent, one best patch per {args.split} image\n'
            ),
            encoding='utf-8',
        )

        projection_gap_path = explain_dir  / "projection_gap_NEWHM.txt"
        projection_gap_path.write_text(
            (
                f"ROUND {round_index:03d}\n"
                f"Local model: {local_model}\n"
                f"Patch selection distance: {model.model.distance}\n"
                "Projection gap: normalized distance between each prototype "
                "and the class-specific train patch selected by real/fake push.\n"
                "Definition: ||p-z||_2 / (||p||_2 + ||z||_2 + eps).\n"
                "Range: [0, 1]. Lower is better.\n"
            ),
            encoding="utf-8",
        )

    # ==============================================================
    # CLIENT BY CLIENT
    # ==============================================================

    for client_id in range(num_clients):
        print(
            '\n============================================================\n'
            f'CLIENT {client_id}\n'
            '============================================================'
        )
        data, train_raw, train_norm = make_client_data(
            base_config=base_config,
            client_id=client_id,
            client_root_template=client_root_template,
            num_workers=args.num_workers,
        )
        train_loader = data.train_no_aug_dataloader()
        eval_loader = data.val_dataloader() if args.split == 'val' else data.test_dataloader()
        for round_index in round_indices:
            print(f'\n--- round {round_index:03d} ---')
            round_dir = experiment_root / f'round_{round_index:03d}'
            explain_dir = round_dir / 'explainability_NEWHM'
            purity_path = explain_dir / f'purity_{args.split}_NEWHM.txt'

            if federation_mode == "myth_pm" or is_partial:
                variants = ("preagg", "personalized")

                for variant in variants:
                    checkpoint_path = round_dir / f"client_{client_id}" / f"local_{variant}.ckpt"
                    load_local(model, checkpoint_path)

                    if is_partial and variant == "preagg":
                        # Partial FL: original PixPNet real push at the final local epoch.
                        protonet = model.model
                        sample_idxs = protonet.corresponding_sample_idxs.detach().cpu().long().clone()
                        fmap_idxs = protonet.min_fmap_idxs.detach().cpu().long().clone()

                        gaps_path = checkpoint_path.parent / "pre_push_projection_gaps.pt"
                        projection_gaps = load_pre_push_projection_gaps(gaps_path, protonet.num_prototypes)

                        if projection_gaps is None:
                            raise FileNotFoundError(f"Missing real pre-push projection gaps: {gaps_path}")
                        if (sample_idxs < 0).any():
                            raise ValueError(f"Missing real-push sample indices: {checkpoint_path}")

                        gap_type = "preagg"
                        gap_source = "real_push_pre"

                    elif variant == "preagg" or is_partial or round_index == 0:
                        # MyTH-PM preagg, MyTH-PM round 0 personalized,
                        # or partial FL personalized: nearest-patch search without replacement.
                        sample_idxs, fmap_idxs, projection_gaps = fake_push_metadata(
                            model=model,
                            train_loader=train_loader,
                            duplicate_filter=fake_push_duplicate_filter if is_partial else "none",
                        )

                        gap_type = "preagg" if variant == "preagg" else "postagg_prepush"
                        gap_source = (
                            "fake_push_round0"
                            if federation_mode == "myth_pm" and variant == "personalized"
                            else "fake_push"
                        )

                    else:
                        # MyTH-PM personalized, rounds >= 1: real post-aggregation push.
                        protonet = model.model
                        sample_idxs = protonet.corresponding_sample_idxs.detach().cpu().long().clone()
                        fmap_idxs = protonet.min_fmap_idxs.detach().cpu().long().clone()

                        gaps_path = checkpoint_path.parent / "pre_push_projection_gaps.pt"
                        projection_gaps = load_pre_push_projection_gaps(gaps_path, protonet.num_prototypes)

                        if projection_gaps is None:
                            raise FileNotFoundError(f"Missing real pre-push projection gaps: {gaps_path}")
                        if (sample_idxs < 0).any():
                            raise ValueError(f"Missing real-push sample indices: {checkpoint_path}")

                        gap_type = "postagg_prepush"
                        gap_source = "real_push_pre"

                    myth_pm_real_push = federation_mode == "myth_pm" and variant == "personalized" and round_index > 0
                    figure_variant = "personalized_postpush" if myth_pm_real_push else variant

                    save_prototype_figure(
                        model=model,
                        local_model=local_model,
                        metadata=metadata,
                        train_raw=train_raw,
                        train_norm=train_norm,
                        rf_layer=rf_layer,
                        sample_idxs=sample_idxs,
                        fmap_idxs=fmap_idxs,
                        projection_gaps=projection_gaps,
                        output_path=explain_dir / f"{figure_variant}_client_{client_id}_NEWHM.png",
                        title=f"Round {round_index:03d} - {figure_variant} client {client_id}",
                    )

                    purity, labels = prototype_purity(model=model, eval_loader=eval_loader, k=args.purity_k)

                    append_purity(
                        output_path=purity_path,
                        model=model,
                        model_type=variant,
                        client_id=client_id,
                        purities=purity,
                        retrieved_labels=labels,
                    )

                    append_projection_gap(
                        output_path=explain_dir / "projection_gap_NEWHM.txt",
                        model=model,
                        model_type=gap_type,
                        client_id=client_id,
                        projection_gaps=projection_gaps,
                        source=gap_source,
                    )

                    # Match the visualization saved during MyTH's original push:
                    # use the same source images but the pre-push global prototypes.
                    # Purity and projection gap above still refer to the original experiment.
                    if myth_pm_real_push:
                        prepush_figure_path = explain_dir / f"personalized_prepush_client_{client_id}_NEWHM.png"
                        if not prepush_figure_path.is_file():
                            load_myth_pm_postagg_prepush(
                                model, checkpoint_path.parent / "local_preagg.ckpt", round_dir / "global_shared.pt",
                            )
                            save_prototype_figure(
                                model=model,
                                local_model=local_model,
                                metadata=metadata,
                                train_raw=train_raw,
                                train_norm=train_norm,
                                rf_layer=rf_layer,
                                sample_idxs=sample_idxs,
                                fmap_idxs=fmap_idxs,
                                projection_gaps=projection_gaps,
                                output_path=prepush_figure_path,
                                title=f"Round {round_index:03d} - personalized prepush client {client_id}",
                            )
                            # No further metric is computed on this visualization-only state.
                            # The next iteration loads a complete checkpoint.

                continue

            # ======================================================
            # LOCAL MODEL
            # ======================================================

            local_path = round_dir / f'client_{client_id}' / 'local_last.ckpt'
            load_local(model, local_path)
            pre_push_gap_path = local_path.parent / "pre_push_projection_gaps.pt"

            local_projection_gaps = load_pre_push_projection_gaps(
                pre_push_gap_path,
                model.model.num_prototypes,
            )

            if local_projection_gaps is not None:
                # Real push: checkpoint already contains the chosen patch
                # metadata. The gap was captured immediately before that push.
                local_sample_idxs = (model.model.corresponding_sample_idxs.detach().cpu().long().clone())
                local_fmap_idxs = (model.model.min_fmap_idxs.detach().cpu().long().clone())
                local_gap_source = "real_push_pre"

            elif base_config.train.push_prototypes:
                # Old real-push checkpoint created before projection-gap
                # instrumentation: the exact pre-push distance is unrecoverable.
                local_sample_idxs = (model.model.corresponding_sample_idxs.detach().cpu().long().clone())

                local_fmap_idxs = (model.model.min_fmap_idxs.detach().cpu().long().clone())

                local_projection_gaps = None
                local_gap_source = "unavailable_pre_push"

            else:
                # No real push: perform the same class-specific search without
                # modifying the prototypes.
                local_sample_idxs, local_fmap_idxs, local_projection_gaps = fake_push_metadata(
                    model=model,
                    train_loader=train_loader,
                    duplicate_filter = fake_push_duplicate_filter)

                local_gap_source = "fake_push"

            save_prototype_figure(
                model=model,
                local_model=local_model,
                metadata=metadata,
                train_raw=train_raw,
                train_norm=train_norm,
                rf_layer=rf_layer,
                sample_idxs=local_sample_idxs,
                fmap_idxs=local_fmap_idxs,
                projection_gaps=local_projection_gaps,
                output_path=explain_dir / f'local_client_{client_id}_NEWHM.png',
                title=f'Round {round_index:03d} - Local client {client_id}',
            )
            local_purity, local_labels = prototype_purity(model=model, eval_loader=eval_loader, k=args.purity_k)
            append_purity(
                output_path=purity_path,
                model=model,
                model_type='local',
                client_id=client_id,
                purities=local_purity,
                retrieved_labels=local_labels,
            )
            append_projection_gap(
                output_path=(explain_dir / "projection_gap_NEWHM.txt"),
                model=model,
                model_type="local",
                client_id=client_id,
                projection_gaps=local_projection_gaps,
                source=local_gap_source,
            )

            # ======================================================
            # GLOBAL MODEL
            # ======================================================

            if federation_mode == 'fedadapterproto':
                continue  # Server targets have no global feature extractor.

            global_path = round_dir / 'global.state_dict.pt'
            load_global(model, global_path)
            global_sample_idxs, global_fmap_idxs, global_projection_gaps = fake_push_metadata(
                model=model,
                train_loader=train_loader,
                duplicate_filter=fake_push_duplicate_filter)

            save_prototype_figure(
                model=model,
                local_model=local_model,
                metadata=metadata,
                train_raw=train_raw,
                train_norm=train_norm,
                rf_layer=rf_layer,
                sample_idxs=global_sample_idxs,
                fmap_idxs=global_fmap_idxs,
                projection_gaps=global_projection_gaps,
                output_path=explain_dir / f'global_client_{client_id}_NEWHM.png',
                title=f'Round {round_index:03d} - Global on client {client_id}',
            )
            global_purity, global_labels = prototype_purity(model=model, eval_loader=eval_loader, k=args.purity_k)
            append_purity(
                output_path=purity_path,
                model=model,
                model_type='global',
                client_id=client_id,
                purities=global_purity,
                retrieved_labels=global_labels,
            )
            append_projection_gap(
                output_path=(explain_dir / "projection_gap_NEWHM.txt"),
                model=model,
                model_type="global",
                client_id=client_id,
                projection_gaps=global_projection_gaps,
                source="fake_push",
            )
        del train_loader
        del eval_loader
        del train_raw
        del train_norm
        del data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f'\nFinal-round explainability completed (purity split: {args.split}).')
    print(f'Outputs: {experiment_root / f"round_{num_rounds - 1:03d}" / "explainability_NEWHM"}')


if __name__ == '__main__':
    main()
