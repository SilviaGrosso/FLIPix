#!/usr/bin/env python3
#python scripts_federation/10_visualize_topk_retrievals.py -e logs/federated/T_partial_sparse_cub3_fs_labeliid_n4 --round x  --client x x  --variant preagg  --protos x x  --topk x --split val/test
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixpnet.lightning.lightning_data import LitData
from pixpnet.data import DATA_MEAN_STD
from pixpnet.utils import flatten_nested_dict, ns_to_nested_ns
from scripts_federation.training_utils import build_federated_model

#topk closest spatial distance to prototype in feature map sorted, class-indipendent

# ============================================================
# Config / data helpers
# ============================================================

def load_saved_client_config(config_path: Path):
    with config_path.open("r", encoding="utf-8") as file:
        config_dict = yaml.safe_load(file)
    return ns_to_nested_ns(flatten_nested_dict(config_dict))


def make_eval_loader_and_classes(base_config, client_id: int, client_root_template: str, num_workers: int, split: str):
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

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.test.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=False,
    )

    class_names = getattr(eval_dataset, "classes", None)
    return eval_loader, class_names


def load_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    del checkpoint


# ============================================================
# Image helpers
# ============================================================

def denormalize_image(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """
    x: 3 x H x W normalized tensor
    returns: 3 x H x W in [0,1]
    """
    x = x.detach().cpu()
    mean = mean[:, None, None]
    std = std[:, None, None]
    x = x * std + mean
    return x.clamp(0.0, 1.0)


def tensor_to_numpy_image(x: torch.Tensor):
    return x.permute(1, 2, 0).cpu().numpy()


def approx_bbox_from_flat_index(flat_idx: int, fmap_h: int, fmap_w: int, img_h: int, img_w: int):
    """
    Quick approximate mapping from feature-map cell to image box.
    Good enough for a fast qualitative check.
    """
    row = flat_idx // fmap_w
    col = flat_idx % fmap_w

    y0 = int(row * img_h / fmap_h)
    y1 = int((row + 1) * img_h / fmap_h)
    x0 = int(col * img_w / fmap_w)
    x1 = int((col + 1) * img_w / fmap_w)

    # safety
    x0 = max(0, min(x0, img_w - 1))
    x1 = max(x0 + 1, min(x1, img_w))
    y0 = max(0, min(y0, img_h - 1))
    y1 = max(y0 + 1, min(y1, img_h))

    return x0, y0, x1, y1


# ============================================================
# Retrieval
# ============================================================

@torch.inference_mode()
def collect_topk_retrievals(
    model: torch.nn.Module,
    loader: DataLoader,
    proto_ids_zero_based: list[int],
    topk: int,
    class_names: list[str] | None,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
):
    """
    For each selected prototype, collect the top-k evaluation images with smallest
    per-image minimum distance to that prototype.

    Saves:
      image, patch crop, label, min distance, bbox
    """
    model.eval()
    protonet = model.model

    results = {p: [] for p in proto_ids_zero_based}

    for batch_idx, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        output = model(x)
        distances = output["distances"]  # B x P x H x W
        flat = distances.flatten(start_dim=2)  # B x P x (H*W)
        min_dists, min_flat_idxs = flat.min(dim=2)  # B x P

        batch_size, num_protos, fmap_hw = flat.shape
        fmap_h = distances.shape[2]
        fmap_w = distances.shape[3]

        for i in range(batch_size):
            img_disp = denormalize_image(x[i], mean, std)
            img_h = img_disp.shape[1]
            img_w = img_disp.shape[2]
            label_int = int(y[i].item())
            label_name = class_names[label_int] if class_names is not None else str(label_int)

            for p in proto_ids_zero_based:
                d = float(min_dists[i, p].item())
                flat_idx = int(min_flat_idxs[i, p].item())
                x0, y0, x1, y1 = approx_bbox_from_flat_index(flat_idx, fmap_h, fmap_w, img_h, img_w)
                patch = img_disp[:, y0:y1, x0:x1].clone()

                results[p].append(
                    {
                        "distance": d,
                        "image": img_disp.clone(),
                        "patch": patch,
                        "label_int": label_int,
                        "label_name": label_name,
                        "bbox": (x0, y0, x1, y1),
                        "flat_idx": flat_idx,
                        "batch_idx": batch_idx,
                        "in_batch_idx": i,
                    }
                )

    # keep best top-k
    for p in results:
        results[p].sort(key=lambda rec: rec["distance"])
        results[p] = results[p][:topk]

    return results


# ============================================================
# Plotting
# ============================================================

def save_proto_figure(
    records: list[dict],
    proto_id_zero_based: int,
    proto_class_name: str,
    variant: str,
    client_id: int,
    round_index: int,
    out_path: Path,
    split: str,
):
    topk = len(records)
    if topk == 0:
        return

    fig, axes = plt.subplots(topk, 2, figsize=(8, 3 * topk))
    if topk == 1:
        axes = [axes]

    fig.suptitle(
        f"Round {round_index:03d} | client {client_id} | {variant} | "
        f"P{proto_id_zero_based + 1} (class={proto_class_name})\n"
        f"Top-{topk} retrieved {split.upper()} images for this prototype",
        fontsize=12,
    )

    for rank, rec in enumerate(records):
        ax_img, ax_patch = axes[rank]

        img = tensor_to_numpy_image(rec["image"])
        patch_img = tensor_to_numpy_image(rec["patch"])
        x0, y0, x1, y1 = rec["bbox"]

        ax_img.imshow(img)
        rect = patches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            linewidth=2, edgecolor="red", facecolor="none"
        )
        ax_img.add_patch(rect)
        ax_img.set_title(
            f"rank {rank + 1} | label={rec['label_name']}\n"
            f"dist={rec['distance']:.6f}"
        )
        ax_img.axis("off")

        ax_patch.imshow(patch_img)
        ax_patch.set_title(f"retrieved patch\nflat_idx={rec['flat_idx']}")
        ax_patch.axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Visualize top-k retrieved evaluation images/patches for selected prototypes."
    )
    parser.add_argument(
        "-e", "--experiment-dir", type=Path, required=True,
        help="Experiment directory containing fed_config.yaml and local_client_config.yaml",
    )
    parser.add_argument("--round", type=int, default=4, help="Round index, e.g. 4")
    parser.add_argument(
        "--client", type=int, nargs="+", default=None,
        help="Client ids, e.g. 0 1 2 3 (default: all clients)",
    )
    parser.add_argument(
        "--variant", choices=["preagg", "personalized", "local_last", "global"], nargs="+",
        default=None,
        help="Checkpoint variants to inspect (default: local_last global)",
    )
    parser.add_argument(
        "--global-ckpt", type=Path, default=None,
        help="Optional path to the shared global checkpoint (default: round_XXX/global.ckpt)",
    )
    parser.add_argument(
        "--protos", type=int, nargs="+", required=True,
        help="Prototype ids in 1-based format, e.g. 8 9",
    )
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--split", choices=["val", "test"], default="val", help="Evaluation split.")
    args = parser.parse_args()

    experiment_root = args.experiment_dir
    if not experiment_root.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_root}")

    fed_config_path = experiment_root / "fed_config.yaml"
    client_config_path = experiment_root / "local_client_config.yaml"
    if not fed_config_path.is_file():
        raise FileNotFoundError(f"Missing {fed_config_path}")
    if not client_config_path.is_file():
        raise FileNotFoundError(f"Missing {client_config_path}")

    with fed_config_path.open("r", encoding="utf-8") as file:
        fed_config = yaml.safe_load(file)

    base_config = load_saved_client_config(client_config_path)
    is_fedadapter = getattr(base_config, "local_model", "pixpnet") == "fedadapterproto"
    if args.variant is None:
        args.variant = ["local_last"] if is_fedadapter else ["local_last", "global"]
    if is_fedadapter and any(variant != "local_last" for variant in args.variant):
        raise ValueError("FedAdapterProto provides local_last checkpoints; server targets are not a global classifier")
    num_clients = int(fed_config["num-clients"])
    num_rounds = int(fed_config["num-rounds"])
    client_root_template = fed_config["client-root-template"]

    client_ids = list(dict.fromkeys(args.client if args.client is not None else range(num_clients)))
    for client_id in client_ids:
        if client_id < 0 or client_id >= num_clients:
            raise ValueError(f"Invalid client id {client_id}; valid ids are 0 to {num_clients - 1}")
    if args.round < 0 or args.round >= num_rounds:
        raise ValueError(f"Invalid round index {args.round}")

    proto_ids_zero_based = [p - 1 for p in args.protos]
    num_prototypes = int(base_config.model.num_prototypes)
    for p0 in proto_ids_zero_based:
        if p0 < 0 or p0 >= num_prototypes:
            raise ValueError(f"Invalid prototype id (1-based): {p0 + 1}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    round_dir = experiment_root / f"round_{args.round:03d}"

    # Build the model once, then replace its weights with each requested checkpoint.
    model_config = copy.deepcopy(base_config)
    model_config.dataset.root = client_root_template.format(client_id=0)
    model_config.dataset.needs_unaugmented = False
    model = build_federated_model(model_config).to(device)
    model.eval()

    mean_values, std_values = DATA_MEAN_STD[base_config.dataset.name.upper().replace("-", "")]
    mean = torch.tensor(mean_values, dtype=torch.float32)
    std = torch.tensor(std_values, dtype=torch.float32)

    for variant in dict.fromkeys(args.variant):
        if variant == "global":
            # The same checkpoint is evaluated independently on every client's evaluation set.
            checkpoint_path = args.global_ckpt if args.global_ckpt is not None else round_dir / "global.ckpt"
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Missing global checkpoint: {checkpoint_path}")
            load_checkpoint(model, checkpoint_path)
            print(f"Loaded shared global checkpoint: {checkpoint_path}")

        for client_id in client_ids:
            if variant != "global":
                # Local checkpoints are specific to each client.
                checkpoint_filename = {
                    "preagg": "local_preagg.ckpt",
                    "personalized": "local_personalized.ckpt",
                    "local_last": "local_last.ckpt",
                }[variant]
                checkpoint_path = round_dir / f"client_{client_id}" / checkpoint_filename
                if not checkpoint_path.is_file():
                    raise FileNotFoundError(f"Missing client checkpoint: {checkpoint_path}")
                load_checkpoint(model, checkpoint_path)
                print(f"Loaded client {client_id} checkpoint: {checkpoint_path}")

            eval_loader, class_names = make_eval_loader_and_classes(
                base_config=base_config,
                client_id=client_id,
                client_root_template=client_root_template,
                num_workers=args.num_workers,
                split=args.split,
            )

            proto_classes = model.model.prototype_class_identity.argmax(dim=1).cpu().tolist()
            results = collect_topk_retrievals(
                model=model,
                loader=eval_loader,
                proto_ids_zero_based=proto_ids_zero_based,
                topk=args.topk,
                class_names=class_names,
                mean=mean,
                std=std,
                device=device,
            )

            out_dir = round_dir / f"topk_retrievals_{args.split}" / f"client_{client_id}" / variant
            out_dir.mkdir(parents=True, exist_ok=True)

            for p in proto_ids_zero_based:
                cls_idx = proto_classes[p]
                cls_name = class_names[cls_idx] if class_names is not None else str(cls_idx)
                out_path = out_dir / f"P{p + 1:02d}_top{args.topk}.png"
                save_proto_figure(
                    records=results[p],
                    proto_id_zero_based=p,
                    proto_class_name=cls_name,
                    variant=variant,
                    client_id=client_id,
                    round_index=args.round,
                    out_path=out_path,
                    split=args.split,
                )
                print(f"Saved: {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
