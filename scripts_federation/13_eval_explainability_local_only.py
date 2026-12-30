#!/usr/bin/env python3
# RUN: python scripts_federation/13_eval_explainability_local_only.py -e logs/federated/NAME_EXPERIMENT_FOLDER --split val/test (val is default)

from __future__ import annotations

import copy
import gc
import sys
from importlib import import_module
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

expl = import_module("scripts_federation.6_evaluate_explainability")


def main() -> None:
    args = expl.parse_cli()
    root = args.experiment_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with (root / "fed_config.yaml").open("r", encoding="utf-8") as file:
        fed_config = yaml.safe_load(file)

    if int(fed_config["num-rounds"]) != 1 or fed_config.get("federation", {}).get("mode", "baseline_pixpnet") != "baseline_pixpnet":
        raise ValueError("Local-only evaluation expects single-round baseline_pixpnet.")

    num_clients = int(fed_config["num-clients"])
    local_epochs = int(fed_config["local-epochs"])
    client_root_template = fed_config["client-root-template"]
    base_config = expl.load_saved_client_config(root / "local_client_config.yaml")
    local_model = getattr(base_config, "local_model", "pixpnet")
    save_every = getattr(base_config.train, "save_local_every", 0)
    epochs = [*range(save_every, local_epochs, save_every), local_epochs] if save_every > 0 else [local_epochs]

    model_config = copy.deepcopy(base_config)
    model_config.dataset.root = client_root_template.format(client_id=0)
    model = expl.build_federated_model(model_config).to(device).eval()

    metadata = expl.get_metadata(base_config)
    _, rf_data = expl.compute_rf_data(
        base_config.model.feature_extractor, metadata.input_size, metadata.input_size, num_classes=1,
    )
    assert model.model.features.last_module_name == base_config.model.feature_layer
    rf_layer = rf_data[model.model.features.last_module_name]
    output_root = root / "explainability_local_only"
    print(f"Evaluation split: {args.split} (purity only; push and projection gap use train)")

    for epoch in epochs:
        explain_dir = output_root / f"epoch_{epoch:03d}"
        explain_dir.mkdir(parents=True, exist_ok=True)
        (explain_dir / f"purity_{args.split}.txt").write_text(
            f"EPOCH {epoch:03d}\nLocal model: {local_model}\nTop-k: {args.purity_k}\n"
            f"Evaluation split: {args.split}\n"
            f"Purity retrieval: class-independent, one best patch per {args.split} image\n", encoding="utf-8",
        )
        (explain_dir / "projection_gap.txt").write_text(
            f"EPOCH {epoch:03d}\nLocal model: {local_model}\nPatch selection distance: {model.model.distance}\n"
            "Projection gap: normalized distance between each prototype and the class-specific train patch "
            "selected by real/fake push.\nDefinition: ||p-z||_2 / (||p||_2 + ||z||_2 + eps).\n"
            "Range: [0, 1]. Lower is better.\n", encoding="utf-8",
        )

    for client_id in range(num_clients):
        print(f"\n{'=' * 60}\nLOCAL CLIENT {client_id}\n{'=' * 60}")
        data, train_raw, train_norm = expl.make_client_data(
            base_config, client_id, client_root_template, args.num_workers,
        )
        train_loader = data.train_no_aug_dataloader()
        eval_loader = data.val_dataloader() if args.split == "val" else data.test_dataloader()
        client_dir = root / "round_000" / f"client_{client_id}"

        for epoch in epochs:
            print(f"\n--- epoch {epoch:03d} ---")
            explain_dir = output_root / f"epoch_{epoch:03d}"
            filename = "local_last.ckpt" if epoch == local_epochs else f"local_epoch_{epoch:03d}.ckpt"
            gap_filename = ("pre_push_projection_gaps.pt" if epoch == local_epochs
                            else f"pre_push_projection_gaps_epoch_{epoch:03d}.pt")
            expl.load_local(model, client_dir / filename)
            protonet = model.model
            push_enabled = base_config.train.push_prototypes
            pushed = push_enabled and (epoch == 1 or epoch == local_epochs or epoch % base_config.train.push_every == 0)

            if pushed:
                sample_idxs = protonet.corresponding_sample_idxs.detach().cpu().long().clone()
                fmap_idxs = protonet.min_fmap_idxs.detach().cpu().long().clone()
                projection_gaps = expl.load_pre_push_projection_gaps(client_dir / gap_filename, protonet.num_prototypes)
                gap_source = "real_push_pre" if projection_gaps is not None else "unavailable_pre_push"
                if projection_gaps is None:
                    print(f"[WARNING] Missing pre-push projection gap: {client_dir / gap_filename}")
            else:
                duplicate_filter = "none" if local_model == "protopnet" else base_config.train.push_duplicate_filter
                sample_idxs, fmap_idxs, projection_gaps = expl.fake_push_metadata(model, train_loader, duplicate_filter)
                gap_source = "fake_push"
                if push_enabled:
                    # No real push in this epoch: visualize current nearest patches, but do not mix gaps.
                    projection_gaps = None
                    gap_source = "no_push_this_epoch"

            expl.save_prototype_figure(
                model=model, local_model=local_model, metadata=metadata, train_raw=train_raw, train_norm=train_norm,
                rf_layer=rf_layer, sample_idxs=sample_idxs, fmap_idxs=fmap_idxs, projection_gaps=projection_gaps,
                output_path=explain_dir / f"local_client_{client_id}.png", title=f"Epoch {epoch:03d} - Local client {client_id}",
            )
            purity, labels = expl.prototype_purity(model=model, eval_loader=eval_loader, k=args.purity_k)
            expl.append_purity(explain_dir / f"purity_{args.split}.txt", model, "local", client_id, purity, labels)
            expl.append_projection_gap(explain_dir / "projection_gap.txt", model, "local", client_id, projection_gaps, gap_source)

        del train_loader, eval_loader, train_raw, train_norm, data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nExplainability evaluation completed (purity split: {args.split}): {output_root}")


if __name__ == "__main__":
    main()
