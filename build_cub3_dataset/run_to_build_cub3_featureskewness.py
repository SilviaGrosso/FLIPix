#!/usr/bin/env python3

#python build_cub3_dataset/run_to_build_cub3_featureskewness.py --source-root data/cub200224/CUB_200_2011/images --output-root data/cub3_featureskew_50_25_25 --train-fraction 0.50 --val-fraction 0.25 --test-fraction 0.25 --seed 23 --link-mode hardlink

"""
Build a 3-class CUB-200-2011 feature-skew dataset.

Coarse classes:
    0 = Sparrow
    1 = Warbler
    2 = Tyrannidae

Feature groups:
    group 0 -> assigned to clients 0 and 1
    group 1 -> assigned to clients 2 and 3

For each fine-grained species, GROUP0_SHARE specifies the fraction assigned
to feature group 0; the remaining fraction goes to feature group 1.

The train/val/test split is performed first inside each species, then the same
group-share ratio is applied independently to each split. This keeps the
feature skew present in all three splits.

Output layout is intentionally compatible with the existing
three-split versions of scripts_federation/1_featureskew_data_splitting.py and
scripts_federation/3_materialize_client_datasets.py:

    data/cub3_featureskew_50_25_25/
        train/
            0/
            1/
            2/
        val/
            0/
            1/
            2/
        test/
            0/
            1/
            2/
        image_metadata.csv
        build_config.json

Images are renamed with numeric stems because the current federation scripts
store image IDs as integers.

Example:
    python build_cub3_dataset/run_to_build_cub3_featureskewness.py \
        --source-root data/cub200224/CUB_200_2011/images \
        --output-root data/cub3_featureskew_50_25_25 \
        --train-fraction 0.50 \
        --val-fraction 0.25 \
        --test-fraction 0.25 \
        --seed 23 \
        --link-mode hardlink
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


# Same overlap pattern for every coarse class
GROUP0_SHARES = [1.0, 1.0, 1.0, 1.0, 0.8, 0.5, 0.2, 0.0, 0.0, 0.0, 0.0]


SPARROW_SPECIES = [
    "113.Baird_Sparrow",
    "114.Black_throated_Sparrow",
    "116.Chipping_Sparrow",
    "118.House_Sparrow",
    "120.Fox_Sparrow",
    "122.Harris_Sparrow",
    "123.Henslow_Sparrow",
    "127.Savannah_Sparrow",
    "129.Song_Sparrow",
    "132.White_crowned_Sparrow",
    "133.White_throated_Sparrow",
]


WARBLER_SPECIES = [
    "158.Bay_breasted_Warbler",
    "159.Black_and_white_Warbler",
    "161.Blue_winged_Warbler",
    "162.Canada_Warbler",
    "163.Cape_May_Warbler",
    "164.Cerulean_Warbler",
    "165.Chestnut_sided_Warbler",
    "167.Hooded_Warbler",
    "170.Mourning_Warbler",
    "172.Nashville_Warbler",
    "178.Swainson_Warbler",
]


TYRANNIDAE_SPECIES = [
    "037.Acadian_Flycatcher",
    "038.Great_Crested_Flycatcher",
    "039.Least_Flycatcher",
    "040.Olive_sided_Flycatcher",
    "041.Scissor_tailed_Flycatcher",
    "042.Vermilion_Flycatcher",
    "043.Yellow_bellied_Flycatcher",
    "077.Tropical_Kingbird",
    "078.Gray_Kingbird",
    "102.Western_Wood_Pewee",
    "103.Sayornis",
]


COARSE_CLASSES = {
    0: {
        "name": "Sparrow",
        "species": SPARROW_SPECIES,
    },
    1: {
        "name": "Warbler",
        "species": WARBLER_SPECIES,
    },
    2: {
        "name": "Tyrannidae",
        "species": TYRANNIDAE_SPECIES,
    },
}


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def exact_group0_count(total: int, group0_share: float) -> int:
    """Convert a desired share to an integer count deterministically."""
    return int(total * group0_share + 0.5)


def list_images(folder: Path) -> list[Path]:
    """Return all image files in one CUB species folder."""
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_train_val_test(
    images: list[Path],
    val_fraction: float,
    test_fraction: float,
    rng: random.Random,
) -> dict[str, list[Path]]:
    """Split one species into disjoint train, validation and test pools."""
    images = list(images)
    rng.shuffle(images)

    n_val = int(len(images) * val_fraction + 0.5)
    n_test = int(len(images) * test_fraction + 0.5)
    n_train = len(images) - n_val - n_test

    if min(n_train, n_val, n_test) < 1:
        raise ValueError(f"Cannot create three non-empty splits from {len(images)} images with these fractions.")

    return {
        "train": images[n_test + n_val:],
        "val": images[n_test:n_test + n_val],
        "test": images[:n_test],
    }


def split_feature_groups(
    images: list[Path],
    group0_share: float,
    rng: random.Random,
) -> dict[int, list[Path]]:
    """Apply one feature-group ratio to one species pool."""
    images = list(images)
    rng.shuffle(images)

    n_group0 = exact_group0_count(len(images), group0_share)

    return {
        0: images[:n_group0],
        1: images[n_group0:],
    }


def create_link(source: Path, destination: Path, mode: str) -> None:
    """Materialize one output image without modifying the source CUB dataset."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    if mode == "hardlink":
        os.link(source, destination)
    elif mode == "symlink":
        relative_source = os.path.relpath(source, start=destination.parent)
        destination.symlink_to(relative_source)
    elif mode == "copy":
        shutil.copy2(source, destination)
    else:
        raise ValueError(f"Unsupported link mode: {mode}")


def prepare_output_root(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"{output_root} already exists. Use --overwrite to replace it."
            )
        shutil.rmtree(output_root)

    for split in SPLITS:
        for class_id in COARSE_CLASSES:
            (output_root / split / str(class_id)).mkdir(
                parents=True,
                exist_ok=True,
            )


def validate_species_lists(source_root: Path) -> None:
    for class_info in COARSE_CLASSES.values():
        species = class_info["species"]

        if len(species) != len(GROUP0_SHARES):
            raise ValueError(
                f"{class_info['name']} has {len(species)} species but "
                f"{len(GROUP0_SHARES)} group shares."
            )

        for species_name in species:
            folder = source_root / species_name
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing CUB species folder: {folder}")

            if not list_images(folder):
                raise RuntimeError(f"No images found in CUB species folder: {folder}")


def build_dataset(args: argparse.Namespace) -> None:
    source_root = Path(args.source_root).resolve()
    output_root = Path(args.output_root).resolve()

    if not source_root.is_dir():
        raise FileNotFoundError(f"CUB image root not found: {source_root}")

    if output_root == source_root or output_root in source_root.parents or source_root in output_root.parents:
        raise ValueError("Source and output roots must be separate, non-nested directories.")

    validate_species_lists(source_root)
    for class_info in COARSE_CLASSES.values():
        for species_name in class_info["species"]:
            total = len(list_images(source_root / species_name))
            n_val = int(total * args.val_fraction + 0.5)
            n_test = int(total * args.test_fraction + 0.5)
            if min(total - n_val - n_test, n_val, n_test) < 1:
                raise ValueError(f"Invalid split sizes for {species_name}: {total} source images.")

    prepare_output_root(output_root, overwrite=args.overwrite)

    rng = random.Random(args.seed)
    metadata_rows = []
    image_id = 0

    summary = defaultdict(lambda: defaultdict(Counter))
    species_summary = []

    for class_id, class_info in COARSE_CLASSES.items():
        coarse_name = class_info["name"]
        species_names = class_info["species"]

        for species_name, group0_share in zip(species_names, GROUP0_SHARES):
            source_folder = source_root / species_name
            source_images = list_images(source_folder)

            split_images = split_train_val_test(
                images=source_images,
                val_fraction=args.val_fraction,
                test_fraction=args.test_fraction,
                rng=rng,
            )

            species_counts = {
                "coarse_class": class_id,
                "coarse_name": coarse_name,
                "species": species_name,
                "source_total": len(source_images),
                "group0_share": group0_share,
                "group1_share": 1.0 - group0_share,
            }

            for split in SPLITS:
                group_images = split_feature_groups(
                    images=split_images[split],
                    group0_share=group0_share,
                    rng=rng,
                )

                species_counts[f"{split}_group0"] = len(group_images[0])
                species_counts[f"{split}_group1"] = len(group_images[1])

                for feature_group in (0, 1):
                    for source_path in group_images[feature_group]:
                        suffix = source_path.suffix.lower()
                        dst_name = f"{image_id:06d}{suffix}"
                        dst_path = output_root / split / str(class_id) / dst_name

                        create_link(
                            source=source_path,
                            destination=dst_path,
                            mode=args.link_mode,
                        )

                        metadata_rows.append(
                            {
                                "image_id": image_id,
                                "split": split,
                                "synthetic_class": class_id,
                                "coarse_class_name": coarse_name,
                                "feature_group": feature_group,
                                "fine_species": species_name,
                                "group0_share": group0_share,
                                "source_path": str(source_path),
                                "rel_source_path": str(
                                    source_path.relative_to(source_root)
                                ),
                                "dst_path": str(dst_path),
                                "rel_output_path": str(
                                    dst_path.relative_to(output_root)
                                ),
                            }
                        )

                        summary[split][feature_group][class_id] += 1
                        image_id += 1

            species_summary.append(species_counts)

    metadata_path = output_root / "image_metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(metadata_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(metadata_rows)

    species_summary_path = output_root / "species_split_summary.csv"
    with species_summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(species_summary[0].keys()),
        )
        writer.writeheader()
        writer.writerows(species_summary)

    config = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "seed": args.seed,
        "train_fraction": args.train_fraction,
        "val_fraction": args.val_fraction,
        "test_fraction": args.test_fraction,
        "link_mode": args.link_mode,
        "group0_shares": GROUP0_SHARES,
        "feature_groups": {
            "0": "later assigned to clients 0 and 1",
            "1": "later assigned to clients 2 and 3",
        },
        "coarse_classes": {
            str(class_id): {
                "name": class_info["name"],
                "species": [
                    {
                        "folder": species_name,
                        "group0_share": share,
                        "group1_share": 1.0 - share,
                    }
                    for species_name, share in zip(
                        class_info["species"],
                        GROUP0_SHARES,
                    )
                ],
            }
            for class_id, class_info in COARSE_CLASSES.items()
        },
    }

    config_path = output_root / "build_config.json"
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    print("\nDataset created in:", output_root)
    print("Total images:", len(metadata_rows))
    print("\nCounts by split / feature group / coarse class:")

    for split in SPLITS:
        print(f"\n{split.upper()}")
        for feature_group in (0, 1):
            counts = {
                class_id: summary[split][feature_group][class_id]
                for class_id in COARSE_CLASSES
            }
            print(f"  group {feature_group}: {counts}")

    print("\nMetadata:", metadata_path)
    print("Species summary:", species_summary_path)
    print("Build config:", config_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 3-class CUB feature-skew train/val/test dataset."
    )

    parser.add_argument(
        "--source-root",
        type=str,
        default="data/cub200224/CUB_200_2011/images",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Output root (default: derived from split fractions).",
    )
    parser.add_argument("--train-fraction", type=float, default=0.50)
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument(
        "--seed",
        type=int,
        default=23,
    )
    parser.add_argument(
        "--link-mode",
        choices=["hardlink", "symlink", "copy"],
        default="hardlink",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    fractions = (args.train_fraction, args.val_fraction, args.test_fraction)
    if not all(0.0 < fraction < 1.0 for fraction in fractions) or not math.isclose(sum(fractions), 1.0):
        parser.error("Train, val and test fractions must be positive and sum to 1.")

    if args.output_root is None:
        suffix = "_".join(f"{100 * fraction:.10g}" for fraction in fractions)
        args.output_root = f"data/cub3_featureskew_{suffix}"

    return args


if __name__ == "__main__":
    build_dataset(parse_args())
