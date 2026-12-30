#!/usr/bin/env python3

# python scripts_federation/3_materialize_client_datasets.py --assignments-json data/cub3_featureskew_50_25_25/assignments_featureskew_labeliid_n4.json --source-root data/cub3_featureskew_50_25_25 --output-root data/federation/cub3_featureskew_labeliid_n4_50_25_25 --dataset-dirname cub3 --link-mode hardlink

"""
Materialize client-wise train, validation and test ImageFolder datasets from an assignments JSON.
The generated client datasets contain hard links or symbolic links to the
original images, so image contents are not duplicated.

python scripts_federation/3_materialize_client_datasets.py \
    --assignments-json data/cub3_featureskew_50_25_25/assignments_featureskew_labeliid_n4.json \
    --source-root data/cub3_featureskew_50_25_25 \
    --output-root data/federation/cub3 \
    --dataset-dirname cub3 \
    --link-mode hardlink
"""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Literal

import typer


app = typer.Typer(add_completion=False)

LinkMode = Literal["hardlink", "symlink"]
SPLITS = ("train", "val", "test")


def load_assignments(path: Path) -> dict:
    """Load and validate the assignment JSON."""
    if not path.is_file():
        raise FileNotFoundError(f"Assignment file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        assignments = json.load(file)

    missing = set(SPLITS).difference(assignments)
    if missing:
        raise ValueError(f"Assignment JSON is missing splits: {sorted(missing)}")

    num_clients = {split: len(assignments[split]) for split in SPLITS}
    if len(set(num_clients.values())) != 1 or num_clients["train"] < 1:
        raise ValueError(f"Invalid number of clients across splits: {num_clients}")

    metadata = assignments.get("metadata", {})
    if "num_clients" in metadata and metadata["num_clients"] != num_clients["train"]:
        raise ValueError("Number of clients does not match assignment metadata.")

    return assignments


def discover_classes(source_root: Path) -> list[str]:
    """Return the class-directory names, which must agree across all splits."""
    classes = None
    for split in SPLITS:
        split_root = source_root / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"Source split directory not found: {split_root}")

        split_classes = {path.name for path in split_root.iterdir() if path.is_dir()}
        if not split_classes:
            raise RuntimeError(f"No class directories found below {split_root}")
        if classes is not None and split_classes != classes:
            raise ValueError(f"Class directories differ across splits: {split_root}")
        classes = split_classes

    if any(not name.isdecimal() or str(int(name)) != name for name in classes):
        raise ValueError(f"Expected numeric class directory names: {sorted(classes)}")

    return sorted(classes, key=int)


def build_source_index(source_root: Path) -> dict[str, dict[int, dict[int, Path]]]:
    """Build index[split][class_id][image_id] = source_path."""
    index = {split: {} for split in SPLITS}

    for split in SPLITS:
        split_root = source_root / split
        for class_dir in sorted(split_root.iterdir()):
            if not class_dir.is_dir():
                continue

            class_id = int(class_dir.name)
            class_index = {}

            for image_path in sorted(class_dir.iterdir()):
                if not image_path.is_file():
                    continue

                try:
                    image_id = int(image_path.stem)
                except ValueError as error:
                    raise ValueError(f"Image filenames must have numeric stems. Invalid file: {image_path}") from error

                if image_id in class_index:
                    raise ValueError(f"Duplicate numeric image ID: split={split}, class={class_id}, id={image_id}")

                # Preserve the numeric filename even when the source image is a symlink.
                class_index[image_id] = image_path

            index[split][class_id] = class_index

    return index


def validate_assignments(assignments, source_index, classes) -> None:
    """Check source coverage and disjointness before creating client directories."""
    expected_classes = {int(name) for name in classes}
    source_keys = {
        (split, class_id, image_id)
        for split, class_map in source_index.items()
        for class_id, images in class_map.items()
        for image_id in images
    }
    assigned_keys = set()
    assigned_files = set()

    for split in SPLITS:
        for client_id, records in enumerate(assignments[split]):
            class_ids = set()
            for record in records:
                if not isinstance(record, list) or len(record) != 2 or any(type(value) is not int for value in record):
                    raise ValueError(f"Invalid assignment record: {record}")

                image_id, class_id = record
                key = (split, class_id, image_id)
                if key not in source_keys:
                    raise FileNotFoundError(f"Assigned image not found: split={split}, class={class_id}, id={image_id}")
                if key in assigned_keys:
                    raise ValueError(f"Image assigned more than once: {key}")

                # Detect repeated physical files, including hardlinks and symlinks.
                stat = source_index[split][class_id][image_id].stat()
                file_id = (stat.st_dev, stat.st_ino)
                if file_id in assigned_files:
                    raise ValueError(f"Source file assigned more than once: {key}")

                assigned_keys.add(key)
                assigned_files.add(file_id)
                class_ids.add(class_id)

            if class_ids != expected_classes:
                raise ValueError(f"Missing classes or empty split: split={split}, client={client_id}")

    missing = source_keys - assigned_keys
    if missing:
        raise ValueError(f"{len(missing)} source images were never assigned. Examples: {sorted(missing)[:10]}")


def create_link(source: Path, destination: Path, mode: LinkMode) -> None:
    """Create a hard link or relative symbolic link."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists: {destination}")

    if mode == "hardlink":
        try:
            os.link(source.resolve(), destination)
        except OSError as error:
            raise OSError(
                f"Could not create hard link from {source} to {destination}. "
                "Hard links require source and destination to be on the same "
                "filesystem. Use --link-mode symlink if they are not."
            ) from error
    elif mode == "symlink":
        relative_source = os.path.relpath(source, start=destination.parent)
        destination.symlink_to(relative_source)
    else:
        raise ValueError(f"Unsupported link mode: {mode}")


def prepare_output_root(output_root: Path, overwrite: bool) -> None:
    """Create an empty output root."""
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_root}\nUse --overwrite to replace it.")
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True)


@app.command()
def main(
    assignments_json: Path = typer.Option(
        Path("data/emoji/assignments_iid_n4.json"),
        "--assignments-json",
        help="JSON containing disjoint train, val and test assignments.",
    ),
    source_root: Path = typer.Option(
        Path("data/emoji"),
        "--source-root",
        help="Original dataset root containing train/, val/ and test/.",
    ),
    output_root: Path = typer.Option(
        Path("data/federation/assignments_iid_n4"),
        "--output-root",
        help="Directory in which client folders will be created.",
    ),
    dataset_dirname: str = typer.Option(
        "emoji",
        "--dataset-dirname",
        help="Dataset directory inside each client root: 'cub3' for CUB3, 'emoji' for EMOJI.",
    ),
    link_mode: LinkMode = typer.Option(
        "hardlink",
        "--link-mode",
        help="Use 'hardlink' or 'symlink'.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Delete and recreate output_root if it already exists.",
    ),
) -> None:
    """Create client-wise ImageFolder datasets from assignment lists."""
    source_root = source_root.resolve()
    assignments_json = assignments_json.resolve()
    output_root = output_root.resolve()

    if output_root == source_root or output_root in source_root.parents or source_root in output_root.parents:
        raise ValueError("Source and output roots must not overlap.")
    if output_root in assignments_json.parents:
        raise ValueError("The assignments JSON must be outside the output root.")
    if not dataset_dirname or dataset_dirname in {".", ".."} or Path(dataset_dirname).name != dataset_dirname:
        raise ValueError("dataset-dirname must be a single directory name.")

    assignments = load_assignments(assignments_json)
    classes = discover_classes(source_root)
    source_index = build_source_index(source_root)
    validate_assignments(assignments, source_index, classes)

    num_clients = len(assignments["train"])
    prepare_output_root(output_root, overwrite=overwrite)

    # Keep ImageFolder's class_to_idx mapping identical across clients and splits.
    for client_id in range(num_clients):
        for split in SPLITS:
            for class_name in classes:
                (output_root / f"client_{client_id}" / dataset_dirname / split / class_name).mkdir(parents=True)

    counts: dict[str, dict[str, Counter[int]]] = {}

    for client_id in range(num_clients):
        client_name = f"client_{client_id}"
        counts[client_name] = {split: Counter() for split in SPLITS}

        for split in SPLITS:
            for image_id, class_id in assignments[split][client_id]:
                source_path = source_index[split][class_id][image_id]
                destination = output_root / client_name / dataset_dirname / split / str(class_id) / source_path.name
                create_link(source=source_path, destination=destination, mode=link_mode)
                counts[client_name][split][class_id] += 1

    # Save a small manifest next to the generated datasets.
    manifest = {
        "assignments_json": str(assignments_json),
        "source_root": str(source_root),
        "output_root": str(output_root),
        "dataset_dirname": dataset_dirname,
        "link_mode": link_mode,
        "num_clients": num_clients,
        "classes": classes,
        "partition_metadata": assignments.get("metadata", {}),
        "counts": {
            client: {
                split: {str(class_id): count for class_id, count in sorted(split_counts.items())}
                for split, split_counts in client_counts.items()
            }
            for client, client_counts in counts.items()
        },
    }

    manifest_path = output_root / "materialization_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    typer.echo(f"Created {num_clients} client datasets in:")
    typer.echo(f"  {output_root}")
    typer.echo("Manifest:")
    typer.echo(f"  {manifest_path}")

    for client_name, client_counts in counts.items():
        totals = ", ".join(f"{split}={sum(client_counts[split].values())}" for split in SPLITS)
        class_counts = ", ".join(f"{split}/classes={dict(sorted(client_counts[split].items()))}" for split in SPLITS)
        typer.echo(f"{client_name}: {totals}, {class_counts}")


if __name__ == "__main__":
    app()
