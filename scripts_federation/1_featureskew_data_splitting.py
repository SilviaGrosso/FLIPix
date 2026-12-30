#!/usr/bin/env python3

# python scripts_federation/1_featureskew_data_splitting.py --data-dir data/cub3_featureskew_50_25_25 --stratify-by-species

"""
Create federated assignments for a feature-skew dataset.

The feature constraint is applied first:
    feature_group 0 -> clients 0 and 1
    feature_group 1 -> clients 2 and 3

Train, validation and test images are distributed independently and without
replacement, with balanced class counts within each feature group.
Use --stratify-by-species for CUB3, but not for Emoji.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import typer


SPLITS = ("train", "val", "test")


def load_feature_pools(metadata_csv: Path, stratify_by_species: bool = False):
    """
    Return:
        pools[split][feature_group][class_id] -> list of image_ids
        species_by_key[(split, feature_group, class_id, image_id)] -> fine_species
    """
    if not metadata_csv.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    pools = {split: defaultdict(lambda: defaultdict(list)) for split in SPLITS}
    seen = set()
    species_by_key = {}

    with metadata_csv.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"image_id", "split", "synthetic_class", "feature_group"}
        if stratify_by_species:
            required_columns.add("fine_species")
        missing = required_columns.difference(reader.fieldnames or [])

        if missing:
            raise ValueError(f"image_metadata.csv is missing columns: {sorted(missing)}")

        for row in reader:
            split = row["split"]
            if split not in pools:
                raise ValueError(f"Unsupported metadata split: {split}")

            image_id = int(row["image_id"])
            class_id = int(row["synthetic_class"])
            feature_group = int(row["feature_group"])
            key = (split, image_id, class_id)

            if image_id in seen:
                raise ValueError(f"Duplicate image ID in metadata: {image_id}")

            seen.add(image_id)
            pools[split][feature_group][class_id].append(image_id)

            if stratify_by_species:
                species = row["fine_species"].strip()
                if not species:
                    raise ValueError(f"Missing fine_species for image: {key}")
                species_by_key[(split, feature_group, class_id, image_id)] = species

    for split in SPLITS:
        if not pools[split]:
            raise ValueError(f"Metadata must contain a non-empty {split} split.")

    pools = {
        split: {
            int(feature_group): {
                int(class_id): list(image_ids)
                for class_id, image_ids in class_map.items()
            }
            for feature_group, class_map in group_map.items()
        }
        for split, group_map in pools.items()
    }

    return pools, species_by_key


def split_ids_by_counts(
    image_ids: list[int],
    counts: list[int],
    rng: random.Random,
) -> list[list[int]]:
    if sum(counts) != len(image_ids):
        raise ValueError("Requested counts do not sum to the available images.")

    image_ids = list(image_ids)
    rng.shuffle(image_ids)

    shards = []
    start = 0
    for count in counts:
        end = start + count
        shards.append(image_ids[start:end])
        start = end

    return shards


def iid_counts(total: int, n_clients: int) -> list[int]:
    base = total // n_clients
    remainder = total % n_clients
    return [base + (1 if index < remainder else 0) for index in range(n_clients)]


def split_ids_by_species(image_ids, species_by_id, n_clients, rng):
    """Balance fine species within a coarse class, including integer remainders."""
    species_pools = defaultdict(list)
    for image_id in image_ids:
        species_pools[species_by_id[image_id]].append(image_id)

    shards = [[] for _ in range(n_clients)]
    for species in sorted(species_pools):
        ids = species_pools[species]
        base, remainder = divmod(len(ids), n_clients)
        counts = [base] * n_clients
        # Give extra images to clients with the fewest samples of this coarse class.
        order = sorted(range(n_clients), key=lambda index: (len(shards[index]), index))
        for index in order[:remainder]:
            counts[index] += 1

        for shard, species_shard in zip(shards, split_ids_by_counts(ids, counts, rng)):
            shard.extend(species_shard)

    return shards


def make_label_iid_assignments(
    pools,
    client_feature_groups: list[int],
    seed: int,
    species_by_key=None,
):
    """Balance classes and, optionally, fine species within each feature group."""
    num_clients = len(client_feature_groups)
    assignments = {split: [[] for _ in range(num_clients)] for split in pools}
    rng = random.Random(seed)

    for split in pools:
        for feature_group in sorted(pools[split]):
            group_clients = [
                client_id
                for client_id, group in enumerate(client_feature_groups)
                if group == feature_group
            ]

            if not group_clients:
                raise ValueError(f"No clients assigned to feature_group={feature_group}")

            for class_id in sorted(pools[split][feature_group]):
                image_ids = pools[split][feature_group][class_id]

                if species_by_key is not None:
                    species_by_id = {
                        image_id: species_by_key[(split, feature_group, class_id, image_id)]
                        for image_id in image_ids
                    }
                    shards = split_ids_by_species(image_ids, species_by_id, len(group_clients), rng)
                else:
                    counts = iid_counts(total=len(image_ids), n_clients=len(group_clients))
                    shards = split_ids_by_counts(image_ids=image_ids, counts=counts, rng=rng)

                for client_id, shard in zip(group_clients, shards):
                    assignments[split][client_id].extend(
                        [[image_id, class_id] for image_id in shard]
                    )

    for split in assignments:
        for client_records in assignments[split]:
            rng.shuffle(client_records)

    return assignments


def get_source_counts(pools):
    return {
        split: {
            str(feature_group): {
                str(class_id): len(image_ids)
                for class_id, image_ids in sorted(class_map.items())
            }
            for feature_group, class_map in sorted(group_map.items())
        }
        for split, group_map in pools.items()
    }


app = typer.Typer(help="Create disjoint federated assignments with controlled feature skew and balanced labels.")


@app.command()
def main(
    data_dir: Path = typer.Option(
        Path("data/emoji_featureskew"),
        help=(
            "Path to the feature-skew dataset directory. Expected to contain "
            "train/, val/, test/ and image_metadata.csv."
        ),
    ),
    metadata_csv: Path | None = typer.Option(
        None,
        help="Path to image_metadata.csv. Defaults to <data-dir>/image_metadata.csv.",
    ),
    num_clients: int = typer.Option(4, min=1, help="Number of federated clients."),
    client_feature_groups: list[int] = typer.Option(
        [0, 0, 1, 1],
        help=(
            "Feature group for each client. Default: clients 0/1 -> group 0, "
            "clients 2/3 -> group 1. Repeat the option for each client."
        ),
    ),
    seed: int = typer.Option(23, help="Random seed."),
    stratify_by_species: bool = typer.Option(
        False,
        "--stratify-by-species",
        help="Balance fine_species within each feature group and class (CUB3).",
    ),
    output: Path | None = typer.Option(
        None,
        help="Output JSON. If omitted, an informative filename is created in --data-dir.",
    ),
):
    """Create and save federated client assignments for the feature-skew dataset."""

    if len(client_feature_groups) != num_clients:
        raise typer.BadParameter(
            "--client-feature-groups must contain exactly one value per client: "
            f"received {len(client_feature_groups)} values for {num_clients} clients.",
            param_hint="--client-feature-groups",
        )

    data_dir = data_dir.resolve()
    metadata_csv = (
        data_dir / "image_metadata.csv" if metadata_csv is None else metadata_csv.resolve()
    )

    pools, species_by_key = load_feature_pools(metadata_csv, stratify_by_species=stratify_by_species)
    for split in SPLITS:
        if not (data_dir / split).is_dir():
            raise FileNotFoundError(f"Missing dataset split directory: {data_dir / split}")

    requested_feature_groups = sorted(set(client_feature_groups))
    for split, group_map in pools.items():
        source_feature_groups = sorted(group_map)
        if source_feature_groups != requested_feature_groups:
            raise ValueError(
                "Feature groups present in the dataset do not match --client-feature-groups: "
                f"split={split}, source={source_feature_groups}, requested={requested_feature_groups}"
            )

    assignments = make_label_iid_assignments(
        pools=pools,
        client_feature_groups=client_feature_groups,
        seed=seed,
        species_by_key=species_by_key if stratify_by_species else None,
    )

    expected_classes = {
        class_id for group_map in pools.values() for class_map in group_map.values() for class_id in class_map
    }
    for split, clients in assignments.items():
        for client_id, records in enumerate(clients):
            if {class_id for _, class_id in records} != expected_classes:
                raise ValueError(f"Missing classes in {split}, client {client_id}; check split sizes.")

    metadata = {
        "schema_version": 1,
        "partition_type": "feature_skew",
        "label_distribution": "iid",
        "num_clients": num_clients,
        "client_feature_groups": {
            str(client_id): int(feature_group)
            for client_id, feature_group in enumerate(client_feature_groups)
        },
        "seed": seed,
        "stratify_by_species": stratify_by_species,
        "source_dataset": str(data_dir),
        "image_metadata_csv": str(metadata_csv),
        "source_counts": get_source_counts(pools),
    }

    payload = {"metadata": metadata, **assignments}

    output_path = output.resolve() if output is not None else data_dir / f"assignments_featureskew_labeliid_n{num_clients}.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    typer.echo("\nSaved assignments:")
    typer.echo(output_path)
    typer.echo("\nPartition metadata:")
    typer.echo(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    app()
