#!/usr/bin/env python3

# python scripts_federation/2_featureskew_check_assignments.py data/cub3_featureskew_50_25_25/assignments_featureskew_labeliid_n4.json

"""
Check disjoint train, validation and test assignments for a feature-skew dataset.

The checker verifies source coverage, image uniqueness, feature-group constraints,
class balance and, when requested in the assignments, fine-species balance.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


SPLITS = ("train", "val", "test")


def load_source_metadata(metadata_csv: Path, stratify_by_species: bool):
    """Return lookup[image_id] = (split, class_id, feature_group, fine_species)."""
    if not metadata_csv.is_file():
        raise FileNotFoundError(f"Missing metadata: {metadata_csv}")

    lookup = {}
    source_paths = set()

    with metadata_csv.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required = {"image_id", "split", "synthetic_class", "feature_group"}
        if stratify_by_species:
            required.add("fine_species")
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Metadata missing columns: {sorted(missing)}")

        for row in reader:
            split = row["split"]
            image_id = int(row["image_id"])
            class_id = int(row["synthetic_class"])
            feature_group = int(row["feature_group"])
            species = row.get("fine_species", "").strip()

            if split not in SPLITS:
                raise ValueError(f"Unsupported metadata split: {split}")
            if image_id in lookup:
                raise ValueError(f"Duplicate source image ID: {image_id}")
            if stratify_by_species and not species:
                raise ValueError(f"Missing fine_species for image: {image_id}")

            # CUB3 records the original image path, independently of its numeric ID.
            source_path = row.get("rel_source_path", "").strip()
            if source_path:
                if source_path in source_paths:
                    raise ValueError(f"Duplicate original image path: {source_path}")
                source_paths.add(source_path)

            lookup[image_id] = (split, class_id, feature_group, species)

    return lookup


def print_client_stats(client_id, expected_group, class_counts, species_counts, stratify_by_species):
    total = sum(class_counts.values())
    proportions = {class_id: round(count / total, 4) for class_id, count in sorted(class_counts.items())}

    print(f"\nClient {client_id}")
    print("  expected feature group:", expected_group)
    print("  total:", total)
    print("  class counts:", dict(sorted(class_counts.items())))
    print("  class proportions:", proportions)

    if stratify_by_species:
        for class_id in sorted(class_counts):
            counts = {species: count for (label, species), count in sorted(species_counts.items()) if label == class_id}
            print(f"  class {class_id} species counts:", counts)


def check_balance(split, client_feature_groups, class_counts, species_counts, stratify_by_species):
    """Within each feature group, each class and species differs by at most one image."""
    group_clients = defaultdict(list)
    for client_id, feature_group in client_feature_groups.items():
        group_clients[feature_group].append(client_id)

    for feature_group, clients in sorted(group_clients.items()):
        classes = set().union(*(class_counts[client_id] for client_id in clients))
        for class_id in sorted(classes):
            counts = [class_counts[client_id][class_id] for client_id in clients]
            if max(counts) - min(counts) > 1:
                raise ValueError(f"Unbalanced class: split={split}, group={feature_group}, class={class_id}, counts={counts}")

        if stratify_by_species:
            species_keys = set().union(*(species_counts[client_id] for client_id in clients))
            for key in sorted(species_keys):
                counts = [species_counts[client_id][key] for client_id in clients]
                if max(counts) - min(counts) > 1:
                    raise ValueError(f"Unbalanced species: split={split}, group={feature_group}, species={key}, counts={counts}")


def check_assignments(assignments_json: Path, metadata_csv_override: Path | None = None):
    if not assignments_json.is_file():
        raise FileNotFoundError(f"Assignments JSON not found: {assignments_json}")

    with assignments_json.open("r", encoding="utf-8") as file:
        assignments = json.load(file)

    required = {"metadata", *SPLITS}
    missing = required.difference(assignments)
    if missing:
        raise ValueError(f"Assignments JSON missing: {sorted(missing)}")

    metadata = assignments["metadata"]
    num_clients = int(metadata["num_clients"])
    stratify_by_species = metadata["stratify_by_species"]
    if num_clients < 1:
        raise ValueError("Number of clients must be positive.")
    if not isinstance(stratify_by_species, bool):
        raise ValueError("stratify_by_species must be a boolean.")

    for split in SPLITS:
        if len(assignments[split]) != num_clients:
            raise ValueError(f"Number of clients in {split} does not match metadata.")

    metadata_csv = metadata_csv_override if metadata_csv_override is not None else Path(metadata["image_metadata_csv"])
    source_lookup = load_source_metadata(metadata_csv, stratify_by_species)
    expected_classes = {class_id for _, class_id, _, _ in source_lookup.values()}
    client_feature_groups = {int(client_id): int(group) for client_id, group in metadata["client_feature_groups"].items()}

    if set(client_feature_groups) != set(range(num_clients)):
        raise ValueError("client_feature_groups does not contain exactly one entry for every client.")

    print("\n==============================")
    print("ASSIGNMENT METADATA")
    print("==============================")
    print(json.dumps(metadata, indent=2))

    assigned_ids = set()
    totals = {split: [] for split in SPLITS}
    source_counts = {split: defaultdict(Counter) for split in SPLITS}
    for split, class_id, feature_group, _ in source_lookup.values():
        source_counts[split][str(feature_group)][str(class_id)] += 1
    if source_counts != metadata["source_counts"]:
        raise ValueError("Source image counts do not match assignment metadata.")

    for split in SPLITS:
        print("\n==============================")
        print(split.upper())
        print("==============================")

        class_counts = [Counter() for _ in range(num_clients)]
        species_counts = [Counter() for _ in range(num_clients)]
        assignment_class_counts = Counter()
        assignment_feature_counts = Counter()

        for client_id, records in enumerate(assignments[split]):
            expected_group = client_feature_groups[client_id]

            for record in records:
                if not isinstance(record, list) or len(record) != 2 or any(type(value) is not int for value in record):
                    raise ValueError(f"Invalid assignment record: {record}")
                image_id, class_id = record

                if image_id not in source_lookup:
                    raise ValueError(f"Assigned image not found in source metadata: {image_id}")
                if image_id in assigned_ids:
                    raise ValueError(f"Image assigned more than once: {image_id}")

                source_split, source_class, feature_group, species = source_lookup[image_id]
                if (split, class_id) != (source_split, source_class):
                    raise ValueError(f"Incorrect split or class: image={image_id}, assigned={(split, class_id)}, "
                                     f"source={(source_split, source_class)}")
                if feature_group != expected_group:
                    raise ValueError(f"Feature-group leakage: client={client_id}, image={image_id}, "
                                     f"expected={expected_group}, found={feature_group}")

                assigned_ids.add(image_id)
                class_counts[client_id][class_id] += 1
                assignment_class_counts[class_id] += 1
                assignment_feature_counts[feature_group] += 1
                if stratify_by_species:
                    species_counts[client_id][(class_id, species)] += 1

            if not records or set(class_counts[client_id]) != expected_classes:
                raise ValueError(f"Missing classes or empty split: split={split}, client={client_id}")

            totals[split].append(len(records))
            print_client_stats(client_id, expected_group, class_counts[client_id], species_counts[client_id], stratify_by_species)

        check_balance(split, client_feature_groups, class_counts, species_counts, stratify_by_species)
        print("\nAssignment class counts:", dict(sorted(assignment_class_counts.items())))
        print("Assignment feature-group counts:", dict(sorted(assignment_feature_counts.items())))

    missing_assignments = set(source_lookup) - assigned_ids
    if missing_assignments:
        raise ValueError(f"{len(missing_assignments)} source images were never assigned. "
                         f"Examples: {sorted(missing_assignments)[:10]}")

    print("\n==============================")
    print("DATASET SUMMARY")
    print("==============================")
    print(f"{'Client':<10}{'Train':>8}{'Val':>8}{'Test':>8}{'Total':>8}")
    for client_id in range(num_clients):
        counts = [totals[split][client_id] for split in SPLITS]
        print(f"{client_id:<10}{counts[0]:>8}{counts[1]:>8}{counts[2]:>8}{sum(counts):>8}")
    counts = [sum(totals[split]) for split in SPLITS]
    print(f"{'Total':<10}{counts[0]:>8}{counts[1]:>8}{counts[2]:>8}{sum(counts):>8}")

    print("\n==============================")
    print("[OK] FEATURE-SKEW ASSIGNMENTS VALID")
    print("==============================")
    print("No duplicate assignments across splits or clients.")
    print("No missing images.")
    print("No feature-group leakage.")
    print("Class counts balanced within each feature group.")
    if stratify_by_species:
        print("Fine-species counts balanced within each feature group.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("assignments_json", type=Path)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    args = parser.parse_args()

    check_assignments(
        assignments_json=args.assignments_json.resolve(),
        metadata_csv_override=args.metadata_csv.resolve() if args.metadata_csv is not None else None,
    )


if __name__ == "__main__":
    main()
