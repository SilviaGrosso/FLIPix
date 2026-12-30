# CUB3: Feature-Skew Dataset

CUB3 is a subset of [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/)
designed to investigate federated learning under controlled feature distribution skew.

It comprises three coarse-grained classes:

- Class 0: Sparrow
- Class 1: Warbler
- Class 2: Tyrannidae

Each class contains 11 bird species. Feature skew is introduced by assigning
different proportions of each species to two feature groups while maintaining
approximately balanced class distributions.

## Dataset generation

Download and extract CUB-200-2011, then run from the repository root:

```bash
python build_cub3_dataset/run_to_build_cub3_featureskewness.py \
    --source-root data/cub200224/CUB_200_2011/images \
    --output-root data/cub3_featureskew \
    --train-fraction 0.50 \
    --val-fraction 0.25 \
    --test-fraction 0.25 \
    --seed 23 \
    --link-mode hardlink
```

The generated dataset contains separate train, validation and test splits,
together with image metadata, species distribution summaries and generation settings.

## Federated partitioning

Clients 0 and 1 belong to feature group 0, while clients 2 and 3
belong to feature group 1.

Generate the client assignments, preserving the species distributions:

```bash
python scripts_federation/1_featureskew_data_splitting.py \
    --data-dir data/cub3_featureskew \
    --num-clients 4 \
    --seed 23 \
    --stratify-by-species
```

Check the assignments:

```bash
python scripts_federation/2_featureskew_check_assignments.py \
    data/cub3_featureskew/assignments_featureskew_labeliid_n4.json
```

Materialize the client datasets:

```bash
python scripts_federation/3_materialize_client_datasets.py \
    --source-root data/cub3_featureskew \
    --assignments-json data/cub3_featureskew/assignments_featureskew_labeliid_n4.json \
    --output-root data/federation/cub3 \
    --dataset-dirname cub3
```

See [README_FED.md](../README_FED.md) for federated training.
