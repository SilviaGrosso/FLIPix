# EMOJI: Synthetic Feature-Skew Dataset

EMOJI is a synthetic three-class image classification dataset
designed to investigate federated learning under controlled feature
distribution skew.

Images contain combinations of foreground emojis on cluttered
grayscale backgrounds. Two feature groups share the same classes
but differ in their group-specific visual features.

## Classes and feature groups

| Class | Group 0 | Group 1 | Shared features |
|---|---|---|---|
| 0 | Peacock | Turtle | Dodo, ladybug |
| 1 | T-Rex | Monkey | Crab, ladybug |
| 2 | Orangutan | Phoenix | Crab, dodo |

For each class and feature group, four foreground combinations
are generated:

- Group-specific emoji + first shared emoji.
- Group-specific emoji + second shared emoji.
- Group-specific emoji + both shared emojis.
- Both shared emojis.

## Dataset generation

Run from the repository root:

```bash
python build_emoji_dataset/run_to_build_featureskewness.py \
    --output_root data/emoji_featureskew_bg \
    --top_emoji_dir build_emoji_dataset/top_emojis \
    --background_emoji_dir build_emoji_dataset/background_emojis \
    --background_count_min 16 \
    --background_count_max 22 \
    --background_marker_size_min 80 \
    --background_marker_size_max 95 \
    --max_per_class_per_group_train 400 \
    --max_per_class_per_group_val 200 \
    --max_per_class_per_group_test 200 \
    --combination_probs 0.25 0.25 0.25 0.25 \
    --marker_size 100 100 \
    --seed 23 \
    --fail_fast
```

The generated dataset follows an ImageFolder-compatible structure:

```text
data/emoji_featureskew_bg/
├── train/
├── val/
├── test/
├── image_metadata.csv
├── object_metadata.csv
└── build_config.json
```

Each split contains three class directories (`0`, `1`, `2`).
The metadata files provide information about feature groups,
foreground combinations and object bounding boxes.

## Federated partitioning

We consider four clients, with two clients per feature group:

- Clients 0 and 1: feature group 0.
- Clients 2 and 3: feature group 1.

Generate the client assignments:

```bash
python scripts_federation/1_featureskew_data_splitting.py \
    --data-dir data/emoji_featureskew_bg \
    --num-clients 4 \
    --seed 23
```

Check the assignments:

```bash
python scripts_federation/2_featureskew_check_assignments.py \
    data/emoji_featureskew_bg/assignments_featureskew_labeliid_n4.json
```

Materialize the client datasets:

```bash
python scripts_federation/3_materialize_client_datasets.py \
    --source-root data/emoji_featureskew_bg \
    --assignments-json data/emoji_featureskew_bg/assignments_featureskew_labeliid_n4.json \
    --output-root data/federation/emoji \
    --dataset-dirname emoji
```

Each client holds separate training, validation and test sets.

See [README_FED.md](../README_FED.md) for federated training.


## Emoji assets

All emojis designed by [OpenMoji](https://openmoji.org/) –
the open-source emoji and icon project.
License: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The dataset generation process combines, resizes and converts
the emoji graphics to grayscale.
