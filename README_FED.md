# Running FLIPix

This guide describes how to reproduce the federated experiments,
including the Local-only and MyTH baselines.

## 1. Dataset preparation

Generate and partition the datasets following the instructions in:

- [EMOJI](build_emoji_dataset/README_emoji.md)
- [CUB3](build_cub3_dataset/README_cub3.md)

Each dataset is distributed across four clients with controlled feature
distribution skew and separate training, validation and test sets.

## 2. Experiment configurations

Each experiment requires two YAML configuration files:

- `configs/protonets/paper/`: local model architecture, optimizer,
  training hyperparameters and prototype projection.
- `configs/federation/paper/`: federation protocol, communication rounds,
  local epochs, client dataset paths and output directory.

### Federation protocols

| Method | `federation.mode` | Aggregated parameters |
|---|---|---|
| full-FLIPix | `baseline_pixpnet` | Full model |
| light-FLIPix | `proto` | Prototype embeddings |
| MyTH-GM | `myth_gm` | Full model |
| MyTH-PM | `myth_pm` | Prototypes and classification head |
| Local-only | `baseline_pixpnet` | No aggregation used for evaluation |

Local-only models are independently trained for 100 epochs using
a single-round configuration. Federated experiments use 10 communication
rounds.

### Local data availability

For each dataset and local model, we provide two configurations:

- `full`: all available local training images, batch size 64.
- `few`: restricted local training data, batch size 16.

In the few configurations, modify `dataset.few-examples` to select
the desired number of training images per class per client (40, 20 or 10).

Subsampling precedes data augmentation. Validation and test sets
remain unchanged.

### Prototype projection

For FLIPix, we provide configurations for both standard and
consensus-based prototype projection.

The consensus-based projection hyperparameters are specified in
the local-model YAML and selected using the validation set.

## 3. Training

Run all commands from the repository root.

### Example: full-FLIPix on CUB3

```bash
python scripts_federation/4_run_federated.py \
    --fed-config configs/federation/paper/cub3_full_flipix.yaml
```

### Example: light-FLIPix with consensus push and restricted local data

```bash
python scripts_federation/4_run_federated.py \
    --fed-config configs/federation/paper/cub3_light_flipix.yaml \
    --config configs/protonets/paper/cub3_flipix_consensus_few.yaml \
    --experiment-name lightfed_cub3_consensus_few10_42
```

The `--config` argument overrides the default local-model configuration
specified in the federation YAML.

To run other methods or datasets, select the corresponding federation
and local-model configurations.

For each data availability setting, repeat the experiments with the
desired model seeds, keeping the data partition and subsampling seed fixed.

Use a distinct `--experiment-name` for each run.

## 4. Evaluation

The trained models and experiment configurations are saved in:

```text
logs/federated/<method>/<experiment-name>/
```

Use the validation set for hyperparameter tuning and the test set
for final evaluation.

### Federated models

```bash
EXP=logs/federated/fedpix/fedpix_cub3_full_42

bash run_fed_analysis_5-8.sh "$EXP" val
bash run_fed_analysis_5-8.sh "$EXP" test
```

This pipeline evaluates classification accuracy, prototype purity,
visual explanations and prototype projection gaps.

The default number of retrieved images for prototype purity is K=10.

### Local-only models

```bash
EXP=logs/federated/lonly/lonly_cub3_full_42

bash run_lonly_analysis.sh "$EXP" val
bash run_lonly_analysis.sh "$EXP" test
```

### Prediction explanations

To visualize individual predictions:

```bash
EXP=logs/federated/fedpix/fedpix_cub3_full_42

python scripts_federation/17_visualize_prediction_explanations.py \
    -e "$EXP" \
    --client-id 0 \
    --variant final \
    --n-images 3
```
