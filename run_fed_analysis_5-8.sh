#!/bin/bash

set -e

EXP="${1:?Usage: bash run_federated_analysis.sh <experiment_dir> [val|test]}"
SPLIT="${2:-val}"

if [[ "$SPLIT" != "val" && "$SPLIT" != "test" ]]; then
    echo "Invalid split: $SPLIT. Choose val or test."
    exit 1
fi

echo "Experiment: $EXP"
echo "Evaluation split: $SPLIT"

for script in scripts_federation/[5-8]_*.py; do
    echo "[$(date)] Running $script"

    if [[ "$script" == scripts_federation/8_* ]]; then
        python "$script" -e "$EXP"
    else
        python "$script" -e "$EXP" --split "$SPLIT"
    fi

    echo "[$(date)] Completed $script"
done

echo "All analyses completed successfully."
