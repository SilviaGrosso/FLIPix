#!/bin/bash

set -e

EXP="${1:?Usage: bash run_lonly_analysis.sh <experiment_dir> [val|test]}"
SPLIT="${2:-val}"

if [[ "$SPLIT" != "val" && "$SPLIT" != "test" ]]; then
    echo "Invalid split: $SPLIT. Choose val or test." >&2
    exit 1
fi

echo "Evaluation split: $SPLIT"

for script in scripts_federation/1[2-5]_*.py; do
    echo "[$(date)] Running $script"

    if [[ "$script" == scripts_federation/15_* ]]; then
        python "$script" -e "$EXP"
    else
        python "$script" -e "$EXP" --split "$SPLIT"
    fi

    echo "[$(date)] Completed $script"
done

echo "All local-only analyses completed successfully (split: $SPLIT)."
