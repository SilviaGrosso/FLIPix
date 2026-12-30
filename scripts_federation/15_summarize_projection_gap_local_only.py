#!/usr/bin/env python3
# RUN: python scripts_federation/15_summarize_projection_gap_local_only.py -e logs/federated/NAME_EXPERIMENT_FOLDER

import sys
from importlib import import_module
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

summary_utils = import_module("scripts_federation.14_summarize_purity_local_only")


def main():
    reader = import_module("scripts_federation.8_summarize_projection_gap").read_projection_gap
    summary_utils.summarize(
        summary_utils.parse_args(include_split=False).experiment_dir, "projection_gap", reader,
        "Normalized projection gap", "Normalized projection gap", (0, 1), 6,
    )


if __name__ == "__main__":
    main()
