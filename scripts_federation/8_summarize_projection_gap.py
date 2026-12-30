#!/usr/bin/env python3
# RUN:
# python scripts_federation/8_summarize_projection_gap.py -e logs/federated/NAME_EXPERIMENT_FOLDER

import argparse, re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

HEADER = re.compile(r"^(LOCAL|GLOBAL|PREAGG|POSTAGG_PREPUSH) CLIENT (\d+)$")
GAP = re.compile(r"projection_gap=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")


def args():
    p = argparse.ArgumentParser()
    p.add_argument("-e", "--experiment-dir", type=Path, required=True)
    return p.parse_args()


def read_projection_gap(path):
    out, key = {}, None
    for line in path.read_text().splitlines():
        line = line.strip()
        m = HEADER.match(line)
        if m:
            key = (m.group(1).lower(), int(m.group(2)))
            out[key] = []
        elif key and (m := GAP.search(line)):
            out[key].append(float(m.group(1)))
    return {k: np.asarray(v) for k, v in out.items() if v}


def collect(root):
    rows, sources = {}, []
    for d in sorted(root.glob("round_*")):
        p = d / "explainability" / "projection_gap.txt"
        if not p.is_file():
            continue
        try:
            r = int(d.name.split("_")[1])
        except ValueError:
            continue
        sources.append(p)
        for (model, client), values in read_projection_gap(p).items():
            rows[(r, client, model)] = values
    return rows, sources


def stale(target, sources):
    return (not target.is_file()
            or any(p.stat().st_mtime > target.stat().st_mtime for p in sources))


def expected_models(root):
    with (root / "fed_config.yaml").open() as file:
        mode = yaml.safe_load(file).get("federation", {}).get("mode", "baseline_pixpnet")
    if mode == "fedadapterproto":
        return ("local",)
    if mode in {"baseline_pixpnet", "myth_gm"}:
        return ("local", "global")
    if mode in {"myth_pm", "proto", "proto_readout", "addon_proto_readout"}:
        return ("preagg", "postagg_prepush")
    raise ValueError(f"Unknown federation mode in {root / 'fed_config.yaml'}: {mode}")


def save_summary(rows, path):
    lines = [
        "NORMALIZED PROJECTION GAP SUMMARY",
        "Per client: mean ± std across prototypes.",
        "Per round: mean ± std across client means.",
        "Range: [0, 1]. Lower is better.",
        "",
    ]
    rounds = sorted({r for r, _, _ in rows})
    models = expected_models(path.parent)

    for r in rounds:
        lines.append(f"ROUND {r:03d}")
        means = {model: [] for model in models}
        clients = sorted({c for rr, c, _ in rows if rr == r})

        for c in clients:
            text = []
            for model in models:
                v = rows.get((r, c, model))
                if v is None:
                    text.append(f"{model.capitalize()}: missing")
                else:
                    means[model].append(v.mean())
                    text.append(f"{model.capitalize()}: {v.mean():.6f} ± {v.std():.6f}")
            lines.append(f"Client {c}: " + " | ".join(text))

        for model in models:
            v = np.asarray(means[model])
            if len(v):
                lines.append(
                    f"Across clients {model.capitalize()}: "
                    f"{v.mean():.6f} ± {v.std():.6f}"
                )
        lines.append("")

    path.write_text("\n".join(lines))


def save_plot(rows, path):
    rounds = sorted({r for r, _, _ in rows})
    fig, ax = plt.subplots(figsize=(8, 5))
    upper = min(1.0, max(0.2, 1.05 * max(float(values.max()) for values in rows.values())))
    models = expected_models(path.parent)

    for model in models:
        xs, ys, es = [], [], []
        for r in rounds:
            v = [x.mean() for (rr, _, m), x in rows.items()
                 if rr == r and m == model]
            if v:
                xs.append(r)
                ys.append(np.mean(v))
                es.append(np.std(v))

        if xs:
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=4,
                        label=model.capitalize())

    ax.set(xlabel="Federated round", ylabel="Normalized projection gap",
           title="Normalized prototype projection gap across federated rounds",
           ylim=(0, upper))
    ax.set_xticks(rounds)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    root = args().experiment_dir

    if not root.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {root}")

    rows, sources = collect(root)
    if not rows:
        raise FileNotFoundError(f"No projection_gap.txt found under {root}")
    sources.extend([root / "fed_config.yaml", Path(__file__)])

    outputs = [
        (root / "projection_gap_summary.txt", save_summary),
        (root / "projection_gap_trend.png", save_plot),
    ]

    for path, writer in outputs:
        if stale(path, sources):
            writer(rows, path)
            print(f"[SAVE] {path}")
        else:
            print(f"[SKIP] {path} (already up to date)")


if __name__ == "__main__":
    main()
