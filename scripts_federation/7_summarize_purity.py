#!/usr/bin/env python3
# RUN:
# python scripts_federation/7_summarize_purity.py -e logs/federated/NAME_EXPERIMENT_FOLDER --split val/test (val is default)

import argparse, re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

HEADER = re.compile(r"^(LOCAL|GLOBAL|PREAGG|PERSONALIZED) CLIENT (\d+)$")
PURITY = re.compile(r"purity=([\d.]+)%")


def args():
    p = argparse.ArgumentParser()
    p.add_argument("-e", "--experiment-dir", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val", help="Evaluation split.")
    return p.parse_args()


def read_purity(path):
    out, key = {}, None
    for line in path.read_text().splitlines():
        line = line.strip()
        m = HEADER.match(line)
        if m:
            key = (m.group(1).lower(), int(m.group(2)))
            out[key] = []
        elif key and (m := PURITY.search(line)):
            out[key].append(float(m.group(1)))
    return {k: np.asarray(v) for k, v in out.items() if v}


def collect(root, split):
    rows, sources = {}, []
    for d in sorted(root.glob("round_*")):
        p = d / "explainability" / f"purity_{split}.txt"
        if not p.is_file():
            continue
        try:
            r = int(d.name.split("_")[1])
        except ValueError:
            continue
        sources.append(p)
        for (model, client), values in read_purity(p).items():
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
        return ("preagg", "personalized")
    raise ValueError(f"Unknown federation mode in {root / 'fed_config.yaml'}: {mode}")


def save_summary(rows, path, split):
    lines = [
        "PURITY SUMMARY",
        f"Evaluation split: {split}",
        "Per client: mean ± std across prototypes.",
        "Per round: mean ± std across client means.",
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
                    text.append(f"{model.capitalize()}: {v.mean():.1f}% ± {v.std():.1f}%")
            lines.append(f"Client {c}: " + " | ".join(text))

        for model in models:
            v = np.asarray(means[model])
            if len(v):
                lines.append(
                    f"Across clients {model.capitalize()}: "
                    f"{v.mean():.1f}% ± {v.std():.1f}%"
                )
        lines.append("")

    path.write_text("\n".join(lines))


def save_plot(rows, path, split):
    rounds = sorted({r for r, _, _ in rows})
    fig, ax = plt.subplots(figsize=(8, 5))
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

    ax.set(xlabel="Federated round", ylabel="Prototype purity (%)",
           title=f"Prototype purity across federated rounds ({split})", ylim=(0, 100))
    ax.set_xticks(rounds)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    config = args()
    root = config.experiment_dir
    split = config.split

    if not root.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {root}")

    rows, sources = collect(root, split)
    if not rows:
        raise FileNotFoundError(f"No purity_{split}.txt found under {root}")
    sources.extend([root / "fed_config.yaml", Path(__file__)])

    outputs = [
        (root / f"purity_summary_{split}.txt", save_summary),
        (root / f"purity_trend_{split}.png", save_plot),
    ]

    for path, writer in outputs:
        if stale(path, sources):
            writer(rows, path, split)
            print(f"[SAVE] {path}")
        else:
            print(f"[SKIP] {path} (already up to date)")


if __name__ == "__main__":
    main()
