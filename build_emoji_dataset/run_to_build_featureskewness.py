#!/usr/bin/env python3

"""
Generate one synthetic emoji dataset with two controlled feature subgroups,
optionally adding a cluttered grayscale background made of random emojis.

Feature group 0:
    class 0: peacock   + dodo/ladybug
    class 1: trex      + crab/ladybug
    class 2: orangu    + crab/dodo

Feature group 1:
    class 0: turtle    + dodo/ladybug
    class 1: monkey    + crab/ladybug
    class 2: phoenix   + crab/dodo

Example:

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
    --overwrite \
    --fail_fast
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter


LETTER_TO_EMOJI = {
    "A": "crab",
    "B": "dodo",
    "C": "ladybug",
    "D": "orangu",
    "E": "peacock",
    "F": "trex",
    "G": "turtle",
    "H": "monkey",
    "I": "phoenix",
}

FEATURE_GROUP_CLASS_COMBINATIONS = {
    0: {
        "0": [
            ("EB", ["E", "B"]),
            ("EC", ["E", "C"]),
            ("EBC", ["E", "B", "C"]),
            ("BC", ["B", "C"]),
        ],
        "1": [
            ("FA", ["F", "A"]),
            ("FC", ["F", "C"]),
            ("FAC", ["F", "A", "C"]),
            ("AC", ["A", "C"]),
        ],
        "2": [
            ("DA", ["D", "A"]),
            ("DB", ["D", "B"]),
            ("DAB", ["D", "A", "B"]),
            ("AB", ["A", "B"]),
        ],
    },
    1: {
        "0": [
            ("GB", ["G", "B"]),
            ("GC", ["G", "C"]),
            ("GBC", ["G", "B", "C"]),
            ("BC", ["B", "C"]),
        ],
        "1": [
            ("HA", ["H", "A"]),
            ("HC", ["H", "C"]),
            ("HAC", ["H", "A", "C"]),
            ("AC", ["A", "C"]),
        ],
        "2": [
            ("IA", ["I", "A"]),
            ("IB", ["I", "B"]),
            ("IAB", ["I", "A", "B"]),
            ("AB", ["A", "B"]),
        ],
    },
}


def pil_resampling_lanczos():
    try:
        return Image.Resampling.LANCZOS
    except AttributeError:
        return Image.LANCZOS


def pil_resampling_bicubic():
    try:
        return Image.Resampling.BICUBIC
    except AttributeError:
        return Image.BICUBIC


def convert_to_grayscale_rgba(image: Image.Image) -> Image.Image:
    image = image.convert("RGBA")
    r, g, b, a = image.split()
    rgb = Image.merge("RGB", (r, g, b))
    gray = rgb.convert("L")
    return Image.merge("RGBA", (gray, gray, gray, a))


def load_marker_png_as_grayscale_rgba(
    path: Path,
    size: Optional[Tuple[int, int]] = None,
) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"PNG not found: {path}")

    marker = Image.open(path)
    marker = convert_to_grayscale_rgba(marker)

    if size is not None:
        marker = marker.resize(size, pil_resampling_lanczos())

    return marker


def make_smooth_random_grayscale_background(
    image_size: Tuple[int, int],
    np_rng: np.random.Generator,
    low_res_size: int = 16,
    smooth_low: int = 100,
    smooth_high: int = 156,
    blur_radius: float = 0.0,
) -> Image.Image:
    width, height = image_size

    small_noise = np_rng.integers(
        low=smooth_low,
        high=smooth_high + 1,
        size=(low_res_size, low_res_size),
        dtype=np.uint8,
    )

    small_img = Image.fromarray(small_noise, mode="L")
    smooth_gray = small_img.resize(
        (width, height),
        resample=pil_resampling_bicubic(),
    )

    if blur_radius > 0:
        smooth_gray = smooth_gray.filter(
            ImageFilter.GaussianBlur(radius=blur_radius)
        )

    smooth_arr = np.asarray(smooth_gray, dtype=np.uint8)
    smooth_bg = np.stack([smooth_arr] * 3, axis=-1)
    return Image.fromarray(smooth_bg, mode="RGB")


def sample_bounded_size_value(
    np_rng: np.random.Generator,
    min_value: int,
    max_value: int,
    mean_value: float,
    concentration: float,
) -> int:
    if min_value > max_value:
        raise ValueError("min_value cannot exceed max_value")
    if not min_value <= mean_value <= max_value:
        raise ValueError("mean_value must lie inside [min_value, max_value]")
    if concentration <= 0:
        raise ValueError("concentration must be > 0")

    if min_value == max_value:
        return min_value
    if mean_value == min_value:
        return min_value
    if mean_value == max_value:
        return max_value

    mean01 = (mean_value - min_value) / (max_value - min_value)
    alpha = mean01 * concentration
    beta = (1.0 - mean01) * concentration
    value01 = np_rng.beta(alpha, beta)
    value = min_value + value01 * (max_value - min_value)

    return int(np.clip(round(value), min_value, max_value))


def sample_image_size(
    np_rng: np.random.Generator,
    args: argparse.Namespace,
) -> Tuple[int, int]:
    width = sample_bounded_size_value(
        np_rng=np_rng,
        min_value=args.x_min,
        max_value=args.x_max,
        mean_value=args.x_mean,
        concentration=args.size_concentration,
    )
    height = sample_bounded_size_value(
        np_rng=np_rng,
        min_value=args.y_min,
        max_value=args.y_max,
        mean_value=args.y_mean,
        concentration=args.size_concentration,
    )
    return width, height


def boxes_overlap(
    box1: Tuple[int, int, int, int],
    box2: Tuple[int, int, int, int],
    padding: int = 0,
) -> bool:
    x1a, y1a, x2a, y2a = box1
    x1b, y1b, x2b, y2b = box2

    return not (
        x2a + padding <= x1b
        or x2b + padding <= x1a
        or y2a + padding <= y1b
        or y2b + padding <= y1a
    )


def random_non_overlapping_positions(
    image_size: Tuple[int, int],
    marker_sizes: List[Tuple[int, int]],
    border_margin_ratio: float,
    inter_marker_padding: int,
    rng: random.Random,
    max_tries: int = 2000,
) -> List[Tuple[int, int]]:
    width, height = image_size
    side = min(width, height)
    border_margin = max(0, int(border_margin_ratio * side))

    placed_boxes = []
    positions = []

    for marker_w, marker_h in marker_sizes:
        if (
            width < marker_w + 2 * border_margin
            or height < marker_h + 2 * border_margin
        ):
            raise ValueError(
                "Marker too large for image: "
                f"image={width}x{height}, marker={marker_w}x{marker_h}"
            )

        found = False
        for _ in range(max_tries):
            x = rng.randint(border_margin, width - border_margin - marker_w)
            y = rng.randint(border_margin, height - border_margin - marker_h)
            candidate = (x, y, x + marker_w, y + marker_h)

            if all(
                not boxes_overlap(candidate, previous, padding=inter_marker_padding)
                for previous in placed_boxes
            ):
                placed_boxes.append(candidate)
                positions.append((x, y))
                found = True
                break

        if not found:
            raise ValueError("Unable to place all foreground emojis without overlap.")

    return positions


def parse_prob_vector(values: Sequence[float]) -> List[float]:
    probs = [float(value) for value in values]

    if len(probs) != 4:
        raise ValueError("--combination_probs must contain exactly 4 values.")
    if any(value < 0 for value in probs):
        raise ValueError("Combination probabilities cannot be negative.")

    total = sum(probs)
    if total <= 0:
        raise ValueError("Combination probabilities must sum to > 0.")

    return [value / total for value in probs]


def exact_integer_counts(
    total: int,
    probabilities: Sequence[float],
) -> List[int]:
    raw = np.asarray(probabilities, dtype=float) * total
    counts = np.floor(raw).astype(int)
    remainder = total - int(counts.sum())

    if remainder > 0:
        fractional = raw - counts
        order = np.argsort(-fractional)
        for index in order[:remainder]:
            counts[index] += 1

    return counts.tolist()


def make_combo_schedule(
    feature_group: int,
    synthetic_class: str,
    total: int,
    probabilities: Sequence[float],
    rng: random.Random,
):
    combinations = FEATURE_GROUP_CLASS_COMBINATIONS[feature_group][synthetic_class]
    counts = exact_integer_counts(total=total, probabilities=probabilities)

    schedule = []
    for combination_index, count in enumerate(counts):
        schedule.extend([combination_index] * count)

    rng.shuffle(schedule)
    return [combinations[index] for index in schedule]


def make_unique_dst_path(
    output_root: Path,
    split: str,
    synthetic_class: str,
    image_id: int,
) -> Path:
    filename = f"{image_id:05d}.jpg"
    return output_root / split / synthetic_class / filename


def sample_background_marker_count(
    rng: random.Random,
    args: argparse.Namespace,
) -> int:
    return rng.randint(args.background_count_min, args.background_count_max)


def sample_background_marker_size(
    rng: random.Random,
    args: argparse.Namespace,
) -> Tuple[int, int]:
    side = rng.randint(
        args.background_marker_size_min,
        args.background_marker_size_max,
    )
    return side, side


def sample_background_bases(
    background_marker_pool: List[Tuple[str, Image.Image]],
    count: int,
    rng: random.Random,
) -> List[Tuple[str, Image.Image]]:
    if count <= 0 or not background_marker_pool:
        return []

    if count <= len(background_marker_pool):
        return rng.sample(background_marker_pool, count)

    sampled = list(background_marker_pool)
    extra = count - len(background_marker_pool)
    sampled.extend(rng.choices(background_marker_pool, k=extra))
    rng.shuffle(sampled)
    return sampled


def sample_scattered_background_positions(
    image_size: Tuple[int, int],
    marker_sizes: List[Tuple[int, int]],
    border_margin_ratio: float,
    rng: random.Random,
    candidate_trials: int = 15,  #change to make it faster
) -> List[Tuple[int, int]]:
    """
    Place background emojis so they are spread across the image, not stacked
    in visible columns. Overlap is allowed, but the sampler favors coverage
    of the whole canvas.

    Strategy:
      - sample many random candidate positions
      - pick the one farthest from already chosen centers
      - this keeps the layout scattered and visually fuller
    """
    if not marker_sizes:
        return []

    width, height = image_size
    side = min(width, height)
    border_margin = max(0, int(border_margin_ratio * side))

    positions: List[Tuple[int, int]] = []
    centers: List[Tuple[float, float]] = []

    for marker_w, marker_h in marker_sizes:
        if (
            width < marker_w + 2 * border_margin
            or height < marker_h + 2 * border_margin
        ):
            raise ValueError(
                "Background marker too large for image: "
                f"image={width}x{height}, marker={marker_w}x{marker_h}"
            )

        best_xy = None
        best_score = -1.0

        for _ in range(candidate_trials):
            x = rng.randint(border_margin, width - border_margin - marker_w)
            y = rng.randint(border_margin, height - border_margin - marker_h)

            cx = x + marker_w / 2.0
            cy = y + marker_h / 2.0

            if not centers:
                # first point: mildly prefer interior over extreme corners
                center_bias = -(
                    abs(cx - width / 2.0) / max(1.0, width)
                    + abs(cy - height / 2.0) / max(1.0, height)
                )
                score = rng.random() * 0.1 + center_bias
            else:
                min_dist = min(
                    math.hypot(cx - px, cy - py)
                    for px, py in centers
                )
                # small random term to avoid deterministic patterns
                score = min_dist + rng.random() * 3.0

            if score > best_score:
                best_score = score
                best_xy = (x, y)

        assert best_xy is not None
        positions.append(best_xy)
        centers.append(
            (best_xy[0] + marker_w / 2.0, best_xy[1] + marker_h / 2.0)
        )

    return positions


def make_image(
    image_size: Tuple[int, int],
    dst_path: Path,
    combo_name: str,
    combo_letters: List[str],
    markers_by_letter: Dict[str, Image.Image],
    background_marker_pool: List[Tuple[str, Image.Image]],
    rng: random.Random,
    np_rng: np.random.Generator,
    args: argparse.Namespace,
):
    bg = make_smooth_random_grayscale_background(
        image_size=image_size,
        np_rng=np_rng,
        low_res_size=args.smooth_low_res_size,
        smooth_low=args.smooth_low,
        smooth_high=args.smooth_high,
        blur_radius=args.smooth_blur_radius,
    ).convert("RGBA")

    # 1) background clutter first
    if background_marker_pool:
        n_background = sample_background_marker_count(rng=rng, args=args)

        selected_background = sample_background_bases(
            background_marker_pool=background_marker_pool,
            count=n_background,
            rng=rng,
        )

        sampled_background_markers = []
        for bg_name, bg_base_marker in selected_background:
            bg_size = sample_background_marker_size(rng=rng, args=args)
            bg_marker = bg_base_marker.resize(bg_size, pil_resampling_lanczos())
            sampled_background_markers.append((bg_name, bg_marker))

        background_sizes = [marker.size for _, marker in sampled_background_markers]

        background_positions = sample_scattered_background_positions(
            image_size=bg.size,
            marker_sizes=background_sizes,
            border_margin_ratio=args.border_margin_ratio,
            rng=rng,
            candidate_trials=60,
        )

        for (_, marker), (x, y) in zip(sampled_background_markers, background_positions):
            bg.paste(marker, (x, y), marker)

    # 2) class emojis on top, with original non-overlap logic
    foreground_markers = [markers_by_letter[letter] for letter in combo_letters]
    foreground_sizes = [marker.size for marker in foreground_markers]

    foreground_positions = random_non_overlapping_positions(
        image_size=bg.size,
        marker_sizes=foreground_sizes,
        border_margin_ratio=args.border_margin_ratio,
        inter_marker_padding=args.inter_marker_padding,
        rng=rng,
    )

    object_rows = []
    for order_idx, (letter, marker, (x, y)) in enumerate(
        zip(combo_letters, foreground_markers, foreground_positions)
    ):
        bg.paste(marker, (x, y), marker)

        marker_w, marker_h = marker.size
        object_rows.append(
            {
                "combo_name": combo_name,
                "emoji_letter": letter,
                "emoji_name": LETTER_TO_EMOJI[letter],
                "order_idx": order_idx,
                "x1": x,
                "y1": y,
                "x2": x + marker_w,
                "y2": y + marker_h,
                "emoji_w": marker_w,
                "emoji_h": marker_h,
                "image_w": image_size[0],
                "image_h": image_size[1],
            }
        )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(dst_path)
    return object_rows


def transform_dataset(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root)

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_root} already exists. Use --overwrite.")
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    marker_size = tuple(args.marker_size)

    top_emoji_dir = Path(args.top_emoji_dir)

    if not top_emoji_dir.exists():
        raise FileNotFoundError(
            f"Top emoji dir not found: {top_emoji_dir}"
        )

    marker_paths = {
        letter: top_emoji_dir / f"{emoji_name}.png"
        for letter, emoji_name in LETTER_TO_EMOJI.items()
    }

    missing_top_emojis = [
        str(path)
        for path in marker_paths.values()
        if not path.exists()
    ]

    if missing_top_emojis:
        raise FileNotFoundError(
            "Missing top emojis:\n"
            + "\n".join(missing_top_emojis)
        )

    markers_by_letter = {
        letter: load_marker_png_as_grayscale_rgba(
            Path(path),
            size=marker_size,
        )
        for letter, path in marker_paths.items()
    }

    background_marker_pool = []
    if args.background_emoji_dir is not None:
        background_dir = Path(args.background_emoji_dir)
        if not background_dir.exists():
            raise FileNotFoundError(f"Background emoji dir not found: {background_dir}")

        background_paths = sorted(background_dir.glob("*.png"))
        if len(background_paths) == 0:
            raise ValueError(f"No PNG files found in background dir: {background_dir}")

        background_marker_pool = [
            (path.stem, load_marker_png_as_grayscale_rgba(path, size=None))
            for path in background_paths
        ]

        print(
            f"Loaded {len(background_marker_pool)} background emojis "
            f"from {background_dir}"
        )

    combination_probs = parse_prob_vector(args.combination_probs)

    combination_rng = random.Random(args.seed)
    placement_rng = random.Random(args.seed + 1)
    np_rng = np.random.default_rng(args.seed + 2)

    image_metadata_rows = []
    object_metadata_rows = []
    global_image_id = 0

    split_sizes = {
        "train": args.max_per_class_per_group_train,
        "val": args.max_per_class_per_group_val,
        "test": args.max_per_class_per_group_test,
    }

    for split, n_per_class_group in split_sizes.items():
        print(f"\n===== {split.upper()} =====")

        for feature_group in [0, 1]:
            for synthetic_class in ["0", "1", "2"]:
                schedule = make_combo_schedule(
                    feature_group=feature_group,
                    synthetic_class=synthetic_class,
                    total=n_per_class_group,
                    probabilities=combination_probs,
                    rng=combination_rng,
                )

                combo_counts = {}
                for combo_name, _ in schedule:
                    combo_counts[combo_name] = combo_counts.get(combo_name, 0) + 1

                print(f"group={feature_group}, class={synthetic_class}: {combo_counts}")

                for combo_name, combo_letters in schedule:
                    image_id = global_image_id

                    dst_path = make_unique_dst_path(
                        output_root=output_root,
                        split=split,
                        synthetic_class=synthetic_class,
                        image_id=image_id,
                    )

                    image_size = sample_image_size(np_rng=np_rng, args=args)

                    try:
                        obj_rows = make_image(
                            image_size=image_size,
                            dst_path=dst_path,
                            combo_name=combo_name,
                            combo_letters=combo_letters,
                            markers_by_letter=markers_by_letter,
                            background_marker_pool=background_marker_pool,
                            rng=placement_rng,
                            np_rng=np_rng,
                            args=args,
                        )
                    except Exception as exc:
                        if args.fail_fast:
                            raise

                        print(
                            "[WARN] skipped "
                            f"split={split}, group={feature_group}, "
                            f"class={synthetic_class}, id={image_id}: {exc}"
                        )
                        continue

                    image_metadata_rows.append(
                        {
                            "image_id": image_id,
                            "split": split,
                            "synthetic_class": synthetic_class,
                            "feature_group": feature_group,
                            "dst_path": str(dst_path),
                            "rel_output_path": str(dst_path.relative_to(output_root)),
                            "combo_name": combo_name,
                            "combo_letters": "-".join(combo_letters),
                            "combo_emoji_names": "-".join(
                                LETTER_TO_EMOJI[letter] for letter in combo_letters
                            ),
                            "num_emojis": len(combo_letters),
                            "image_w": image_size[0],
                            "image_h": image_size[1],
                        }
                    )

                    for row in obj_rows:
                        object_metadata_rows.append(
                            {
                                "image_id": image_id,
                                "split": split,
                                "synthetic_class": synthetic_class,
                                "feature_group": feature_group,
                                "dst_path": str(dst_path),
                                "rel_output_path": str(dst_path.relative_to(output_root)),
                                **row,
                            }
                        )

                    global_image_id += 1

    image_metadata_path = output_root / "image_metadata.csv"
    object_metadata_path = output_root / "object_metadata.csv"

    with image_metadata_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(image_metadata_rows[0].keys()))
        writer.writeheader()
        writer.writerows(image_metadata_rows)

    with object_metadata_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(object_metadata_rows[0].keys()))
        writer.writeheader()
        writer.writerows(object_metadata_rows)

    config_path = output_root / "build_config.json"
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2)
    print("\nDataset created in:", output_root)
    print("Total images:", len(image_metadata_rows))
    for split, n_per_class_group in split_sizes.items():
        print(f"Expected {split}:", 2 * 3 * n_per_class_group)
    print("Build config:", config_path)
    print("Image metadata:", image_metadata_path)
    print("Object metadata:", object_metadata_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a synthetic 3-class emoji dataset "
            "with two controlled feature subgroups."
        )
    )

    parser.add_argument("--output_root", required=True)
    parser.add_argument("--top_emoji_dir",type=str,required=True,help="Directory containing the 9 class-defining PNG emojis.")
    parser.add_argument("--background_emoji_dir",type=str,default=None,help="Optional directory containing PNG emojis used as background clutter.")

    parser.add_argument(
        "--combination_probs",
        nargs=4,
        type=float,
        default=[0.25, 0.25, 0.25, 0.25],
        metavar=("UX", "UY", "UXY", "XY"),
        help=(
            "Combination proportions shared by train, val and test. "
            "Order: unique+shared1, unique+shared2, unique+shared1+shared2, "
            "shared1+shared2."
        ),
    )

    parser.add_argument("--max_per_class_per_group_train", type=int, default=400)
    parser.add_argument("--max_per_class_per_group_val", type=int, default=200)
    parser.add_argument("--max_per_class_per_group_test", type=int, default=200)

    # Updated image size stats
    parser.add_argument("--x_min", type=int, default=320)
    parser.add_argument("--x_max", type=int, default=400)
    parser.add_argument("--x_mean", type=float, default=377.129)

    parser.add_argument("--y_min", type=int, default=320)
    parser.add_argument("--y_max", type=int, default=390)
    parser.add_argument("--y_mean", type=float, default=320.276)

    parser.add_argument("--size_concentration", type=float, default=2.0)

    parser.add_argument("--smooth_low_res_size", type=int, default=16)
    parser.add_argument("--smooth_low", type=int, default=100)
    parser.add_argument("--smooth_high", type=int, default=156)
    parser.add_argument("--smooth_blur_radius", type=float, default=0.0)

    # Foreground class emojis: bigger
    parser.add_argument(
        "--marker_size",
        nargs=2,
        type=int,
        default=[100, 100],
        metavar=("W", "H"),
    )

    # Background clutter defaults
    parser.add_argument("--background_count_min", type=int, default=16)
    parser.add_argument("--background_count_max", type=int, default=22)
    parser.add_argument("--background_marker_size_min", type=int, default=80)
    parser.add_argument("--background_marker_size_max", type=int, default=95)

    parser.add_argument("--border_margin_ratio", type=float, default=0.01)
    parser.add_argument("--inter_marker_padding", type=int, default=4)

    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail_fast", action="store_true")

    args = parser.parse_args()

    if min(args.max_per_class_per_group_train, args.max_per_class_per_group_val, args.max_per_class_per_group_test) <= 0:
        raise ValueError("The number of images per class and feature group must be > 0 for every split.")

    if args.x_min > args.x_max:
        raise ValueError("--x_min cannot exceed --x_max")
    if args.y_min > args.y_max:
        raise ValueError("--y_min cannot exceed --y_max")

    if not (args.x_min <= args.x_mean <= args.x_max):
        raise ValueError("--x_mean must lie within x bounds")
    if not (args.y_min <= args.y_mean <= args.y_max):
        raise ValueError("--y_mean must lie within y bounds")

    if args.size_concentration <= 0:
        raise ValueError("--size_concentration must be > 0")

    if args.background_count_min < 0:
        raise ValueError("--background_count_min must be >= 0")
    if args.background_count_min > args.background_count_max:
        raise ValueError("--background_count_min cannot exceed --background_count_max")

    if args.background_marker_size_min <= 0:
        raise ValueError("--background_marker_size_min must be > 0")
    if args.background_marker_size_min > args.background_marker_size_max:
        raise ValueError(
            "--background_marker_size_min cannot exceed "
            "--background_marker_size_max"
        )

    return args


if __name__ == "__main__":
    transform_dataset(parse_args())
