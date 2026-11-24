"""Error analysis of the localization (pixel) results written by script/evaluate.py.

Reads <eval_dir>/per_image.csv (CPU only, no model needed), inpainting images only, and answers:
    1. How are the per-image pixel F1 scores distributed? The mean hides a failure tail.
    2. Which failure mode costs the most F1 points? Every image gets exactly one mode:
        whole_image : predicted (almost) the whole image as tampered, as for a text-to-image fake
        missed      : found (almost) none of the tampered region
        over_seg    : found the region but also flagged much authentic area (precision < 0.5)
        under_seg   : flagged only part of the region (recall < 0.5)
        good        : F1 >= 0.8
        partial     : everything else
    3. Does F1 depend on the tampered area, the generator or the subset?
    4. Ranking or threshold problem? High pixel AUC with low F1 means the scores rank pixels
       well but the 0.5 cut is wrong (calibration); low AUC means the features cannot tell.

Outputs (default: <eval_dir>/error_analysis/):
    error_summary.md         all tables (also printed)
    f1_hist.png              per-image F1 histogram
    area_scatter.png         predicted vs ground-truth tampered area, colored by failure mode
    f1_by_area.png           mean F1 per tampered-area bin
    cases_<mode>.png         random examples per failure mode (image | GT | prediction);
                             only if evaluate.py ran with --save_pred_masks

Usage (from the project root, after evaluate.py):
    python script/evaluate.py --checkpoint output_dir/<run>/weights/checkpoint-best.pth --save_pred_masks
    python script/analyze_errors.py --eval_dir output_dir/<run>/eval_<timestamp>
"""
import argparse
import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ================== Constants ==================
GOOD_F1 = 0.8                # F1 at or above this = "good"
WHOLE_IMAGE_PRED_AREA = 0.9  # predicted area at or above this = "whole_image"
MISSED_RECALL = 0.1          # recall below this = "missed"
LOW_PRECISION = 0.5          # precision below this = "over_seg"
LOW_RECALL = 0.5             # recall below this = "under_seg"
TAIL_F1 = 0.3                # "failure tail": F1 below this
LOW_F1 = 0.5                 # threshold diagnosis looks at images with F1 below this
HIGH_AUC = 0.95              # pixel AUC at or above this = the scores rank pixels well
AREA_BINS = [0.0, 0.05, 0.10, 0.20, 0.40, 1.0]  # tampered-area fraction bins
FAILURE_MODES = ["whole_image", "missed", "over_seg", "under_seg", "partial", "good"]
MODE_COLORS = {"whole_image": "tab:purple", "missed": "tab:red", "over_seg": "tab:orange",
               "under_seg": "tab:blue", "partial": "tab:gray", "good": "tab:green"}
FLOAT_FIELDS = ["px_f1", "px_iou", "px_precision", "px_recall", "px_auc", "tuned_px_f1",
                "mask_area", "pred_area", "prob"]
CASES_PER_MODE = 6  # rows in each cases_<mode>.png
THUMB_SIZE = 256    # pixels per panel in the case figures
RANDOM_SEED = 0


# ================== Arguments ==================
def get_args():
    """Command-line options."""
    parser = argparse.ArgumentParser("Error analysis of AniDet pixel-level results")
    parser.add_argument("--eval_dir", required=True, help="folder written by script/evaluate.py")
    parser.add_argument("--output_dir", default=None, help="default: <eval_dir>/error_analysis")
    return parser.parse_args()


# ================== Loading ==================
def load_inpainting_rows(csv_file):
    """Rows of per_image.csv for inpainting images, numeric fields as float (empty = None)."""
    with csv_file.open("r", encoding="utf-8") as opened_file:
        reader = csv.DictReader(opened_file)
        if "mask_area" not in reader.fieldnames:
            raise RuntimeError(f"{csv_file} has no mask_area column: rerun the updated script/evaluate.py")
        rows = []
        for row in reader:
            if row["category"] != "inpaint":
                continue
            for field in FLOAT_FIELDS:
                value = row.get(field, "")
                if value is None or value == "":
                    row[field] = None
                else:
                    row[field] = float(value)
            rows.append(row)
    print(f"Loaded {len(rows)} inpainting images from {csv_file}")
    return rows


# ================== Labelling ==================
def failure_mode(row):
    """One failure mode per image; checked in order, first match wins."""
    if row["pred_area"] >= WHOLE_IMAGE_PRED_AREA:
        return "whole_image"
    if row["px_recall"] < MISSED_RECALL:
        return "missed"
    if row["px_f1"] >= GOOD_F1:
        return "good"
    if row["px_precision"] < LOW_PRECISION:
        return "over_seg"
    if row["px_recall"] < LOW_RECALL:
        return "under_seg"
    return "partial"


def area_bin_name(area):
    """Name of the AREA_BINS bin an area fraction falls in, e.g. '05-10%'."""
    for index in range(len(AREA_BINS) - 1):
        low = AREA_BINS[index]
        high = AREA_BINS[index + 1]
        is_last_bin = index == len(AREA_BINS) - 2
        if low <= area < high or (is_last_bin and area <= high):
            return f"{round(low * 100):02d}-{round(high * 100):02d}%"
    raise ValueError(f"area {area} outside {AREA_BINS}")


def label_rows(rows):
    """Add 'mode' and 'area_bin' to every row."""
    for row in rows:
        row["mode"] = failure_mode(row)
        row["area_bin"] = area_bin_name(row["mask_area"])


# ================== Statistics ==================
def mean_of(rows, field):
    """Mean of a numeric field over the rows that have it; None if none has it."""
    values = []
    for row in rows:
        if row[field] is not None:
            values.append(row[field])
    if len(values) == 0:
        return None
    return float(np.mean(values))


def overall_stats(rows):
    """Distribution of the per-image F1 and the mean precision / recall / AUC."""
    f1_values = []
    for row in rows:
        f1_values.append(row["px_f1"])
    f1_values = np.array(f1_values)
    tail_count = int((f1_values < TAIL_F1).sum())
    return {
        "images": len(rows),
        "mean F1": float(f1_values.mean()),
        "median F1": float(np.median(f1_values)),
        "10th pct F1": float(np.percentile(f1_values, 10)),
        "25th pct F1": float(np.percentile(f1_values, 25)),
        f"share F1 < {TAIL_F1}": tail_count / len(rows),
        "mean precision": mean_of(rows, "px_precision"),
        "mean recall": mean_of(rows, "px_recall"),
        "mean pixel AUC": mean_of(rows, "px_auc"),
        "mean tampered area": mean_of(rows, "mask_area"),
        "mean predicted area": mean_of(rows, "pred_area"),
    }


def group_rows(rows, field):
    """{value of field: rows with that value}."""
    groups = {}
    for row in rows:
        key = row[field]
        if key not in groups:
            groups[key] = []
        groups[key].append(row)
    return groups


def group_stats(rows, field, order=None):
    """Per-group metrics, including the share of the total F1 gap (1 - F1) each group causes.

    The 'F1 pts lost' column sums to 100 * (1 - mean F1): it says how many points of mean F1
    the group costs, so the biggest number is the first thing to fix.
    """
    total = len(rows)
    groups = group_rows(rows, field)
    if order is None:
        keys = sorted(groups.keys())
    else:
        keys = []
        for key in order:
            if key in groups:
                keys.append(key)

    table = {}
    for key in keys:
        members = groups[key]
        gap = 0.0
        for row in members:
            gap = gap + (1.0 - row["px_f1"])
        table[key] = {
            "images": len(members),
            "share": len(members) / total,
            "F1": mean_of(members, "px_f1"),
            "IoU": mean_of(members, "px_iou"),
            "precision": mean_of(members, "px_precision"),
            "recall": mean_of(members, "px_recall"),
            "AUC": mean_of(members, "px_auc"),
            "GT area": mean_of(members, "mask_area"),
            "pred area": mean_of(members, "pred_area"),
            "F1 pts lost": 100.0 * gap / total,
        }
    return table


def threshold_diagnosis(rows):
    """Count low-F1 images whose pixel AUC is high (threshold problem) or low (feature problem)."""
    low_f1_rows = []
    for row in rows:
        if row["px_f1"] < LOW_F1:
            low_f1_rows.append(row)
    high_auc_count = 0
    for row in low_f1_rows:
        if row["px_auc"] is not None and row["px_auc"] >= HIGH_AUC:
            high_auc_count = high_auc_count + 1

    diagnosis = {f"images with F1 < {LOW_F1}": len(low_f1_rows),
                 f"... of which pixel AUC >= {HIGH_AUC} (threshold / calibration)": high_auc_count,
                 f"... of which pixel AUC < {HIGH_AUC} (ranking / features)": len(low_f1_rows) - high_auc_count}
    tuned_f1 = mean_of(rows, "tuned_px_f1")
    if tuned_f1 is not None:
        diagnosis["mean F1 at val-tuned threshold"] = tuned_f1
        diagnosis["mean F1 at 0.5"] = mean_of(rows, "px_f1")
    return diagnosis


# ================== Markdown ==================
def format_number(value):
    """4-decimal float, plain int, or '-' for a missing value."""
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.4f}"


def key_value_table(title, values):
    """Two-column markdown table."""
    lines = [f"### {title}", "", "| metric | value |", "|---|---|"]
    for name, value in values.items():
        lines.append(f"| {name} | {format_number(value)} |")
    lines.append("")
    return lines


def group_table(title, table):
    """Markdown table of group_stats output."""
    columns = ["images", "share", "F1", "IoU", "precision", "recall", "AUC", "GT area", "pred area", "F1 pts lost"]
    header = "| group |"
    divider = "|---|"
    for column in columns:
        header = header + f" {column} |"
        divider = divider + "---|"
    lines = [f"### {title}", "", header, divider]
    for key, stats in table.items():
        line = f"| {key} |"
        for column in columns:
            line = line + f" {format_number(stats[column])} |"
        lines.append(line)
    lines.append("")
    return lines


def mode_definitions():
    """Markdown list explaining the failure modes."""
    return [
        "### Failure modes (first match wins)", "",
        f"- **whole_image**: predicted area >= {WHOLE_IMAGE_PRED_AREA} (treated like a text-to-image fake)",
        f"- **missed**: recall < {MISSED_RECALL}",
        f"- **good**: F1 >= {GOOD_F1}",
        f"- **over_seg**: precision < {LOW_PRECISION}",
        f"- **under_seg**: recall < {LOW_RECALL}",
        "- **partial**: everything else",
        "", "`F1 pts lost` sums to 100 x (1 - mean F1): the largest value is the first thing to fix.", "",
    ]


# ================== Plots ==================
def plot_f1_histogram(rows, output_file):
    """Histogram of the per-image F1."""
    f1_values = []
    for row in rows:
        f1_values.append(row["px_f1"])
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.hist(f1_values, bins=50, range=(0, 1), color="tab:blue")
    axis.axvline(float(np.mean(f1_values)), color="black", linestyle="--", label=f"mean {np.mean(f1_values):.3f}")
    axis.set_xlabel("per-image pixel F1")
    axis.set_ylabel("images")
    axis.set_title("Pixel F1 distribution (inpainting images)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_file, dpi=120)
    plt.close(figure)


def plot_area_scatter(rows, output_file):
    """Predicted vs ground-truth tampered area; points on the diagonal have the right size."""
    figure, axis = plt.subplots(figsize=(6, 6))
    groups = group_rows(rows, "mode")
    for mode in FAILURE_MODES:
        if mode not in groups:
            continue
        gt_areas = []
        pred_areas = []
        for row in groups[mode]:
            gt_areas.append(row["mask_area"])
            pred_areas.append(row["pred_area"])
        axis.scatter(gt_areas, pred_areas, s=6, alpha=0.6, color=MODE_COLORS[mode],
                     label=f"{mode} ({len(groups[mode])})")
    axis.plot([0, 1], [0, 1], color="black", linewidth=0.8)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("ground-truth tampered area")
    axis.set_ylabel("predicted tampered area")
    axis.set_title("Predicted vs true area (inpainting images)")
    axis.legend(markerscale=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_file, dpi=120)
    plt.close(figure)


def plot_f1_by_area(area_table, output_file):
    """Bar chart: mean F1 per tampered-area bin, with the image count on each bar."""
    names = list(area_table.keys())
    f1_values = []
    counts = []
    for name in names:
        f1_values.append(area_table[name]["F1"])
        counts.append(area_table[name]["images"])
    figure, axis = plt.subplots(figsize=(6, 4))
    bars = axis.bar(names, f1_values, color="tab:blue")
    for bar, count in zip(bars, counts):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"n={count}",
                  ha="center", fontsize=8)
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("ground-truth tampered area")
    axis.set_ylabel("mean pixel F1")
    axis.set_title("Pixel F1 vs tampered area")
    figure.tight_layout()
    figure.savefig(output_file, dpi=120)
    plt.close(figure)


def load_thumbnail(path, is_mask):
    """Image or mask resized to THUMB_SIZE x THUMB_SIZE as a numpy array."""
    image = Image.open(path)
    if is_mask:
        return np.array(image.convert("L").resize((THUMB_SIZE, THUMB_SIZE), Image.NEAREST))
    return np.array(image.convert("RGB").resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR))


def plot_cases(rows, mode, output_file):
    """Random examples of one failure mode: image | ground truth | predicted probability."""
    candidates = []
    for row in rows:
        if row["mode"] == mode:
            candidates.append(row)
    if len(candidates) == 0:
        return False
    random.seed(RANDOM_SEED)
    sample_count = min(CASES_PER_MODE, len(candidates))
    samples = random.sample(candidates, sample_count)

    figure, axes = plt.subplots(sample_count, 3, figsize=(9, 3 * sample_count), squeeze=False)
    for index, row in enumerate(samples):
        panels = [load_thumbnail(row["path"], False), load_thumbnail(row["mask_path"], True),
                  load_thumbnail(row["pred_mask_file"], True)]
        titles = [f"{row['generator']} {Path(row['path']).name}"[:40],
                  f"GT area {row['mask_area']:.2f}",
                  f"F1 {row['px_f1']:.2f} P {row['px_precision']:.2f} R {row['px_recall']:.2f}"]
        for column in range(3):
            axis = axes[index][column]
            if column == 0:
                axis.imshow(panels[column])
            else:
                axis.imshow(panels[column], cmap="gray", vmin=0, vmax=255)
            axis.set_title(titles[column], fontsize=8)
            axis.axis("off")
    figure.suptitle(f"Failure mode: {mode}")
    figure.tight_layout(rect=[0, 0, 1, 0.98])  # leave room for the suptitle
    figure.savefig(output_file, dpi=100)
    plt.close(figure)
    return True


# ================== Main ==================
def main():
    """Load per_image.csv, label failure modes, write tables and plots."""
    args = get_args()
    eval_dir = Path(args.eval_dir)
    if args.output_dir is None:
        output_dir = eval_dir / "error_analysis"
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_inpainting_rows(eval_dir / "per_image.csv")
    label_rows(rows)

    area_order = []
    for index in range(len(AREA_BINS) - 1):
        area_order.append(area_bin_name((AREA_BINS[index] + AREA_BINS[index + 1]) / 2))
    mode_table = group_stats(rows, "mode", FAILURE_MODES)
    area_table = group_stats(rows, "area_bin", area_order)

    lines = ["# Pixel-level error analysis (inpainting images)", "", f"- source: `{eval_dir / 'per_image.csv'}`", ""]
    lines = lines + key_value_table("Overall", overall_stats(rows))
    lines = lines + mode_definitions()
    lines = lines + group_table("By failure mode", mode_table)
    lines = lines + group_table("By tampered area", area_table)
    lines = lines + group_table("By generator", group_stats(rows, "generator"))
    lines = lines + group_table("By subset", group_stats(rows, "subset"))
    lines = lines + key_value_table("Threshold or features?", threshold_diagnosis(rows))
    text = "\n".join(lines)
    (output_dir / "error_summary.md").write_text(text, encoding="utf-8")
    print(text)

    plot_f1_histogram(rows, output_dir / "f1_hist.png")
    plot_area_scatter(rows, output_dir / "area_scatter.png")
    plot_f1_by_area(area_table, output_dir / "f1_by_area.png")

    has_pred_masks = len(rows) > 0 and rows[0].get("pred_mask_file", "") != ""
    if has_pred_masks:
        for mode in FAILURE_MODES:
            if plot_cases(rows, mode, output_dir / f"cases_{mode}.png"):
                print(f"Saved cases_{mode}.png")
    else:
        print("No predicted masks in per_image.csv (run evaluate.py with --save_pred_masks): case figures skipped")
    print(f"Saved error analysis to {output_dir}")


if __name__ == "__main__":
    main()
