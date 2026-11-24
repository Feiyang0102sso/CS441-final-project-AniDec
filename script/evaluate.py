"""Evaluate a trained AniDet checkpoint on the test split with a clean, report-ready protocol.

Protocol (each task only on the images where it is defined):
    - Detection (real vs AI): ALL images, real ones included, so false positives are measured.
      AUC (threshold-free) + Accuracy / F1 / Precision / Recall at the image threshold.
    - Localization: INPAINTING images only, i.e. masks with both tampered and authentic pixels.
      Pixel F1 / IoU / Precision / Recall at the pixel threshold, plus pixel AUC; computed per
      image, then averaged (same as AnimeDL-2M / IMDL-BenCo).
      Real images (all-zero mask: F1 always 0) and text-to-image images (all-one mask: AUC
      undefined, "localization" trivial) are not part of it. Text-to-image pixel scores are
      reported in a separate row, for reference only.
    - Source attribution (Real / FLUX / SDXL / SD): images with a known source; Pixiv AI works
      (generator unknown, source label -100) are skipped.
    Every table is also split by subset: the generated test set and the Pixiv "wild" set.

Optional (--tune_on_val): on the validation split, pick
    - the image threshold that maximizes image F1, and
    - the pixel threshold that maximizes the mean per-image pixel F1 on inpainting images,
and report the test detection / localization metrics at those thresholds too (the test set is
never used to choose anything).

Outputs (default: <run_dir>/eval_<timestamp>/):
    summary.md       readable tables for the report
    metrics.json     every number
    per_image.csv    one row per test image (for error analysis, see script/analyze_errors.py)
    confusion_image.png, confusion_source.png
    pred_masks/      with --save_pred_masks: predicted masks of inpainting images (8-bit PNG)

Usage (from the project root):
    python script/evaluate.py --checkpoint output_dir/<run>/checkpoints/checkpoint-best.pth
    python script/evaluate.py --checkpoint ... --tune_on_val
    python script/evaluate.py --checkpoint ... --save_pred_masks   # then script/analyze_errors.py
"""
import argparse
import csv
import datetime
import json
import sys
import time
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)  # timm / torch import-time notices

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch.utils.data import ConcatDataset, DataLoader

from src.datasets import AnimeDataset
from src.models import AniDet
from src.transforms import get_albu_transforms

# ================== Constants ==================
DEFAULT_TEST_JSON = ["data512/test.json", "data512/test-pixiv.json"]
DEFAULT_VAL_JSON = ["data512/val.json", "data512/val-pixiv.json"]
SOURCE_CLASS_NAMES = ["Real", "FLUX", "SDXL", "SD"]  # source label 0..3, as in AnimeDataset
SOURCE_LABELS = [0, 1, 2, 3]
UNKNOWN_SOURCE_LABEL = -100  # Pixiv AI works (src/datasets/iml_datasets.py)
PIXIV_DIR_SUFFIX = "pixiv"
SUBSETS = ["all", "generated", "pixiv"]  # rows of every table
THRESHOLD_GRID = np.linspace(0.01, 0.99, 99)  # candidate image thresholds for --tune_on_val
PIXEL_THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)  # candidate pixel thresholds
LOG_EVERY_BATCHES = 50


# ================== Arguments ==================
def get_args():
    """Command-line options."""
    parser = argparse.ArgumentParser("Evaluate an AniDet checkpoint")
    parser.add_argument("--checkpoint", required=True, help="checkpoint-best.pth (or any checkpoint-*.pth)")
    parser.add_argument("--data_root", default="data512", help="folder the json image paths are relative to")
    parser.add_argument("--test_json", nargs="+", default=DEFAULT_TEST_JSON)
    parser.add_argument("--val_json", nargs="+", default=DEFAULT_VAL_JSON)
    parser.add_argument("--tune_on_val", action="store_true",
                        help="also report test metrics at the image / pixel thresholds that are best on val")
    parser.add_argument("--image_threshold", default=0.5, type=float)
    parser.add_argument("--pixel_threshold", default=0.5, type=float)
    parser.add_argument("--image_size", default=512, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--limit", default=0, type=int, help="evaluate only the first N images (quick check)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default=None, help="default: <run_dir>/eval_<timestamp>")
    parser.add_argument("--save_pred_masks", action="store_true",
                        help="save the predicted mask of every test inpainting image to <output_dir>/pred_masks")
    return parser.parse_args()


# ================== Data ==================
def build_dataset(json_files, args):
    """AnimeDataset over the json files, no augmentation, real images included."""
    datasets = []
    for json_file in json_files:
        dataset = AnimeDataset(json_file, is_padding=False, is_resizing=True,
                               output_size=(args.image_size, args.image_size),
                               common_transforms=get_albu_transforms("test"), edge_width=None,
                               post_funcs=None, raw_img_data_root=args.data_root,
                               edited_img_data_root=args.data_root)
        datasets.append(dataset)
    return datasets


def describe_image(image_path, gt_entry):
    """Return (category, generator, subset) of one image.

    category : "real" | "inpaint" | "t2i"   (from the dataset's gt entry)
    generator: "Real" | "FLUX" | "SDXL" | "SD" | "unknown" (Pixiv AI)
    subset   : "generated" (our generated test set) | "pixiv" (wild Pixiv works)
    """
    if gt_entry == "raw":
        category = "real"
    elif gt_entry == "text2img":
        category = "t2i"
    else:
        category = "inpaint"

    path = Path(image_path)
    is_pixiv = path.parent.parent.name.endswith(PIXIV_DIR_SUFFIX)
    if is_pixiv:
        subset = "pixiv"
    else:
        subset = "generated"

    # Same name rules as AnimeDataset's source label
    if category == "real":
        generator = "Real"
    elif is_pixiv:
        generator = "unknown"
    elif "FLUX" in path.name:
        generator = "FLUX"
    elif "SDXL" in path.name:
        generator = "SDXL"
    elif "SD" in path.name:
        generator = "SD"
    else:
        generator = "unknown"
    return category, generator, subset


def list_images(datasets):
    """(path, category, generator, subset) of every image, in DataLoader order (no shuffle)."""
    images = []
    for dataset in datasets:
        for image_path, gt_entry in zip(dataset.tp_path, dataset.gt_path):
            category, generator, subset = describe_image(image_path, gt_entry)
            # For inpainting images the gt entry is the mask file; real / t2i have no mask file
            mask_path = ""
            if category == "inpaint":
                mask_path = gt_entry
            images.append({"path": image_path, "category": category, "generator": generator, "subset": subset,
                           "mask_path": mask_path})
    return images


# ================== Model ==================
def load_model(checkpoint_path, args, device):
    """AniDet with the checkpoint's weights (no ImageNet weights needed: all are overwritten)."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    # Checkpoints trained with --mask_refiner carry its weights; build the matching model
    use_mask_refiner = False
    for key in checkpoint["model"].keys():
        if key.startswith("mask_refiner."):
            use_mask_refiner = True
            break
    model = AniDet(seg_pretrain_path=None, conv_pretrain_path=None, image_size=args.image_size,
                   use_mask_refiner=use_mask_refiner)
    model.load_state_dict(checkpoint["model"])
    print(f"Mask refiner: {use_mask_refiner}")
    model.to(device)
    model.eval()
    epoch = checkpoint.get("epoch", "unknown")
    print(f"Loaded {checkpoint_path} (epoch {epoch})")
    return model, epoch


# ================== Per-image pixel scores ==================
def pixel_scores(pred_prob, gt_mask, threshold, with_auc, prefix="px_"):
    """F1 / IoU / precision / recall (and AUC) of one predicted mask against its ground truth.

    Args:
        pred_prob (Tensor): H x W probabilities.
        gt_mask (Tensor): H x W, 1 = tampered.
        prefix (str): key prefix, e.g. "px_" (default threshold) or "tuned_px_" (val-tuned one).
    """
    pred = pred_prob > threshold
    gt = gt_mask > 0.5
    tp = torch.logical_and(pred, gt).sum().item()
    fp = torch.logical_and(pred, torch.logical_not(gt)).sum().item()
    fn = torch.logical_and(torch.logical_not(pred), gt).sum().item()

    scores = {}
    scores[prefix + "f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
    scores[prefix + "iou"] = tp / max(tp + fp + fn, 1)
    scores[prefix + "precision"] = tp / max(tp + fp, 1)
    scores[prefix + "recall"] = tp / max(tp + fn, 1)
    if with_auc:
        # Defined only when the mask has both tampered and authentic pixels (inpainting)
        scores[prefix + "auc"] = roc_auc_score(gt.flatten().cpu().numpy(), pred_prob.flatten().float().cpu().numpy())
    return scores


def pixel_f1_curve(pred_prob, gt_mask, thresholds):
    """Pixel F1 of one mask at every threshold at once.

    Args:
        thresholds (Tensor): T candidate thresholds, on the same device as pred_prob.

    Returns:
        list[float]: T F1 values.
    """
    pred = pred_prob.float().unsqueeze(0) > thresholds.view(-1, 1, 1)  # T x H x W
    gt = (gt_mask > 0.5).unsqueeze(0)
    tp = torch.logical_and(pred, gt).sum(dim=(1, 2)).float()
    fp = torch.logical_and(pred, torch.logical_not(gt)).sum(dim=(1, 2)).float()
    fn = torch.logical_and(torch.logical_not(pred), gt).sum(dim=(1, 2)).float()
    f1 = 2 * tp / torch.clamp(2 * tp + fp + fn, min=1)
    return f1.cpu().tolist()


# ================== Inference ==================
def save_pred_mask(pred_prob, mask_dir, image_index):
    """Save one predicted probability mask as an 8-bit PNG; return its file path."""
    pixels = (pred_prob.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    mask_file = mask_dir / f"{image_index:05d}.png"
    Image.fromarray(pixels).save(mask_file)
    return str(mask_file)


def run_inference(model, datasets, images, args, device, with_pixels, pixel_curve=False,
                  tuned_pixel_threshold=None, pred_mask_dir=None):
    """Run the model over every image; fill each image dict with its predictions and scores.

    Args:
        with_pixels (bool): per-image pixel scores at args.pixel_threshold (AI images), plus the
            ground-truth / predicted tampered area of inpainting images.
        pixel_curve (bool): pixel F1 at every PIXEL_THRESHOLD_GRID value (inpainting images),
            used to tune the pixel threshold on val.
        tuned_pixel_threshold (float | None): also score AI images at this threshold
            (keys "tuned_px_*").
        pred_mask_dir (Path | None): save predicted masks of inpainting images there.
    """
    loader = DataLoader(ConcatDataset(datasets), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    use_amp = device.type == "cuda"
    curve_thresholds = torch.tensor(PIXEL_THRESHOLD_GRID, dtype=torch.float32, device=device)
    image_index = 0
    start_time = time.time()

    with torch.no_grad():
        for batch_index, data_dict in enumerate(loader):
            for key in data_dict.keys():
                if isinstance(data_dict[key], torch.Tensor):
                    data_dict[key] = data_dict[key].to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                output = model(**data_dict)

            batch_size = data_dict["image"].shape[0]
            for i in range(batch_size):
                info = images[image_index]
                # The dataset only returns the file name; a mismatch would mean misaligned rows
                if Path(info["path"]).name != data_dict["name"][i]:
                    raise RuntimeError(f"Row mismatch at {image_index}: {info['path']} vs {data_dict['name'][i]}")
                info["label"] = int(data_dict["label"][i].item())
                info["prob"] = float(output["pred_label_prob"][i].item())
                info["source_label"] = int(data_dict["source_label"][i].item())
                info["source_pred"] = int(output["pred_source"][i].item())
                pred_mask = output["pred_mask"][i, 0]
                gt_mask = data_dict["mask"][i, 0]
                if with_pixels and info["category"] != "real":
                    with_auc = info["category"] == "inpaint"
                    info.update(pixel_scores(pred_mask, gt_mask, args.pixel_threshold, with_auc))
                    if tuned_pixel_threshold is not None:
                        info.update(pixel_scores(pred_mask, gt_mask, tuned_pixel_threshold, False,
                                                 prefix="tuned_px_"))
                if with_pixels and info["category"] == "inpaint":
                    # Fraction of the image that is tampered (ground truth) / predicted as tampered
                    info["mask_area"] = float((gt_mask > 0.5).float().mean().item())
                    info["pred_area"] = float((pred_mask > args.pixel_threshold).float().mean().item())
                    if pred_mask_dir is not None:
                        info["pred_mask_file"] = save_pred_mask(pred_mask, pred_mask_dir, image_index)
                if pixel_curve and info["category"] == "inpaint":
                    info["px_f1_curve"] = pixel_f1_curve(pred_mask, gt_mask, curve_thresholds)
                image_index = image_index + 1
                if args.limit > 0 and image_index >= args.limit:
                    return images[:image_index]

            if batch_index % LOG_EVERY_BATCHES == 0:
                elapsed = time.time() - start_time
                print(f"  {image_index}/{len(images)} images, {elapsed / 60:.1f} min")
    return images


# ================== Aggregation ==================
def select(images, subset, categories=None):
    """Images of a subset ("all" = every subset), optionally only some categories."""
    selected = []
    for info in images:
        if subset != "all" and info["subset"] != subset:
            continue
        if categories is not None and info["category"] not in categories:
            continue
        selected.append(info)
    return selected


def detection_metrics(images, threshold):
    """Image-level metrics; AUC only if both classes are present."""
    labels = []
    probs = []
    for info in images:
        labels.append(info["label"])
        probs.append(info["prob"])
    if len(labels) == 0:
        return {"images": 0}
    labels = np.array(labels)
    probs = np.array(probs)
    preds = (probs > threshold).astype(int)

    metrics = {"images": int(len(labels)), "real": int((labels == 0).sum()), "ai": int((labels == 1).sum())}
    if metrics["real"] > 0 and metrics["ai"] > 0:
        metrics["auc"] = float(roc_auc_score(labels, probs))
    metrics["accuracy"] = float(accuracy_score(labels, preds))
    metrics["f1"] = float(f1_score(labels, preds, zero_division=0))
    metrics["precision"] = float(precision_score(labels, preds, zero_division=0))
    metrics["recall"] = float(recall_score(labels, preds, zero_division=0))
    if metrics["real"] > 0:
        # Share of real images wrongly flagged as AI
        metrics["false_positive_rate"] = float(preds[labels == 0].mean())
    return metrics


def pixel_metrics(images, prefix="px_"):
    """Mean of the per-image pixel scores stored under prefix ("px_" or "tuned_px_")."""
    metrics = {"images": len(images)}
    for name in ["f1", "iou", "precision", "recall", "auc"]:
        values = []
        for info in images:
            if prefix + name in info:
                values.append(info[prefix + name])
        if len(values) > 0:
            metrics[name] = float(np.mean(values))
    return metrics


def best_pixel_threshold(images):
    """Pixel threshold with the highest mean per-image F1 over inpainting images (ties: closest to 0.5).

    Returns:
        tuple[float, float]: (threshold, mean F1 at that threshold), or (None, None) if no curve.
    """
    curves = []
    for info in images:
        if "px_f1_curve" in info:
            curves.append(info["px_f1_curve"])
    if len(curves) == 0:
        return None, None
    mean_curve = np.mean(np.array(curves), axis=0)
    best_index = 0
    for index in range(len(PIXEL_THRESHOLD_GRID)):
        is_better = mean_curve[index] > mean_curve[best_index] + 1e-12
        is_tie_closer = (abs(mean_curve[index] - mean_curve[best_index]) <= 1e-12
                         and abs(PIXEL_THRESHOLD_GRID[index] - 0.5) < abs(PIXEL_THRESHOLD_GRID[best_index] - 0.5))
        if is_better or is_tie_closer:
            best_index = index
    return float(PIXEL_THRESHOLD_GRID[best_index]), float(mean_curve[best_index])


def source_metrics(images):
    """Attribution metrics over images with a known source (Real / FLUX / SDXL / SD)."""
    labels = []
    preds = []
    for info in images:
        if info["source_label"] == UNKNOWN_SOURCE_LABEL:
            continue
        labels.append(info["source_label"])
        preds.append(info["source_pred"])
    metrics = {"images": len(labels)}
    if len(labels) == 0:
        return metrics
    metrics["accuracy"] = float(accuracy_score(labels, preds))
    # Macro F1 over the classes present in this subset only: e.g. the Pixiv subset has only
    # real images with a known source, and absent classes would add 0s to the average
    present_labels = sorted(set(labels))
    metrics["macro_f1"] = float(f1_score(labels, preds, labels=present_labels, average="macro", zero_division=0))
    per_class = f1_score(labels, preds, labels=SOURCE_LABELS, average=None, zero_division=0)
    for label, class_name, value in zip(SOURCE_LABELS, SOURCE_CLASS_NAMES, per_class):
        if label in present_labels:
            metrics[f"f1_{class_name}"] = float(value)
    metrics["confusion"] = confusion_matrix(labels, preds, labels=SOURCE_LABELS).tolist()
    return metrics


def detection_by_generator(images, threshold):
    """Detection rate per generator (recall on AI images) and false-positive rate per real subset."""
    rows = {}
    for generator in ["FLUX", "SDXL", "SD", "unknown"]:
        selected = []
        for info in images:
            if info["generator"] == generator:
                selected.append(info)
        if len(selected) > 0:
            hits = 0
            for info in selected:
                if info["prob"] > threshold:
                    hits = hits + 1
            name = generator
            if generator == "unknown":
                name = "Pixiv AI"
            rows[name] = {"images": len(selected), "detected": hits / len(selected)}
    return rows


def best_threshold(images):
    """Image threshold with the highest F1 (ties: the one closest to 0.5)."""
    labels = []
    probs = []
    for info in images:
        labels.append(info["label"])
        probs.append(info["prob"])
    labels = np.array(labels)
    probs = np.array(probs)
    best_value = 0.5
    best_f1 = -1.0
    for threshold in THRESHOLD_GRID:
        value_f1 = f1_score(labels, (probs > threshold).astype(int), zero_division=0)
        is_better = value_f1 > best_f1 + 1e-12
        is_tie_closer = abs(value_f1 - best_f1) <= 1e-12 and abs(threshold - 0.5) < abs(best_value - 0.5)
        if is_better or is_tie_closer:
            best_f1 = value_f1
            best_value = float(threshold)
    return best_value, float(best_f1)


def build_report(images, args, tuned, tuned_pixel):
    """All metrics, per subset.

    Args:
        tuned (tuple | None): (image threshold, val F1) from --tune_on_val.
        tuned_pixel (tuple | None): (pixel threshold, val pixel F1) from --tune_on_val.
    """
    report = {"detection": {}, "localization_inpainting": {}, "localization_t2i_reference": {},
              "localization_all_ai_as_training_log": {}, "source": {}}
    for subset in SUBSETS:
        report["detection"][subset] = detection_metrics(select(images, subset), args.image_threshold)
        report["localization_inpainting"][subset] = pixel_metrics(select(images, subset, ["inpaint"]))
        report["localization_t2i_reference"][subset] = pixel_metrics(select(images, subset, ["t2i"]))
        report["localization_all_ai_as_training_log"][subset] = pixel_metrics(select(images, subset, ["inpaint", "t2i"]))
        report["source"][subset] = source_metrics(select(images, subset))
    report["detection_by_generator"] = detection_by_generator(images, args.image_threshold)
    if tuned is not None:
        threshold, val_f1 = tuned
        report["tuned_image_threshold"] = {"threshold": threshold, "val_f1": val_f1, "test": {}}
        for subset in SUBSETS:
            report["tuned_image_threshold"]["test"][subset] = detection_metrics(select(images, subset), threshold)
    if tuned_pixel is not None:
        pixel_threshold, val_pixel_f1 = tuned_pixel
        report["tuned_pixel_threshold"] = {"threshold": pixel_threshold, "val_inpainting_f1": val_pixel_f1,
                                           "test_inpainting": {}}
        for subset in SUBSETS:
            report["tuned_pixel_threshold"]["test_inpainting"][subset] = pixel_metrics(
                select(images, subset, ["inpaint"]), prefix="tuned_px_")
    return report


# ================== Output ==================
def format_value(metrics, key):
    """4-decimal number, or '-' if the metric is not defined for this row."""
    if key in metrics:
        return f"{metrics[key]:.4f}"
    return "-"


def markdown_table(title, rows, columns):
    """A markdown table: rows = {row name: metrics dict}, columns = [(header, key)]."""
    lines = [f"### {title}", ""]
    header = "| subset | images |"
    divider = "|---|---|"
    for column_header, key in columns:
        header = header + f" {column_header} |"
        divider = divider + "---|"
    lines.append(header)
    lines.append(divider)
    for row_name, metrics in rows.items():
        line = f"| {row_name} | {metrics.get('images', '-')} |"
        for column_header, key in columns:
            line = line + f" {format_value(metrics, key)} |"
        lines.append(line)
    lines.append("")
    return lines


def write_summary(report, args, epoch, output_dir):
    """summary.md with every table; also printed to the console."""
    detection_columns = [("AUC", "auc"), ("Acc", "accuracy"), ("F1", "f1"), ("Precision", "precision"),
                         ("Recall", "recall"), ("FPR (real)", "false_positive_rate")]
    pixel_columns = [("F1", "f1"), ("IoU", "iou"), ("Precision", "precision"), ("Recall", "recall"), ("AUC", "auc")]
    source_columns = [("Acc", "accuracy"), ("Macro F1", "macro_f1")]
    for class_name in SOURCE_CLASS_NAMES:
        source_columns.append((f"F1 {class_name}", f"f1_{class_name}"))

    lines = [f"# AniDet test evaluation", "",
             f"- checkpoint: `{args.checkpoint}` (epoch {epoch})",
             f"- test json: {args.test_json}",
             f"- image threshold {args.image_threshold}, pixel threshold {args.pixel_threshold}",
             f"- generated = our SD / SDXL / FLUX test set; pixiv = wild Pixiv works", ""]
    lines = lines + markdown_table(f"Detection (all images, threshold {args.image_threshold})",
                                   report["detection"], detection_columns)
    lines = lines + markdown_table("Localization (inpainting images only) - main result",
                                   report["localization_inpainting"], pixel_columns)
    lines = lines + markdown_table("Localization on text-to-image images (all-one masks, reference only)",
                                   report["localization_t2i_reference"], pixel_columns[:4])
    lines = lines + markdown_table("Localization on all AI images (same rule as the training log, for comparison)",
                                   report["localization_all_ai_as_training_log"], pixel_columns[:4])
    lines = lines + markdown_table("Source attribution (images with a known source)",
                                   report["source"], source_columns)

    lines.append("### Detection rate per generator")
    lines.append("")
    lines.append("| generator | images | detected as AI |")
    lines.append("|---|---|---|")
    for generator, row in report["detection_by_generator"].items():
        lines.append(f"| {generator} | {row['images']} | {row['detected']:.4f} |")
    lines.append("")

    if "tuned_image_threshold" in report:
        tuned = report["tuned_image_threshold"]
        lines = lines + markdown_table(
            f"Detection at the val-tuned threshold {tuned['threshold']:.2f} (val F1 {tuned['val_f1']:.4f})",
            tuned["test"], detection_columns)

    if "tuned_pixel_threshold" in report:
        tuned_pixel = report["tuned_pixel_threshold"]
        lines = lines + markdown_table(
            f"Localization (inpainting only) at the val-tuned pixel threshold {tuned_pixel['threshold']:.2f} "
            f"(val inpainting F1 {tuned_pixel['val_inpainting_f1']:.4f})",
            tuned_pixel["test_inpainting"], pixel_columns[:4])

    text = "\n".join(lines)
    (output_dir / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def write_per_image(images, output_dir):
    """per_image.csv: one row per test image."""
    fieldnames = ["path", "subset", "category", "generator", "label", "prob", "source_label", "source_pred",
                  "px_f1", "px_iou", "px_precision", "px_recall", "px_auc", "tuned_px_f1", "tuned_px_iou",
                  "mask_area", "pred_area", "mask_path", "pred_mask_file"]
    with (output_dir / "per_image.csv").open("w", encoding="utf-8", newline="") as opened_file:
        writer = csv.DictWriter(opened_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for info in images:
            writer.writerow(info)


def plot_confusion(matrix, class_names, title, output_file):
    """Save one confusion matrix with counts."""
    figure, axis = plt.subplots(figsize=(1.6 * len(class_names) + 2, 1.4 * len(class_names) + 1.5))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(class_names)))
    axis.set_yticks(range(len(class_names)))
    axis.set_xticklabels(class_names)
    axis.set_yticklabels(class_names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(title)
    largest = max(1, np.max(matrix))
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            color = "black"
            if matrix[row][column] > largest / 2:
                color = "white"
            axis.text(column, row, str(matrix[row][column]), ha="center", va="center", color=color)
    figure.tight_layout()
    figure.savefig(output_file, dpi=120)
    plt.close(figure)


# ================== Main ==================
def main():
    """Load the checkpoint, (optionally tune the threshold on val), evaluate test, write the outputs."""
    args = get_args()
    device = torch.device(args.device)
    checkpoint_path = Path(args.checkpoint)

    if args.output_dir is None:
        # <run_dir>/<weights folder>/checkpoint-best.pth -> <run_dir>/eval_<timestamp>
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = checkpoint_path.resolve().parent.parent / f"eval_{timestamp}"
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, epoch = load_model(checkpoint_path, args, device)

    tuned = None
    tuned_pixel = None
    tuned_pixel_threshold = None
    if args.tune_on_val:
        print(f"Validation pass for the image and pixel thresholds: {args.val_json}")
        val_datasets = build_dataset(args.val_json, args)
        val_images = run_inference(model, val_datasets, list_images(val_datasets), args, device,
                                   with_pixels=False, pixel_curve=True)
        tuned = best_threshold(val_images)
        print(f"Best image threshold on val: {tuned[0]:.2f} (val F1 {tuned[1]:.4f})")
        tuned_pixel_threshold, val_pixel_f1 = best_pixel_threshold(val_images)
        if tuned_pixel_threshold is not None:
            tuned_pixel = (tuned_pixel_threshold, val_pixel_f1)
            print(f"Best pixel threshold on val: {tuned_pixel_threshold:.2f} (val inpainting F1 {val_pixel_f1:.4f})")

    pred_mask_dir = None
    if args.save_pred_masks:
        pred_mask_dir = output_dir / "pred_masks"
        pred_mask_dir.mkdir(exist_ok=True)

    print(f"Test pass: {args.test_json}")
    test_datasets = build_dataset(args.test_json, args)
    images = run_inference(model, test_datasets, list_images(test_datasets), args, device, with_pixels=True,
                           tuned_pixel_threshold=tuned_pixel_threshold, pred_mask_dir=pred_mask_dir)

    report = build_report(images, args, tuned, tuned_pixel)
    report["checkpoint"] = str(checkpoint_path)
    report["epoch"] = epoch
    report["image_threshold"] = args.image_threshold
    report["pixel_threshold"] = args.pixel_threshold
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_per_image(images, output_dir)

    # Confusion matrices over all test images
    labels = []
    preds = []
    for info in images:
        labels.append(info["label"])
        preds.append(int(info["prob"] > args.image_threshold))
    image_matrix = confusion_matrix(labels, preds, labels=[0, 1])
    plot_confusion(image_matrix, ["Real", "AI"], "Detection (all test images)", output_dir / "confusion_image.png")
    plot_confusion(np.array(report["source"]["all"]["confusion"]), SOURCE_CLASS_NAMES,
                   "Source attribution", output_dir / "confusion_source.png")

    write_summary(report, args, epoch, output_dir)
    print(f"\nSaved summary.md, metrics.json, per_image.csv and confusion plots to {output_dir}")


if __name__ == "__main__":
    main()
