"""Train AniDet on one GPU, log every metric, draw curves, then test the best checkpoint.

Rewritten from _legacy/train.py (same model, losses, data pipeline and pretrained-checkpoint
phases); what changed:
    - several json files per split (e.g. train.json + train-pixiv.json)
    - validation includes real images; pixel metrics on AI images only (see src/engine)
    - one run folder per run with full logs, CSV metrics and plots (layout below)
    - only checkpoint-last.pth and checkpoint-best.pth are kept
    - after training, the best checkpoint is evaluated on the test split

Run folder (<output_dir>/<run_name>_<YYYYmmdd-HHMMSS>/):
    train.log              everything: args, every logged step, full metric tables, tracebacks
    config.json            args, versions, GPU, git commit, dataset sizes
    metrics/steps.csv      every --log_freq steps: lr, grad norm, every loss
    metrics/epochs.csv     every epoch: all train and val metrics, val score, best flag
    metrics/epochs.jsonl   same, one JSON per line
    plots/*.png            curves, redrawn after every epoch (src/engine/plotting.py)
    weights/               checkpoint-last.pth, checkpoint-best.pth
                           (not "checkpoints/": JupyterLab cannot open a folder of that name,
                           since ".../checkpoints" is a reserved Jupyter API path)
    test_metrics.json      final test of the best checkpoint
    tensorboard/           TensorBoard events
The console only shows short progress lines and one summary line per epoch.

Usage (from the project root): see script/train.sh
"""
import argparse
import csv
import datetime
import json
import logging
import platform
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

# timm / torch print deprecation notices (FutureWarning) at import and on every autocast call;
# they say nothing about this run, so they are dropped. Other warnings reach train.log.
warnings.filterwarnings("ignore", category=FutureWarning)

# Make `src` importable no matter where the script is started from
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import timm.optim.optim_factory as optim_factory
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

import src.engine.misc as misc
from src.datasets import AnimeDataset
from src.engine import test_one_epoch, train_one_epoch
from src.engine.plotting import plot_training_curves
from src.evaluation import (ImageAccuracy, ImageAUC, ImageConfusionMatrix, ImageF1, ImagePrecision,
                            ImageRecall, PixelAccuracy, PixelAUC, PixelF1, PixelIOU, PixelPrecision,
                            PixelRecall, SourceAccuracy, SourceConfusionMatrix, SourceF1,
                            SourcePrecision, SourceRecall)
from src.models import AniDet
from src.transforms import get_albu_transforms

logger = logging.getLogger("train")

# ================== Constants ==================
# Shown in the one-line epoch summary on the console: (short label, metric name)
SUMMARY_METRICS = [
    ("img AUC", "image-level AUC"),
    ("img F1", "image-level F1"),
    ("px F1", "pixel-level F1"),
    ("px IoU", "pixel-level IOU"),
    ("src F1", "source-level F1"),
]
SOURCE_CLASS_NAMES = ["Real", "FLUX", "SDXL", "SD"]  # source label 0..3 (src/datasets/iml_datasets.py)
# Folder for checkpoint-*.pth. Not "checkpoints": Jupyter reserves the URL ".../<path>/checkpoints"
# for file checkpoints, so JupyterLab cannot open a folder with that name.
WEIGHTS_DIR_NAME = "weights"
# Pretrained full-model checkpoint (--checkpoint_path): heads whose shape changed since then
DROPPED_PRETRAINED_PREFIXES = ("auto_weight.", "cls_head.", "source_head.")
PHASE1_TRAINABLE_MODULES = ["cls_adapter", "cls_head", "predict_head", "featurePyramid_net",
                            "fusion_layers", "auto_weight"]
PHASE2_TRAINABLE_MODULES = ["source_head", "source_adapter", "auto_weight"]
# --train_mask_only: only the localization decoder learns; backbones, fusion, cls and source
# heads stay exactly as in the checkpoint, so detection / attribution results do not change
MASK_TRAINABLE_MODULES = ["featurePyramid_net", "predict_head"]
MASK_REFINER_PREFIX = "mask_refiner."  # --mask_refiner: new module, absent from older checkpoints


# ================== Arguments ==================
def get_args_parser():
    """All command-line options; defaults match script/train.sh."""
    parser = argparse.ArgumentParser("AniDet training", add_help=True)

    # ---- data ----
    parser.add_argument("--data_root", default="data512",
                        help="folder the json image paths are relative to")
    parser.add_argument("--train_json", nargs="+", default=["data512/train.json", "data512/train-pixiv.json"])
    parser.add_argument("--val_json", nargs="+", default=["data512/val.json", "data512/val-pixiv.json"])
    parser.add_argument("--test_json", nargs="+", default=["data512/test.json", "data512/test-pixiv.json"])
    parser.add_argument("--no_final_test", action="store_true", help="skip testing the best checkpoint at the end")
    parser.add_argument("--image_size", default=512, type=int)
    parser.add_argument("--if_padding", action="store_true", help="pad images to image_size")
    parser.add_argument("--if_resizing", action="store_true", help="resize images to image_size")
    parser.add_argument("--edge_mask_width", default=None, type=int)
    parser.add_argument("--use_heavy_aug", action="store_true", help="heavy training augmentation")
    parser.add_argument("--debug_subset", default=0, type=int,
                        help="use only N random images per split (quick end-to-end check); 0 = all")

    # ---- model and pretrained weights ----
    parser.add_argument("--seg_pretrain_path", default="ckpts/pre-train/mit_b3.pth",
                        help="SegFormer MiT-b3 ImageNet weights")
    parser.add_argument("--conv_pretrain_path", default="ckpts/pre-train/convnext_tiny.pth",
                        help="ConvNeXt-tiny ImageNet weights (script/download_pretrained.py); 'none' = random init")
    parser.add_argument("--checkpoint_path", default="",
                        help="optional full AniDet checkpoint to fine-tune (enables the phase freezing below)")
    parser.add_argument("--train_source_only", action="store_true",
                        help="with --checkpoint_path: freeze everything except the source head (phase 2)")
    parser.add_argument("--train_mask_only", action="store_true",
                        help="with --checkpoint_path: load every weight, train only the localization decoder")
    parser.add_argument("--mask_loss_type", default="bce", choices=["bce", "bce_dice_edge"],
                        help="bce = original; bce_dice_edge = edge-weighted BCE + Dice (needs --edge_mask_width for the edge part)")
    parser.add_argument("--dice_weight", default=1.0, type=float)
    parser.add_argument("--edge_weight", default=4.0, type=float, help="extra BCE weight of region-border pixels")
    parser.add_argument("--mask_refiner", action="store_true",
                        help="add the high-resolution MaskRefiner (src/models/AniDet/mask_refiner.py); "
                             "with --train_mask_only it is trained together with the decoder")
    parser.add_argument("--disable_source_loss", action="store_true", help="train without the source loss")
    parser.add_argument("--if_predict_label", action="store_true")

    # ---- optimisation ----
    parser.add_argument("--batch_size", default=4, type=int, help="per step")
    parser.add_argument("--accum_iter", default=4, type=int, help="gradient accumulation steps")
    parser.add_argument("--test_batch_size", default=8, type=int)
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--warmup_epochs", default=2, type=int)
    parser.add_argument("--lr", default=None, type=float, help="absolute lr; default blr * effective batch / 256")
    parser.add_argument("--blr", default=1e-3, type=float)
    parser.add_argument("--min_lr", default=0.0, type=float)
    parser.add_argument("--weight_decay", default=0.05, type=float)
    parser.add_argument("--if_not_amp", action="store_false", help="disable mixed precision")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--device", default="cuda")

    # ---- validation, checkpoints, logging ----
    parser.add_argument("--test_period", default=1, type=int, help="validate every N epochs")
    parser.add_argument("--no_model_eval", action="store_true", help="do not call model.eval() when validating")
    parser.add_argument("--best_metric", nargs="+",
                        default=["image-level AUC", "pixel-level F1", "source-level F1"],
                        help="val metrics averaged into the score that picks checkpoint-best.pth")
    parser.add_argument("--output_dir", default="output_dir")
    parser.add_argument("--run_name", default="anidet")
    parser.add_argument("--resume", default=None,
                        help="checkpoint-last.pth of an earlier run; continues in that run folder")
    parser.add_argument("--log_freq", default=20, type=int, help="full log line + steps.csv row every N steps")
    parser.add_argument("--console_freq", default=200, type=int, help="short console line every N steps")
    parser.add_argument("--log_per_epoch_count", default=20, type=int, help="TensorBoard points per epoch")
    return parser


# ================== Logging ==================
class StreamToLogger(object):
    """File-like object that sends whole lines to a logger (used for stray print / stderr output)."""

    def __init__(self, target_logger, level):
        self.target_logger = target_logger
        self.level = level
        self.buffer = ""

    def write(self, message):
        self.buffer = self.buffer + message
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if line.strip() != "":
                self.target_logger.log(self.level, line.rstrip())

    def flush(self):
        if self.buffer.strip() != "":
            self.target_logger.log(self.level, self.buffer.rstrip())
        self.buffer = ""

    def isatty(self):
        return False


class ConsoleFilter(logging.Filter):
    """Keep Python warnings off the console (they still reach train.log)."""

    def filter(self, record):
        return record.name != "py.warnings"


def setup_logging(log_file):
    """Full DEBUG log to log_file, short INFO lines to the console.

    Stray print() output (model code, misc helpers) goes to the file only; stderr output
    is logged as WARNING (file and console); uncaught exceptions are logged with traceback.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.__stdout__)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
    console_handler.addFilter(ConsoleFilter())
    root_logger.addHandler(console_handler)

    logging.captureWarnings(True)
    # Third-party libraries are chatty at DEBUG level
    for noisy_name in ["matplotlib", "PIL", "urllib3", "h5py"]:
        logging.getLogger(noisy_name).setLevel(logging.WARNING)

    sys.stdout = StreamToLogger(logging.getLogger("stdout"), logging.DEBUG)
    sys.stderr = StreamToLogger(logging.getLogger("stderr"), logging.WARNING)
    sys.excepthook = log_uncaught_exception


def log_uncaught_exception(exception_type, exception, traceback):
    """Write a crash with its traceback to train.log and the console."""
    logger.critical("Uncaught exception, training stopped", exc_info=(exception_type, exception, traceback))


def get_git_commit():
    """Current git commit of the project, or 'unknown' outside a git checkout."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    return result.stdout.strip()


def write_config(run_dir, args, dataset_sizes):
    """Save everything needed to reproduce the run to config.json."""
    gpu_name = "none"
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    config = {
        "command": " ".join(sys.argv),
        "start_time": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu_name,
        "dataset_sizes": dataset_sizes,
        "args": vars(args),
    }
    # A resumed run keeps the original config.json and writes its own next to it
    config_file = run_dir / "config.json"
    if args.resume:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        config_file = run_dir / f"config_resume_{timestamp}.json"
    config_file.write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    logger.debug("Config:\n" + json.dumps(config, indent=2, default=str))


# ================== CSV metric logs ==================
class StepLog(object):
    """Appends one row per logged training step to steps.csv (columns fixed by the first row)."""

    def __init__(self, csv_file):
        self.csv_file = csv_file
        self.fieldnames = None
        if csv_file.exists():
            with csv_file.open("r", encoding="utf-8", newline="") as opened_file:
                self.fieldnames = csv.DictReader(opened_file).fieldnames

    def write(self, row):
        """Append one row; also called by train_one_epoch through step_recorder."""
        is_new_file = self.fieldnames is None
        if is_new_file:
            self.fieldnames = list(row.keys())
        with self.csv_file.open("a", encoding="utf-8", newline="") as opened_file:
            writer = csv.DictWriter(opened_file, fieldnames=self.fieldnames, extrasaction="ignore")
            if is_new_file:
                writer.writeheader()
            writer.writerow(row)


class EpochLog(object):
    """Keeps all epoch rows; rewrites epochs.csv (union of columns) and appends epochs.jsonl."""

    def __init__(self, metrics_dir):
        self.csv_file = metrics_dir / "epochs.csv"
        self.jsonl_file = metrics_dir / "epochs.jsonl"
        self.rows = []
        # On resume, keep the rows of the earlier part of the run
        if self.jsonl_file.exists():
            with self.jsonl_file.open("r", encoding="utf-8") as opened_file:
                for line in opened_file:
                    if line.strip() != "":
                        self.rows.append(json.loads(line))

    def add(self, row):
        """Store one epoch row and update both files."""
        self.rows.append(row)
        with self.jsonl_file.open("a", encoding="utf-8") as opened_file:
            opened_file.write(json.dumps(row) + "\n")

        fieldnames = []
        for stored_row in self.rows:
            for key in stored_row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        with self.csv_file.open("w", encoding="utf-8", newline="") as opened_file:
            writer = csv.DictWriter(opened_file, fieldnames=fieldnames)
            writer.writeheader()
            for stored_row in self.rows:
                writer.writerow(stored_row)


# ================== Data ==================
def build_dataset(json_files, args, transform):
    """AnimeDataset over one or more json files (real images included)."""
    datasets = []
    for json_file in json_files:
        dataset = AnimeDataset(
            json_file,
            is_padding=args.if_padding,
            is_resizing=args.if_resizing,
            output_size=(args.image_size, args.image_size),
            common_transforms=transform,
            edge_width=args.edge_mask_width,
            post_funcs=None,
            raw_img_data_root=args.data_root,
            edited_img_data_root=args.data_root,
        )
        logger.debug(f"{json_file}: {len(dataset)} images")
        datasets.append(dataset)
    if len(datasets) == 1:
        full_dataset = datasets[0]
    else:
        full_dataset = ConcatDataset(datasets)

    if args.debug_subset > 0 and args.debug_subset < len(full_dataset):
        # Random (seeded) pick, so the subset mixes every json file and real / AI images
        indices = random.Random(args.seed).sample(range(len(full_dataset)), args.debug_subset)
        logger.info(f"debug_subset: using {args.debug_subset} of {len(full_dataset)} images")
        return Subset(full_dataset, indices)
    return full_dataset


def build_loader(dataset, batch_size, shuffle, args):
    """DataLoader; drop_last only for training (keeps every val / test image)."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=args.num_workers,
                      pin_memory=True, drop_last=shuffle)


# ================== Model ==================
def build_evaluators(with_confusion_matrices=False):
    """Every image-, pixel- and source-level metric."""
    evaluators = [
        ImageAUC(), ImageAccuracy(), ImageF1(), ImagePrecision(), ImageRecall(),
        PixelF1(), PixelIOU(), PixelAccuracy(), PixelPrecision(), PixelRecall(), PixelAUC(),
        SourceAccuracy(), SourcePrecision(), SourceRecall(), SourceF1(),
    ]
    if with_confusion_matrices:
        evaluators.append(ImageConfusionMatrix(class_names=["Real", "AI"]))
        evaluators.append(SourceConfusionMatrix(num_classes=len(SOURCE_CLASS_NAMES),
                                                class_names=SOURCE_CLASS_NAMES))
    return evaluators


def build_model(args):
    """AniDet with both ImageNet backbones loaded from local files."""
    conv_pretrain_path = args.conv_pretrain_path
    if conv_pretrain_path.lower() == "none":
        conv_pretrain_path = None
    model = AniDet(seg_pretrain_path=args.seg_pretrain_path, conv_pretrain_path=conv_pretrain_path,
                   image_size=args.image_size, mask_loss_type=args.mask_loss_type,
                   dice_weight=args.dice_weight, edge_weight=args.edge_weight,
                   use_mask_refiner=args.mask_refiner)
    logger.info(f"Model: AniDet, SegFormer weights {args.seg_pretrain_path}, ConvNeXt weights {conv_pretrain_path}, "
                f"mask loss {args.mask_loss_type}, mask refiner {args.mask_refiner}")
    return model


def apply_pretrained_checkpoint(model, args):
    """Load a full AniDet checkpoint and freeze modules by phase (same rules as _legacy/train.py)."""
    checkpoint = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model"]

    if args.train_mask_only:
        # A checkpoint of this code: every weight fits, nothing is dropped. Only a new mask
        # refiner may be missing (it then starts from its zero-residual init).
        load_result = model.load_state_dict(state_dict, strict=False)
        missing_keys = []
        for key in load_result.missing_keys:
            if not key.startswith(MASK_REFINER_PREFIX):
                missing_keys.append(key)
        if len(missing_keys) > 0 or len(load_result.unexpected_keys) > 0:
            raise RuntimeError(f"Checkpoint does not fit the model: missing {missing_keys}, "
                               f"unexpected {load_result.unexpected_keys}")
        if len(load_result.missing_keys) > 0:
            logger.info(f"Mask refiner not in the checkpoint: {len(load_result.missing_keys)} tensors start fresh")

        trainable_modules = list(MASK_TRAINABLE_MODULES)
        if args.mask_refiner:
            trainable_modules.append("mask_refiner")
        for param in model.parameters():
            param.requires_grad = False
        for name, param in model.named_parameters():
            for module_name in trainable_modules:
                if name.startswith(module_name + "."):
                    param.requires_grad = True
        # Frozen source head: skip its gradient work
        args.disable_source_loss = True
        logger.info(f"Mask-only fine-tune from {args.checkpoint_path} (epoch {checkpoint.get('epoch')}): "
                    f"training only {trainable_modules}")
        return

    dropped_keys = []
    for key in list(state_dict.keys()):
        if key.startswith(DROPPED_PRETRAINED_PREFIXES):
            dropped_keys.append(key)
            del state_dict[key]
    model.load_state_dict(state_dict, strict=False)
    logger.info(f"Loaded {args.checkpoint_path}, dropped {len(dropped_keys)} head params")
    logger.debug(f"Dropped keys: {dropped_keys}")

    for param in model.parameters():
        param.requires_grad = False
    if args.train_source_only:
        logger.info("Phase 2: training only source_head + source_adapter + auto_weight")
        trainable_modules = PHASE2_TRAINABLE_MODULES
    else:
        args.disable_source_loss = True
        logger.info("Phase 1: training mask + cls (source head frozen, source loss off)")
        trainable_modules = PHASE1_TRAINABLE_MODULES
    for name, param in model.named_parameters():
        for module_name in trainable_modules:
            if module_name in name:
                param.requires_grad = True


def log_parameter_counts(model):
    """Trainable / total parameters per top-level module (file) and in total (console)."""
    total_count = 0
    trainable_count = 0
    for module_name, module in model.named_children():
        module_total = 0
        module_trainable = 0
        for param in module.parameters():
            module_total = module_total + param.numel()
            if param.requires_grad:
                module_trainable = module_trainable + param.numel()
        logger.debug(f"  {module_name}: {module_trainable:,} trainable / {module_total:,}")
        total_count = total_count + module_total
        trainable_count = trainable_count + module_trainable
    logger.info(f"Parameters: {trainable_count / 1e6:.1f}M trainable / {total_count / 1e6:.1f}M total")


# ================== Checkpoints ==================
def save_checkpoint(checkpoint_file, model, optimizer, loss_scaler, epoch, best_score, args):
    """Save everything needed to resume (or to evaluate) the model."""
    to_save = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": loss_scaler.state_dict(),
        "epoch": epoch,
        "best_score": best_score,
        "args": vars(args),
    }
    torch.save(to_save, checkpoint_file)
    logger.debug(f"Saved {checkpoint_file} (epoch {epoch})")


def compute_score(val_stats, metric_names):
    """Mean of the chosen validation metrics (higher is better)."""
    values = []
    for metric_name in metric_names:
        if metric_name not in val_stats:
            raise KeyError(f"--best_metric '{metric_name}' not found; available: {sorted(val_stats.keys())}")
        values.append(float(val_stats[metric_name]))
    return float(np.mean(values))


def format_summary(stats):
    """Short 'img AUC 0.931 | px F1 0.612 ...' text of the SUMMARY_METRICS."""
    parts = []
    for short_label, metric_name in SUMMARY_METRICS:
        if metric_name in stats:
            parts.append(f"{short_label} {stats[metric_name]:.4f}")
    return " | ".join(parts)


# ================== Run folder ==================
def prepare_run_dir(args):
    """New timestamped run folder, or the folder of the checkpoint being resumed."""
    if args.resume:
        # <run_dir>/weights/checkpoint-last.pth
        run_dir = Path(args.resume).resolve().parent.parent
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(args.output_dir) / f"{args.run_name}_{timestamp}"
    for sub_dir in ["metrics", "plots", WEIGHTS_DIR_NAME, "tensorboard"]:
        (run_dir / sub_dir).mkdir(parents=True, exist_ok=True)
    return run_dir


# ================== Final test ==================
def run_final_test(model, run_dir, args, device):
    """Evaluate checkpoint-best.pth (or -last if no best) on the test split; write test_metrics.json."""
    checkpoint_file = run_dir / WEIGHTS_DIR_NAME / "checkpoint-best.pth"
    if not checkpoint_file.exists():
        checkpoint_file = run_dir / WEIGHTS_DIR_NAME / "checkpoint-last.pth"
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    logger.info(f"Final test: {checkpoint_file.name} (epoch {checkpoint['epoch']}) on {args.test_json}")

    test_dataset = build_dataset(args.test_json, args, get_albu_transforms("test"))
    test_loader = build_loader(test_dataset, args.test_batch_size, False, args)
    # The confusion matrix evaluators save their plots to args.full_log_dir
    args.full_log_dir = str(run_dir / "plots")
    evaluators = build_evaluators(with_confusion_matrices=True)
    test_stats = test_one_epoch(model, data_loader=test_loader, evaluator_list=evaluators, device=device,
                                epoch=checkpoint["epoch"], name="test", log_writer=None, args=args,
                                is_test=True)
    result = {
        "checkpoint": str(checkpoint_file),
        "epoch": checkpoint["epoch"],
        "test_images": len(test_dataset),
        "metrics": test_stats,
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info(f"TEST | {format_summary(test_stats)}")
    logger.info(f"All test metrics in {run_dir / 'test_metrics.json'}")


# ================== Main ==================
def main(args):
    """Train, validate every test_period epochs, keep last / best checkpoints, test the best."""
    if not args.if_padding and not args.if_resizing:
        raise SystemExit("Pass --if_resizing or --if_padding")

    run_dir = prepare_run_dir(args)
    setup_logging(run_dir / "train.log")
    logger.info(f"Run folder: {run_dir}")
    logger.debug("Args:\n" + json.dumps(vars(args), indent=2, default=str))

    args.distributed = False  # single GPU; tester.py reads this flag
    device = torch.device(args.device)
    misc.seed_torch(args.seed)

    # ---- data ----
    if args.use_heavy_aug:
        train_transform = get_albu_transforms("train_heavy")
    else:
        train_transform = get_albu_transforms("train")
    train_dataset = build_dataset(args.train_json, args, train_transform)
    val_dataset = build_dataset(args.val_json, args, get_albu_transforms("test"))
    train_loader = build_loader(train_dataset, args.batch_size, True, args)
    val_loader = build_loader(val_dataset, args.test_batch_size, False, args)
    dataset_sizes = {"train": len(train_dataset), "val": len(val_dataset)}
    logger.info(f"Images: train {len(train_dataset)}, val {len(val_dataset)} "
                f"({len(train_loader)} steps per epoch)")

    # ---- model ----
    model = build_model(args)
    if args.checkpoint_path != "":
        apply_pretrained_checkpoint(model, args)
    log_parameter_counts(model)
    model.to(device)
    write_config(run_dir, args, dataset_sizes)

    effective_batch_size = args.batch_size * args.accum_iter
    if args.lr is None:
        args.lr = args.blr * effective_batch_size / 256
    logger.info(f"lr {args.lr:.2e}, effective batch {effective_batch_size} "
                f"({args.batch_size} x {args.accum_iter} accumulation), {args.epochs} epochs")

    # timm's optimizer factory sets no weight decay for bias and norm layers
    args.opt = "AdamW"
    args.betas = (0.9, 0.999)
    args.momentum = 0.9
    optimizer = optim_factory.create_optimizer(args, model)
    loss_scaler = misc.NativeScalerWithGradNormCount()
    logger.debug(str(optimizer))

    # ---- resume ----
    start_epoch = 0
    best_score = -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        loss_scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_score = checkpoint["best_score"]
        logger.info(f"Resumed from {args.resume}: starting at epoch {start_epoch}, best score {best_score:.4f}")

    log_writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
    step_log = StepLog(run_dir / "metrics" / "steps.csv")
    epoch_log = EpochLog(run_dir / "metrics")
    evaluators = build_evaluators()
    checkpoint_dir = run_dir / WEIGHTS_DIR_NAME

    training_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        train_stats = train_one_epoch(model, train_loader, optimizer, device, epoch, loss_scaler,
                                      log_writer=log_writer, log_per_epoch_count=args.log_per_epoch_count,
                                      args=args, evaluator_list=evaluators, step_recorder=step_log.write)

        row = {"epoch": epoch}
        for key, value in train_stats.items():
            row[f"train/{key}"] = value

        val_stats = None
        is_best = False
        if epoch % args.test_period == 0 or epoch + 1 == args.epochs:
            val_stats = test_one_epoch(model, data_loader=val_loader, evaluator_list=evaluators,
                                       device=device, epoch=epoch, name="val", log_writer=log_writer,
                                       args=args, is_test=True)
            for key, value in val_stats.items():
                row[f"val/{key}"] = value
            score = compute_score(val_stats, args.best_metric)
            row["val_score"] = score
            log_writer.add_scalar("val_score", score, epoch)
            if score > best_score:
                best_score = score
                is_best = True
                save_checkpoint(checkpoint_dir / "checkpoint-best.pth", model, optimizer, loss_scaler,
                                epoch, best_score, args)

        save_checkpoint(checkpoint_dir / "checkpoint-last.pth", model, optimizer, loss_scaler,
                        epoch, best_score, args)
        epoch_minutes = (time.time() - epoch_start) / 60
        row["epoch_minutes"] = round(epoch_minutes, 2)
        row["is_best"] = is_best
        epoch_log.add(row)
        log_writer.flush()

        # A plotting problem must not stop a long run; the CSVs hold the data anyway
        try:
            plot_training_curves(run_dir)
        except Exception:
            logger.exception("Plotting failed (training continues)")

        # One summary line per epoch on the console
        summary = f"Epoch {epoch + 1}/{args.epochs} ({epoch_minutes:.1f} min) | train loss {train_stats.get('combined_loss', float('nan')):.4f}"
        if val_stats is not None:
            summary = summary + f" | VAL {format_summary(val_stats)} | score {row['val_score']:.4f}"
            if is_best:
                summary = summary + " *best*"
        logger.info(summary)
        torch.cuda.empty_cache()

    total_time = datetime.timedelta(seconds=int(time.time() - training_start))
    logger.info(f"Training done in {total_time}, best val score {best_score:.4f}")
    log_writer.close()

    if not args.no_final_test:
        run_final_test(model, run_dir, args, device)
    logger.info(f"Logs, metrics and plots in {run_dir}")


if __name__ == "__main__":
    main(get_args_parser().parse_args())
