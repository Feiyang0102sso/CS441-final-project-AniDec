"""Draw training curves from the CSV logs of one run (written by script/train.py).

Inputs  (in <run_dir>/metrics/):
    steps.csv  : one row every log_freq steps (epoch_float, lr, grad_norm, every loss)
    epochs.csv : one row per epoch ("train/<metric>", "val/<metric>", val_score, ...)
Outputs (in <run_dir>/plots/):
    step_losses.png, step_lr_grad.png, epoch_losses.png,
    metrics_image.png, metrics_pixel.png, metrics_source.png, val_score.png

Usage (re-draw by hand, from the project root):
    python -m src.engine.plotting output_dir/<run_name>
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on the server
import matplotlib.pyplot as plt

# ================== Constants ==================
STEP_LOSS_NAMES = ["combined_loss", "predict_loss", "cls_loss", "source_loss"]
METRIC_GROUPS = [  # (output file, title, metric name prefix)
    ("metrics_image.png", "Image-level (real vs AI)", "image-level"),
    ("metrics_pixel.png", "Pixel-level (localization, AI images only)", "pixel-level"),
    ("metrics_source.png", "Source-level (generator attribution)", "source-level"),
]
SMOOTH_WINDOW = 25  # moving-average window (in logged steps) drawn over noisy step losses
GRID_COLUMNS = 3
FIGURE_DPI = 120


# ================== Reading ==================
def to_number(text):
    """Parse a CSV cell; empty or non-numeric cells become None."""
    if text is None or text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def read_csv_rows(csv_file):
    """Return the rows of a CSV file as a list of dicts (empty list if the file is missing)."""
    rows = []
    if not csv_file.exists():
        return rows
    with csv_file.open("r", encoding="utf-8", newline="") as opened_file:
        for row in csv.DictReader(opened_file):
            rows.append(row)
    return rows


def get_series(rows, x_key, y_key):
    """Return (xs, ys) of the rows where both columns hold numbers."""
    xs = []
    ys = []
    for row in rows:
        x_value = to_number(row.get(x_key))
        y_value = to_number(row.get(y_key))
        if x_value is None or y_value is None:
            continue
        xs.append(x_value)
        ys.append(y_value)
    return xs, ys


def moving_average(values, window):
    """Trailing moving average, same length as values."""
    averaged = []
    running_sum = 0.0
    for index, value in enumerate(values):
        running_sum = running_sum + value
        if index >= window:
            running_sum = running_sum - values[index - window]
        count = min(index + 1, window)
        averaged.append(running_sum / count)
    return averaged


# ================== Drawing helpers ==================
def make_grid(panel_count, title):
    """Create a figure with enough subplots for panel_count panels; return (figure, flat axes list)."""
    columns = min(GRID_COLUMNS, max(panel_count, 1))
    rows = math.ceil(max(panel_count, 1) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.6 * rows), squeeze=False)
    figure.suptitle(title)
    flat_axes = []
    for axis_row in axes:
        for axis in axis_row:
            flat_axes.append(axis)
    # Hide unused panels
    for axis in flat_axes[panel_count:]:
        axis.set_visible(False)
    return figure, flat_axes


def save_figure(figure, output_file):
    """Save and close a figure."""
    figure.tight_layout()
    figure.savefig(output_file, dpi=FIGURE_DPI)
    plt.close(figure)


def get_metric_names(epoch_rows, prefix):
    """Metric names (without "train/" / "val/") that start with prefix, in column order."""
    names = []
    if len(epoch_rows) == 0:
        return names
    for column in epoch_rows[0].keys():
        for split_prefix in ["train/", "val/"]:
            if column.startswith(split_prefix):
                metric_name = column[len(split_prefix):]
                if metric_name.startswith(prefix) and metric_name not in names:
                    names.append(metric_name)
    return names


# ================== Plots ==================
def plot_step_losses(step_rows, plot_dir):
    """Each loss against (fractional) epoch: raw values faint, moving average solid."""
    loss_names = []
    for name in STEP_LOSS_NAMES:
        xs, ys = get_series(step_rows, "epoch_float", name)
        if len(xs) > 0:
            loss_names.append(name)
    if len(loss_names) == 0:
        return
    figure, axes = make_grid(len(loss_names), "Training losses (per logged step)")
    for axis, name in zip(axes, loss_names):
        xs, ys = get_series(step_rows, "epoch_float", name)
        axis.plot(xs, ys, alpha=0.25, linewidth=0.8, label="raw")
        axis.plot(xs, moving_average(ys, SMOOTH_WINDOW), linewidth=1.5, label=f"avg of {SMOOTH_WINDOW}")
        axis.set_title(name)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    save_figure(figure, plot_dir / "step_losses.png")


def plot_lr_and_grad(step_rows, plot_dir):
    """Learning rate and gradient norm against epoch."""
    figure, axes = make_grid(2, "Learning rate and gradient norm")
    for axis, name in zip(axes, ["lr", "grad_norm"]):
        xs, ys = get_series(step_rows, "epoch_float", name)
        axis.plot(xs, ys, linewidth=1.2)
        axis.set_title(name)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
    save_figure(figure, plot_dir / "step_lr_grad.png")


def plot_epoch_losses(epoch_rows, plot_dir):
    """Epoch-average training losses."""
    loss_names = []
    for name in STEP_LOSS_NAMES:
        xs, ys = get_series(epoch_rows, "epoch", f"train/{name}")
        if len(xs) > 0:
            loss_names.append(name)
    if len(loss_names) == 0:
        return
    figure, axes = make_grid(len(loss_names), "Training losses (epoch average)")
    for axis, name in zip(axes, loss_names):
        xs, ys = get_series(epoch_rows, "epoch", f"train/{name}")
        axis.plot(xs, ys, marker="o", markersize=3)
        axis.set_title(name)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
    save_figure(figure, plot_dir / "epoch_losses.png")


def plot_metric_group(epoch_rows, plot_dir, file_name, title, prefix):
    """One panel per metric of a group, train and val curves together."""
    metric_names = get_metric_names(epoch_rows, prefix)
    if len(metric_names) == 0:
        return
    figure, axes = make_grid(len(metric_names), title)
    for axis, metric_name in zip(axes, metric_names):
        for split_name in ["train", "val"]:
            xs, ys = get_series(epoch_rows, "epoch", f"{split_name}/{metric_name}")
            if len(xs) > 0:
                axis.plot(xs, ys, marker="o", markersize=3, label=split_name)
        # "pixel-level F1" -> "F1"
        short_name = metric_name.replace(prefix, "").strip(" -")
        if short_name == "":
            short_name = metric_name
        axis.set_title(short_name)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    save_figure(figure, plot_dir / file_name)


def plot_val_score(epoch_rows, plot_dir):
    """The score used to pick the best checkpoint, with the best epoch marked."""
    xs, ys = get_series(epoch_rows, "epoch", "val_score")
    if len(xs) == 0:
        return
    figure, axes = make_grid(1, "Validation score (checkpoint selection)")
    axis = axes[0]
    axis.plot(xs, ys, marker="o", markersize=3)
    best_index = ys.index(max(ys))
    axis.scatter([xs[best_index]], [ys[best_index]], color="red", zorder=3,
                 label=f"best: epoch {int(xs[best_index])}, {ys[best_index]:.4f}")
    axis.set_xlabel("epoch")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    save_figure(figure, plot_dir / "val_score.png")


def plot_training_curves(run_dir):
    """Re-draw every plot of a run from its CSV logs."""
    run_dir = Path(run_dir)
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    step_rows = read_csv_rows(run_dir / "metrics" / "steps.csv")
    epoch_rows = read_csv_rows(run_dir / "metrics" / "epochs.csv")

    plot_step_losses(step_rows, plot_dir)
    plot_lr_and_grad(step_rows, plot_dir)
    plot_epoch_losses(epoch_rows, plot_dir)
    for file_name, title, prefix in METRIC_GROUPS:
        plot_metric_group(epoch_rows, plot_dir, file_name, title, prefix)
    plot_val_score(epoch_rows, plot_dir)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.engine.plotting <run_dir>")
    plot_training_curves(sys.argv[1])
    print(f"Plots written to {Path(sys.argv[1]) / 'plots'}")
