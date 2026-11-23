"""Resize every image of one or more dataset folders to a fixed square size, as PNG.

Each source folder is mirrored under the output root:
    data/pixiv/ai/123_p0.jpg        -> data512/pixiv/ai/123_p0.png
    data2/train/mask/1/hat.png      -> data512/data2/train/mask/1/hat.png
    data2/train.json                -> data512/data2/train.json (image paths now end in .png)

Rules:
    - Images: read like src.datasets.utils.pil_loader (PIL, RGB, alpha dropped, EXIF orientation
      ignored), resized with cv2.INTER_AREA (anti-aliased, so heavy downscaling adds no aliasing),
      saved as lossless PNG. Re-saving JPEG sources as JPEG would add a second compression to
      them only, and most real images are JPEG: a label shortcut.
    - Masks (any file under a folder named "mask"): grayscale, nearest neighbour, so they stay
      binary and keep the same size as their image.
    - .json / .jsonl: copied with every relative image path switched to .png (URLs untouched).
    - Any other file (e.g. image_info/*.txt): copied as is.
    - Existing outputs are skipped, so an interrupted run can simply be restarted.

Usage (run from the project root):
    python data_pipeline/resize.py data/pixiv data2 --output-root data512
    (or double-click data_pipeline/resize.bat)
"""
import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

# ================== Constants ==================
TARGET_SIZE = 512  # output width and height in pixels
IMAGE_INTERPOLATION = cv2.INTER_AREA
MASK_INTERPOLATION = cv2.INTER_NEAREST
MASK_DIR_NAME = "mask"  # files below a folder with this name are treated as masks
IMAGE_SUFFIXES = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
OUTPUT_SUFFIX = ".png"
JSON_SUFFIXES = [".json", ".jsonl"]

WORKER_COUNT = max(1, (os.cpu_count() or 2) - 1)  # leave one core free
CHUNK_SIZE = 16  # images handed to a worker at once
LOG_EVERY = 1000  # print progress every N images

Image.MAX_IMAGE_PIXELS = None  # some Pixiv originals are huge; they are trusted local files


# ================== Path helpers ==================
def is_image(path):
    """True if the file is an image by suffix."""
    return path.suffix.lower() in IMAGE_SUFFIXES


def is_mask(relative_path):
    """True if the file lies below a folder named MASK_DIR_NAME."""
    for folder_name in relative_path.parts[:-1]:
        if folder_name.lower() == MASK_DIR_NAME:
            return True
    return False


def to_png_path_text(text):
    """Switch a relative image path string to .png; leave URLs and non-image strings alone."""
    if text.startswith("http://") or text.startswith("https://"):
        return text
    suffix = Path(text).suffix
    if suffix.lower() not in IMAGE_SUFFIXES:
        return text
    return text[:-len(suffix)] + OUTPUT_SUFFIX


def rewrite_image_paths(value):
    """Return a copy of a parsed JSON value with every image path string switched to .png."""
    if isinstance(value, str):
        return to_png_path_text(value)
    if isinstance(value, list):
        new_list = []
        for item in value:
            new_list.append(rewrite_image_paths(item))
        return new_list
    if isinstance(value, dict):
        new_dict = {}
        for key, item in value.items():
            new_dict[key] = rewrite_image_paths(item)
        return new_dict
    return value


# ================== Per-file work ==================
def read_with_opencv(source_path, mask_flag):
    """Fallback reader for files PIL rejects, e.g. a PNG whose metadata (tEXt) chunk has a bad
    checksum while its pixels are fine. OpenCV skips broken metadata chunks."""
    raw_bytes = np.fromfile(source_path, dtype=np.uint8)  # np.fromfile also handles non-ASCII paths
    if mask_flag:
        pixels = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
    else:
        # Ignore EXIF orientation, like PIL does
        pixels = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if pixels is None:
        raise ValueError(f"Neither PIL nor OpenCV can read {source_path}")
    if not mask_flag:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
    print(f"PIL could not read {source_path}, used OpenCV instead")
    return pixels


def resize_image(task):
    """Resize one image (or mask) and save it as PNG. Runs in a worker process.

    Args:
        task (tuple[str, str, bool]): (source path, output path, is_mask).
    """
    source_path, output_path, mask_flag = task
    try:
        with open(source_path, "rb") as opened_file:
            image = Image.open(opened_file)
            if mask_flag:
                pixels = np.array(image.convert("L"))
            else:
                pixels = np.array(image.convert("RGB"))
    except UnidentifiedImageError:
        pixels = read_with_opencv(source_path, mask_flag)

    if mask_flag:
        interpolation = MASK_INTERPOLATION
    else:
        interpolation = IMAGE_INTERPOLATION
    resized = cv2.resize(pixels, (TARGET_SIZE, TARGET_SIZE), interpolation=interpolation)

    # Write to a temp file first, so an interrupted run never leaves a broken PNG behind
    output_path = Path(output_path)
    temp_path = output_path.with_name(output_path.name + ".part")
    Image.fromarray(resized).save(temp_path, format="PNG")
    temp_path.replace(output_path)


def copy_json(source_path, output_path):
    """Copy a .json or .jsonl file with its image paths switched to .png."""
    text = source_path.read_text(encoding="utf-8")
    if source_path.suffix.lower() == ".jsonl":
        new_lines = []
        for line in text.splitlines():
            if line.strip() == "":
                continue
            record = rewrite_image_paths(json.loads(line))
            new_lines.append(json.dumps(record, ensure_ascii=False))
        output_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    else:
        data = rewrite_image_paths(json.loads(text))
        output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ================== Planning ==================
def plan_folder(source_root, output_root, image_tasks, other_files, used_outputs):
    """Walk one source folder and queue its images and other files.

    Args:
        source_root (Path): folder to mirror, e.g. data/pixiv.
        output_root (Path): e.g. data512; the folder lands at output_root / source_root.name.
        image_tasks (list): (source, output, is_mask) tuples of images still to resize; appended to.
        other_files (list): (source, output) pairs of non-image files; appended to.
        used_outputs (dict): output path -> source path, to catch "a.jpg" and "a.png" colliding.

    Returns:
        int: images skipped because their output already exists.
    """
    target_root = output_root / source_root.name
    skipped_count = 0
    for source_path in sorted(source_root.rglob("*")):
        if not source_path.is_file():
            continue
        if source_path.name.endswith(".part"):
            continue
        relative_path = source_path.relative_to(source_root)

        if is_image(source_path):
            output_path = target_root / relative_path.with_suffix(OUTPUT_SUFFIX)
        else:
            output_path = target_root / relative_path

        if output_path in used_outputs:
            raise SystemExit(f"Two sources map to one output {output_path}:\n"
                             f"  {used_outputs[output_path]}\n  {source_path}")
        used_outputs[output_path] = source_path

        if not is_image(source_path):
            other_files.append((source_path, output_path))
            continue
        if output_path.exists():
            skipped_count = skipped_count + 1
            continue
        image_tasks.append((str(source_path), str(output_path), is_mask(relative_path)))
    return skipped_count


# ================== Main ==================
def main():
    """Mirror every source folder under the output root with resized images."""
    parser = argparse.ArgumentParser(description=f"Resize dataset images to {TARGET_SIZE}x{TARGET_SIZE} PNG.")
    parser.add_argument("sources", nargs="+", type=Path, help="folders to resize, e.g. data/pixiv data2")
    parser.add_argument("--output-root", type=Path, required=True, help="e.g. data512")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    source_roots = []
    for source in args.sources:
        source_root = source.resolve()
        if not source_root.is_dir():
            raise SystemExit(f"Source folder not found: {source_root}")
        if source_root == output_root or output_root in source_root.parents or source_root in output_root.parents:
            raise SystemExit(f"Source {source_root} and output {output_root} must not contain each other")
        source_roots.append(source_root)

    # Plan everything first, so name collisions fail before any work is done
    image_tasks = []
    other_files = []
    used_outputs = {}
    skipped_count = 0
    for source_root in source_roots:
        skipped_count = skipped_count + plan_folder(source_root, output_root, image_tasks, other_files, used_outputs)
    print(f"{len(image_tasks)} images to resize, {skipped_count} already done, "
          f"{len(other_files)} other files, output root {output_root}")

    # Create every output folder up front, so workers only write files
    output_folders = set()
    for task in image_tasks:
        output_folders.add(Path(task[1]).parent)
    for source_path, output_path in other_files:
        output_folders.add(output_path.parent)
    for folder in output_folders:
        folder.mkdir(parents=True, exist_ok=True)

    # Non-image files are small: copy them every run, so edits to the source jsons carry over
    for source_path, output_path in other_files:
        if source_path.suffix.lower() in JSON_SUFFIXES:
            copy_json(source_path, output_path)
        else:
            shutil.copyfile(source_path, output_path)
    print(f"Copied {len(other_files)} non-image files")

    start_time = time.time()
    done_count = 0
    with ProcessPoolExecutor(max_workers=WORKER_COUNT) as executor:
        for _ in executor.map(resize_image, image_tasks, chunksize=CHUNK_SIZE):
            done_count = done_count + 1
            if done_count % LOG_EVERY == 0 or done_count == len(image_tasks):
                elapsed = time.time() - start_time
                print(f"Resized {done_count}/{len(image_tasks)} images, {elapsed / 60:.1f} min")

    print(f"Done. {TARGET_SIZE}x{TARGET_SIZE} PNGs in {output_root}")


if __name__ == "__main__":
    main()
