"""Step 0: pick real images and save resized RGB copies as the pipeline's inputs.

Input : REAL_SOURCE_DIR (human-drawn Pixiv works)
Output: GEN_ROOT/real/<sample_id>.png, manifests/prepare.jsonl

Usage (from the project root):
    python data_pipeline/generate/step0_prepare.py
    python data_pipeline/generate/step0_prepare.py --num-samples 3   # local dry run
    python data_pipeline/generate/step0_prepare.py --source-dir path/to/images
"""
import argparse
import random
from pathlib import Path

from PIL import Image

from config import MAX_SIDE, NUM_SAMPLES, RANDOM_SEED, REAL_DIR, REAL_SOURCE_DIR
from manifest import append_record, read_manifest_by_sample, save_image

STEP_NAME = "prepare"
IMAGE_SUFFIXES = [".jpg", ".jpeg", ".png", ".webp"]


def list_source_images(source_dir):
    """Return all image paths in source_dir, sorted so the random pick is reproducible."""
    image_paths = []
    for path in source_dir.iterdir():
        if path.suffix.lower() in IMAGE_SUFFIXES:
            image_paths.append(path)
    image_paths.sort()
    return image_paths


def resize_long_side(image, max_side):
    """Shrink an image so its longer side is at most max_side (never enlarge)."""
    width, height = image.size
    long_side = max(width, height)
    if long_side <= max_side:
        return image
    scale = max_side / long_side
    new_size = (round(width * scale), round(height * scale))
    return image.resize(new_size, Image.LANCZOS)


def main():
    """Pick NUM_SAMPLES source images (or all), resize them and record them."""
    parser = argparse.ArgumentParser(description="Prepare real images for the generation pipeline.")
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES,
                        help="number of real images to use (default: config.NUM_SAMPLES, None = all)")
    parser.add_argument("--source-dir", type=Path, default=REAL_SOURCE_DIR,
                        help="folder of real images (default: config.REAL_SOURCE_DIR)")
    args = parser.parse_args()

    source_paths = list_source_images(args.source_dir)
    random.Random(RANDOM_SEED).shuffle(source_paths)
    if args.num_samples is not None:
        source_paths = source_paths[:args.num_samples]

    done = read_manifest_by_sample(STEP_NAME)
    print(f"{len(source_paths)} source images selected, {len(done)} already prepared")

    prepared_count = 0
    for source_path in source_paths:
        sample_id = f"px{source_path.stem}"  # e.g. px124058093_p0
        if sample_id in done:
            continue

        image = Image.open(source_path).convert("RGB")
        image = resize_long_side(image, MAX_SIDE)
        relative_path = f"{REAL_DIR.name}/{sample_id}.png"
        save_image(image, relative_path)

        width, height = image.size
        record = {
            "sample_id": sample_id,
            "file": relative_path,
            "width": width,
            "height": height,
            "source_file": source_path.name,
        }
        append_record(STEP_NAME, record)
        prepared_count = prepared_count + 1

    print(f"Prepared {prepared_count} new images into {REAL_DIR}")


if __name__ == "__main__":
    main()
