"""Step 5: assemble the test set as a JSON list that src.datasets.AnimeDataset reads directly.

Input : manifests (prepare, segment, generate_<MODEL>, score)
Output: GEN_ROOT/dataset.json

One record per real image, paths relative to GEN_ROOT:
    {"raw": "real/px1_p0.png", "text": null, "mask": "mask/px1_p0.png",
     "inpaint": ["SD/inpainting/px1_p0.png", ...], "t2i": ["SD/text2image/px1_p0.png", ...]}
Train / test with --raw_img_data_root and --edited_img_data_root both set to GEN_ROOT.
Generated images scoring below config.SCORE_THRESHOLD are left out.

Usage (from the project root, no GPU needed):
    python data_pipeline/generate/step5_build_dataset.py
"""
import json

from config import DATASET_JSON, GEN_ROOT, SCORE_THRESHOLD
from manifest import read_manifest, read_manifest_by_sample
from step4_score import read_generated_records


def load_scores():
    """Return {file: score} for every scored image."""
    scores = {}
    for record in read_manifest("score"):
        scores[record["file"]] = record["score"]
    return scores


def passes_threshold(file, scores):
    """True if no threshold is set, or the image's score reaches it (unscored images are kept)."""
    if SCORE_THRESHOLD is None:
        return True
    if file not in scores:
        print(f"[Warning] {file} has no score yet, kept")
        return True
    return scores[file] >= SCORE_THRESHOLD


def main():
    """Group real, mask and generated images per sample and write DATASET_JSON."""
    prepared = read_manifest("prepare")
    segments = read_manifest_by_sample("segment")
    scores = load_scores()

    files_by_sample = {}
    kept_counts = {}
    dropped_count = 0
    for record in read_generated_records():
        group = f"{record['model']} {record['task']}"
        if not passes_threshold(record["file"], scores):
            dropped_count = dropped_count + 1
            continue
        sample_files = files_by_sample.setdefault(record["sample_id"], {"t2i": [], "inpaint": []})
        sample_files[record["task"]].append(record["file"])
        kept_counts[group] = kept_counts.get(group, 0) + 1

    dataset = []
    for sample in prepared:
        sample_id = sample["sample_id"]
        sample_files = files_by_sample.get(sample_id, {"t2i": [], "inpaint": []})

        mask_path = None
        segment_record = segments.get(sample_id)
        if segment_record is not None:
            mask_path = segment_record["mask"]

        # AnimeDataset expects None (not an empty list) when a sample has no such images
        inpaint_files = None
        if len(sample_files["inpaint"]) > 0 and mask_path is not None:
            inpaint_files = sample_files["inpaint"]
        t2i_files = None
        if len(sample_files["t2i"]) > 0:
            t2i_files = sample_files["t2i"]

        dataset.append({
            "raw": sample["file"],
            "text": None,
            "mask": mask_path,
            "inpaint": inpaint_files,
            "t2i": t2i_files,
        })

    DATASET_JSON.parent.mkdir(parents=True, exist_ok=True)
    DATASET_JSON.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Real images: {len(dataset)}")
    for group in sorted(kept_counts):
        print(f"  {group:14s} kept {kept_counts[group]}")
    print(f"Dropped by score threshold ({SCORE_THRESHOLD}): {dropped_count}")
    print(f"Saved {DATASET_JSON}  (use {GEN_ROOT} as both raw and edited data root)")


if __name__ == "__main__":
    main()
