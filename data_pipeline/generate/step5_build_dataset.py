"""Step 5: assemble the test set as a JSON list that src.datasets.AnimeDataset reads directly.

Input : manifests (prepare, caption, segment, generate_<MODEL>, score)
Output: GEN_ROOT/dataset.json, GEN_ROOT/image_info/<sample_id>.txt

One record per real image, paths relative to GEN_ROOT (same layout as AnimeDL-2M):
    {"raw": "real/px1_p0.png", "text": "image_info/px1_p0.txt", "mask": "mask/px1_p0.png",
     "inpaint": ["SD/inpainting/px1_p0.png", ...], "t2i": ["SD/text2image/px1_p0.png", ...]}
Each image_info txt holds the JSON list [caption, [object, ...]], indented by 4 spaces,
byte-identical in style to AnimeDL-2M's files.
Train / test with --raw_img_data_root and --edited_img_data_root both set to GEN_ROOT.

Score filter (values in config.py, see step4_score):
    text-to-image: dropped if score < T2I_MIN_SCORE
    inpainting   : dropped if score < real_score - INPAINT_MAX_DROP (worse than its real image)
Unscored images are kept with a warning.

Usage (from the project root, no GPU needed):
    python data_pipeline/generate/step5_build_dataset.py
"""
import json

from config import DATASET_JSON, GEN_ROOT, IMAGE_INFO_DIR, INPAINT_MAX_DROP, T2I_MIN_SCORE
from manifest import read_manifest, read_manifest_by_sample
from step4_score import is_complete, read_generated_records


def write_image_info(caption_record):
    """Write image_info/<sample_id>.txt as [caption, [objects]]; return its path relative to GEN_ROOT."""
    sample_id = caption_record["sample_id"]
    relative_path = f"{IMAGE_INFO_DIR.name}/{sample_id}.txt"
    content = json.dumps([caption_record["caption"], caption_record["objects"]], indent=4, ensure_ascii=False)

    target = GEN_ROOT / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    # write_bytes keeps "\n" line endings on Windows too (AnimeDL-2M files use LF, no trailing newline)
    target.write_bytes(content.encode("utf-8"))
    return relative_path


def load_score_records():
    """Return {file: latest complete score record}."""
    score_records = {}
    for record in read_manifest("score"):
        if is_complete(record):
            score_records[record["file"]] = record
    return score_records


def get_drop_reason(record, score_records):
    """Return why a generated image is filtered out ("low_score" / "worse_than_real"), or None to keep it."""
    score_record = score_records.get(record["file"])
    if score_record is None:
        print(f"[Warning] {record['file']} has no score yet, kept")
        return None

    if record["task"] == "t2i":
        if T2I_MIN_SCORE is not None and score_record["score"] < T2I_MIN_SCORE:
            return "low_score"
        return None

    if INPAINT_MAX_DROP is not None:
        if score_record["score"] < score_record["real_score"] - INPAINT_MAX_DROP:
            return "worse_than_real"
    return None


def main():
    """Group real, mask and generated images per sample and write DATASET_JSON."""
    prepared = read_manifest("prepare")
    captions = read_manifest_by_sample("caption")
    segments = read_manifest_by_sample("segment")
    score_records = load_score_records()

    files_by_sample = {}
    kept_counts = {}
    dropped_counts = {}
    for record in read_generated_records():
        group = f"{record['model']} {record['task']}"
        drop_reason = get_drop_reason(record, score_records)
        if drop_reason is not None:
            dropped_counts[drop_reason] = dropped_counts.get(drop_reason, 0) + 1
            print(f"Dropped ({drop_reason}): {record['file']}")
            continue
        sample_files = files_by_sample.setdefault(record["sample_id"], {"t2i": [], "inpaint": []})
        sample_files[record["task"]].append(record["file"])
        kept_counts[group] = kept_counts.get(group, 0) + 1

    dataset = []
    for sample in prepared:
        sample_id = sample["sample_id"]
        sample_files = files_by_sample.get(sample_id, {"t2i": [], "inpaint": []})

        text_path = None
        caption_record = captions.get(sample_id)
        if caption_record is not None:
            text_path = write_image_info(caption_record)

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
            "text": text_path,
            "mask": mask_path,
            "inpaint": inpaint_files,
            "t2i": t2i_files,
        })

    DATASET_JSON.parent.mkdir(parents=True, exist_ok=True)
    DATASET_JSON.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Real images: {len(dataset)}")
    for group in sorted(kept_counts):
        print(f"  {group:14s} kept {kept_counts[group]}")
    print(f"Dropped: {dropped_counts}  (T2I_MIN_SCORE={T2I_MIN_SCORE}, INPAINT_MAX_DROP={INPAINT_MAX_DROP})")
    print(f"Saved {DATASET_JSON}  (use {GEN_ROOT} as both raw and edited data root)")


if __name__ == "__main__":
    main()
