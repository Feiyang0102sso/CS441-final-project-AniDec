"""Step 4: score every generated image with PickScore (human-preference quality / prompt alignment).

Input : manifests/generate_<MODEL>.jsonl, manifests/prepare.jsonl
Output: manifests/score.jsonl  {file, sample_id, model, task, score[, real_score]}

PickScore is only meaningful when images are compared under the same prompt, so:
    - text-to-image: the score itself is stored (step5 drops it below config.T2I_MIN_SCORE);
    - inpainting: the real image is also scored with the SAME prompt and stored as real_score
      (step5 drops it if score < real_score - config.INPAINT_MAX_DROP).
Nothing is deleted here; the printed summary helps tune the two values in config.py.

Usage (from the project root, GPU recommended):
    python data_pipeline/generate/step4_score.py
"""
from config import MANIFEST_DIR, SCORER_MODEL_ID, SCORER_PROCESSOR_ID
from manifest import append_record, load_image, read_manifest, read_manifest_by_sample

STEP_NAME = "score"
CLIP_MAX_TOKENS = 77  # CLIP text encoder limit; longer prompts are truncated


# ================== Scorer ==================
def load_scorer():
    """Load PickScore (a CLIP model) and the CLIP-H processor it was trained with."""
    import torch
    from transformers import AutoModel, AutoProcessor

    from gpu import get_device

    device = get_device()
    print(f"Loading {SCORER_MODEL_ID} on {device} ...")
    scorer = {
        "torch": torch,
        "device": device,
        "processor": AutoProcessor.from_pretrained(SCORER_PROCESSOR_ID),
        "model": AutoModel.from_pretrained(SCORER_MODEL_ID).to(device).eval(),
    }
    return scorer


def score_image(scorer, prompt, image):
    """Return the PickScore of one PIL image for its prompt (scaled cosine similarity, ~15-25)."""
    torch = scorer["torch"]
    processor = scorer["processor"]
    model = scorer["model"]

    inputs = processor(text=[prompt], images=image, padding=True, truncation=True,
                       max_length=CLIP_MAX_TOKENS, return_tensors="pt").to(scorer["device"])
    with torch.no_grad():
        outputs = model(**inputs)

    # CLIP's logits_per_image = logit_scale * cosine(image, text), which is exactly the PickScore
    return float(outputs.logits_per_image[0, 0])


# ================== Main ==================
def read_generated_records():
    """Return the records of every generate_<MODEL>.jsonl manifest."""
    records = []
    for path in sorted(MANIFEST_DIR.glob("generate_*.jsonl")):
        records.extend(read_manifest(path.stem))
    return records


def is_complete(score_record):
    """A score record is complete once an inpainting result also has its real image's score."""
    if score_record["task"] == "inpaint" and "real_score" not in score_record:
        return False
    return True


def print_summary(score_records):
    """Print per model/task score statistics (inpainting: score minus its real image's score)."""
    latest_by_file = {}
    for record in score_records:
        latest_by_file[record["file"]] = record

    values_by_group = {}
    for record in latest_by_file.values():
        group = f"{record['model']} {record['task']}"
        value = record["score"]
        if record["task"] == "inpaint" and "real_score" in record:
            group = group + " (vs real)"
            value = record["score"] - record["real_score"]
        if group not in values_by_group:
            values_by_group[group] = []
        values_by_group[group].append(value)

    for group in sorted(values_by_group):
        values = sorted(values_by_group[group])
        median = values[len(values) // 2]
        print(f"{group:24s} n={len(values):4d}  min={values[0]:+.3f}  median={median:+.3f}  max={values[-1]:+.3f}")


def main():
    """Score every generated image (and, for inpainting, its real image) that is not scored yet."""
    generated = read_generated_records()
    complete_files = set()
    for record in read_manifest(STEP_NAME):
        if is_complete(record):
            complete_files.add(record["file"])

    todo = []
    for record in generated:
        if record["file"] not in complete_files:
            todo.append(record)
    print(f"{len(generated)} generated images, {len(complete_files)} scored, {len(todo)} to do")

    if len(todo) > 0:
        prepared = read_manifest_by_sample("prepare")
        scorer = load_scorer()
        for index, record in enumerate(todo, start=1):
            score = score_image(scorer, record["prompt"], load_image(record["file"]))
            score_record = {
                "file": record["file"],
                "sample_id": record["sample_id"],
                "model": record["model"],
                "task": record["task"],
                "score": round(score, 4),
            }
            message = f"[{index}/{len(todo)}] {record['file']}: {score:.3f}"

            if record["task"] == "inpaint":
                real_file = prepared[record["sample_id"]]["file"]
                real_score = score_image(scorer, record["prompt"], load_image(real_file))
                score_record["real_score"] = round(real_score, 4)
                message = message + f" (real {real_score:.3f}, diff {score - real_score:+.3f})"

            append_record(STEP_NAME, score_record)
            print(message)

    print_summary(read_manifest(STEP_NAME))


if __name__ == "__main__":
    main()
