"""Step 4: score every generated image with ImageReward (quality / prompt alignment).

Input : manifests/generate_<MODEL>.jsonl
Output: manifests/score.jsonl  {file, sample_id, model, task, score}

Nothing is deleted here. step5 drops images below config.SCORE_THRESHOLD; leave it None on
the first run, look at the printed score summary, then choose a threshold.

Usage (from the project root, GPU recommended):
    python data_pipeline/generate/step4_score.py
"""
from config import MANIFEST_DIR, SCORER_MODEL_ID
from manifest import append_record, load_image, read_manifest

STEP_NAME = "score"


# ================== Scorer ==================
def load_scorer():
    """Load ImageReward (pip install image-reward)."""
    import ImageReward as reward_module

    from gpu import get_device

    print(f"Loading {SCORER_MODEL_ID} ...")
    return reward_module.load(SCORER_MODEL_ID, device=get_device())


def score_image(scorer, prompt, image):
    """Return the ImageReward score (float) of one PIL image for its prompt."""
    return scorer.score(prompt, image)


# ================== Main ==================
def read_generated_records():
    """Return the records of every generate_<MODEL>.jsonl manifest."""
    records = []
    for path in sorted(MANIFEST_DIR.glob("generate_*.jsonl")):
        records.extend(read_manifest(path.stem))
    return records


def print_summary(score_records):
    """Print min / median / max score per model and task, to help choose SCORE_THRESHOLD."""
    scores_by_group = {}
    for record in score_records:
        group = f"{record['model']} {record['task']}"
        if group not in scores_by_group:
            scores_by_group[group] = []
        scores_by_group[group].append(record["score"])

    for group in sorted(scores_by_group):
        scores = sorted(scores_by_group[group])
        median = scores[len(scores) // 2]
        print(f"{group:14s} n={len(scores):4d}  min={scores[0]:.3f}  median={median:.3f}  max={scores[-1]:.3f}")


def main():
    """Score every generated image that has no score yet."""
    generated = read_generated_records()
    scored_files = set()
    for record in read_manifest(STEP_NAME):
        scored_files.add(record["file"])

    todo = []
    for record in generated:
        if record["file"] not in scored_files:
            todo.append(record)
    print(f"{len(generated)} generated images, {len(scored_files)} scored, {len(todo)} to do")

    if len(todo) > 0:
        scorer = load_scorer()
        for index, record in enumerate(todo, start=1):
            score = score_image(scorer, record["prompt"], load_image(record["file"]))
            score_record = {
                "file": record["file"],
                "sample_id": record["sample_id"],
                "model": record["model"],
                "task": record["task"],
                "score": round(float(score), 4),
            }
            append_record(STEP_NAME, score_record)
            print(f"[{index}/{len(todo)}] {record['file']}: {score:.3f}")

    print_summary(read_manifest(STEP_NAME))


if __name__ == "__main__":
    main()
