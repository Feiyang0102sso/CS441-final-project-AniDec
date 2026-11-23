"""Small helpers for the per-step .jsonl manifests and image I/O.

Every step appends one JSON line per finished item, so a crashed or time-limited run
simply resumes: items already in the manifest are skipped.
"""
import json
import zlib

from PIL import Image

from config import GEN_ROOT, MANIFEST_DIR, RANDOM_SEED


def manifest_path(step_name):
    """Return the manifest file of a step, e.g. manifest_path("caption")."""
    return MANIFEST_DIR / f"{step_name}.jsonl"


def read_manifest(step_name):
    """Return every record of a step's manifest, in file order (empty list if missing)."""
    path = manifest_path(step_name)
    records = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as opened_file:
        for line in opened_file:
            records.append(json.loads(line))
    return records


def read_manifest_by_sample(step_name):
    """Return {sample_id: record} for steps that write one record per sample."""
    records_by_sample = {}
    for record in read_manifest(step_name):
        records_by_sample[record["sample_id"]] = record
    return records_by_sample


def append_record(step_name, record):
    """Append one record to a step's manifest."""
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    with manifest_path(step_name).open("a", encoding="utf-8") as opened_file:
        opened_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_image(relative_path):
    """Open an image stored under GEN_ROOT as RGB."""
    return Image.open(GEN_ROOT / relative_path).convert("RGB")


def save_image(image, relative_path):
    """Save an image under GEN_ROOT, creating folders as needed."""
    target = GEN_ROOT / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)


def stable_seed(*parts):
    """Deterministic seed from text parts, e.g. stable_seed(sample_id, "SDXL", "t2i").

    Python's hash() changes between runs, so crc32 is used to keep results reproducible.
    """
    text_parts = []
    for part in parts:
        text_parts.append(str(part))
    text = "|".join(text_parts)
    return (zlib.crc32(text.encode("utf-8")) + RANDOM_SEED) % (2 ** 31)
