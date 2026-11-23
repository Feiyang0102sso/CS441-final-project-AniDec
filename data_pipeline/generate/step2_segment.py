"""Step 2: build one inpainting mask per image with Grounding DINO (boxes) + SAM2 (masks).

Input : manifests/caption.jsonl (object words), prepared images
Output: GEN_ROOT/mask/<sample_id>.png (white = region to inpaint), manifests/segment.jsonl

Mask post-processing follows AnimeDL-2M:
    1. one mask per detected instance, smoothed by morphological closing;
    2. instances whose masks overlap with IoU > MERGE_IOU_THRESHOLD are the same object
       (e.g. "girl" and "character"): the less confident one is dropped, its label kept as alias;
    3. candidates of three types:
         single_instance  one detected instance
         multi_instance   all instances of one label (needs >= 2 instances)
         multi_class      union of two different label groups (e.g. "girl" + "fox")
    4. candidates outside [MIN_MASK_AREA, MAX_MASK_AREA] of the image are dropped;
    5. a mask type is picked at random, then a candidate of that type.

Usage (from the project root, GPU recommended):
    python data_pipeline/generate/step2_segment.py
"""
import random

import cv2
import numpy as np
from PIL import Image

from config import (
    BOX_THRESHOLD,
    CLOSING_KERNEL_SIZE,
    DETECTOR_MODEL_ID,
    MASK_DIR,
    MASK_TYPES,
    MAX_MASK_AREA,
    MERGE_IOU_THRESHOLD,
    MIN_MASK_AREA,
    SEGMENTER_MODEL_ID,
    TEXT_THRESHOLD,
)
from manifest import append_record, load_image, read_manifest_by_sample, save_image, stable_seed

STEP_NAME = "segment"


# ================== Models ==================
def load_segment_models():
    """Load Grounding DINO (text -> boxes) and SAM2 (box -> mask) with their processors."""
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

    from gpu import get_device

    device = get_device()
    print(f"Loading {DETECTOR_MODEL_ID} and {SEGMENTER_MODEL_ID} on {device} ...")
    models = {
        "torch": torch,
        "device": device,
        "detector_processor": AutoProcessor.from_pretrained(DETECTOR_MODEL_ID),
        "detector": AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR_MODEL_ID).to(device).eval(),
        "segmenter_processor": Sam2Processor.from_pretrained(SEGMENTER_MODEL_ID),
        "segmenter": Sam2Model.from_pretrained(SEGMENTER_MODEL_ID).to(device).eval(),
    }
    return models


def detect_objects(models, image, labels):
    """Detect every object phrase in a PIL image with Grounding DINO.

    Returns:
        list[dict]: {"label": str, "box": [x0, y0, x1, y1] in pixels, "score": float}
    """
    torch = models["torch"]
    processor = models["detector_processor"]
    inputs = processor(images=image, text=[labels], return_tensors="pt").to(models["device"])
    with torch.no_grad():
        outputs = models["detector"](**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        target_sizes=[image.size[::-1]],
    )[0]

    detections = []
    for box, score, label in zip(results["boxes"], results["scores"], results["text_labels"]):
        # An empty label means no input phrase matched the box well enough
        if label.strip() == "":
            continue
        detections.append({"label": label.strip(), "box": box.tolist(), "score": float(score)})
    return detections


def segment_boxes(models, image, boxes):
    """Return one boolean HxW numpy mask per box (same order as boxes) with SAM2."""
    torch = models["torch"]
    processor = models["segmenter_processor"]
    inputs = processor(images=image, input_boxes=[boxes], return_tensors="pt").to(models["device"])
    with torch.no_grad():
        outputs = models["segmenter"](**inputs, multimask_output=False)

    # Shape: (num_boxes, 1, H, W) in the original image size, already binarized
    masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
    boolean_masks = []
    for box_index in range(len(boxes)):
        boolean_masks.append(masks[box_index, 0].numpy().astype(bool))
    return boolean_masks


# ================== Mask post-processing ==================
def get_detection_score(detection):
    """Sort key: detection confidence."""
    return detection["score"]


def close_mask(mask):
    """Morphological closing: smooth the edges and fill small holes of a boolean mask."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSING_KERNEL_SIZE, CLOSING_KERNEL_SIZE))
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return closed > 0


def mask_iou(mask_a, mask_b):
    """Intersection over union of two boolean masks."""
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    intersection = np.logical_and(mask_a, mask_b).sum()
    return float(intersection) / float(union)


def drop_duplicate_instances(instances):
    """Drop instances whose mask matches an earlier one (IoU > MERGE_IOU_THRESHOLD).

    Different words often hit the same object (e.g. "girl" and "character"). The comparison is
    per instance, not per label union, so one label's several instances cannot hide a duplicate.
    Pass instances sorted by detection score (best first); a dropped label becomes an alias.

    Returns:
        list[dict]: {"label": str, "aliases": [str, ...], "mask": bool array}
    """
    kept = []
    for instance in instances:
        duplicate_of = None
        for kept_instance in kept:
            if mask_iou(kept_instance["mask"], instance["mask"]) > MERGE_IOU_THRESHOLD:
                duplicate_of = kept_instance
                break
        if duplicate_of is None:
            kept.append({"label": instance["label"], "aliases": [], "mask": instance["mask"]})
        elif instance["label"] != duplicate_of["label"] and instance["label"] not in duplicate_of["aliases"]:
            duplicate_of["aliases"].append(instance["label"])
    return kept


def group_instances(instances):
    """Remove duplicate instances, then group the rest by label.

    Args:
        instances (list[dict]): {"label": str, "mask": bool array}, best detection first

    Returns:
        list[dict]: {"labels": [str, ...], "masks": [bool array, ...], "union": bool array}
    """
    groups = []
    for instance in drop_duplicate_instances(instances):
        target_group = None
        for group in groups:
            if group["labels"][0] == instance["label"]:
                target_group = group
                break
        if target_group is None:
            target_group = {"labels": [instance["label"]], "masks": [], "union": np.zeros_like(instance["mask"])}
            groups.append(target_group)
        for alias in instance["aliases"]:
            if alias not in target_group["labels"]:
                target_group["labels"].append(alias)
        target_group["masks"].append(instance["mask"])
        target_group["union"] = np.logical_or(target_group["union"], instance["mask"])
    return groups


def build_candidates(groups):
    """Return every mask candidate as {"type", "labels", "mask"} (masks already closed)."""
    candidates = []
    for group in groups:
        for instance_mask in group["masks"]:
            candidates.append({"type": "single_instance", "labels": group["labels"], "mask": instance_mask})
        if len(group["masks"]) >= 2:
            candidates.append({"type": "multi_instance", "labels": group["labels"], "mask": group["union"]})

    for first_index in range(len(groups)):
        for second_index in range(first_index + 1, len(groups)):
            first = groups[first_index]
            second = groups[second_index]
            union = np.logical_or(first["union"], second["union"])
            candidates.append({"type": "multi_class", "labels": first["labels"] + second["labels"], "mask": union})

    for candidate in candidates:
        candidate["mask"] = close_mask(candidate["mask"])
    return candidates


def filter_by_area(candidates):
    """Keep candidates whose area ratio lies in [MIN_MASK_AREA, MAX_MASK_AREA]; add "area"."""
    kept = []
    for candidate in candidates:
        area_ratio = float(candidate["mask"].mean())
        if MIN_MASK_AREA <= area_ratio <= MAX_MASK_AREA:
            candidate["area"] = area_ratio
            kept.append(candidate)
    return kept


def choose_candidate(candidates, rng):
    """Pick a mask type uniformly among the available ones, then a candidate of that type."""
    available_types = []
    for mask_type in MASK_TYPES:
        for candidate in candidates:
            if candidate["type"] == mask_type:
                available_types.append(mask_type)
                break
    chosen_type = rng.choice(available_types)

    same_type = []
    for candidate in candidates:
        if candidate["type"] == chosen_type:
            same_type.append(candidate)
    return rng.choice(same_type)


def main():
    """Build and save one mask for every captioned image that has no mask record yet."""
    captions = read_manifest_by_sample("caption")
    done = read_manifest_by_sample(STEP_NAME)
    todo = []
    for sample_id in captions:
        if sample_id not in done:
            todo.append(sample_id)
    print(f"{len(captions)} captioned images, {len(done)} segmented, {len(todo)} to do")
    if len(todo) == 0:
        return

    prepared = read_manifest_by_sample("prepare")
    models = load_segment_models()
    for index, sample_id in enumerate(todo, start=1):
        objects = captions[sample_id]["objects"]
        image = load_image(prepared[sample_id]["file"])

        candidates = []
        if len(objects) > 0:
            detections = detect_objects(models, image, objects)
            # Best detections first, so duplicates keep the most confident label
            detections.sort(key=get_detection_score, reverse=True)
            boxes = []
            for detection in detections:
                boxes.append(detection["box"])
            instances = []
            if len(boxes) > 0:
                masks = segment_boxes(models, image, boxes)
                for detection, mask in zip(detections, masks):
                    instances.append({"label": detection["label"], "mask": mask})
            candidates = filter_by_area(build_candidates(group_instances(instances)))

        # A sample without a usable mask is recorded too, so it is not retried every run
        if len(candidates) == 0:
            append_record(STEP_NAME, {"sample_id": sample_id, "mask": None})
            print(f"[{index}/{len(todo)}] {sample_id}: no usable mask")
            continue

        rng = random.Random(stable_seed(sample_id, "mask"))
        chosen = choose_candidate(candidates, rng)
        mask_path = f"{MASK_DIR.name}/{sample_id}.png"
        # A 2-D uint8 array becomes a single-channel ("L") image: 255 = inpaint, 0 = keep
        save_image(Image.fromarray(chosen["mask"].astype(np.uint8) * 255), mask_path)

        record = {
            "sample_id": sample_id,
            "mask": mask_path,
            "mask_type": chosen["type"],
            "labels": chosen["labels"],
            "area": round(chosen["area"], 4),
        }
        append_record(STEP_NAME, record)
        print(f"[{index}/{len(todo)}] {sample_id}: {chosen['type']} {chosen['labels']} area={chosen['area']:.2f}")


if __name__ == "__main__":
    main()
