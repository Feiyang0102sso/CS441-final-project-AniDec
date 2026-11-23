"""Step 1: caption every prepared image and list its main objects with a VLM (InternVL3).

Input : manifests/prepare.jsonl
Output: manifests/caption.jsonl  {sample_id, caption, objects}

The caption drives text-to-image; the objects drive Grounding DINO in step 2 and the
inpainting prompt in step 3.

Usage (from the project root, GPU recommended):
    python data_pipeline/generate/step1_caption.py
"""
from config import CAPTION_MAX_WORDS, CAPTION_MODEL_ID, CAPTION_PROMPT, MAX_OBJECTS, OBJECT_PROMPT
from manifest import append_record, load_image, read_manifest, read_manifest_by_sample

STEP_NAME = "caption"
INPUT_STEP = "prepare"


MAX_NEW_TOKENS = 96  # enough for a 40-word caption


# ================== Model ==================
def load_caption_model():
    """Load InternVL3 (native transformers "-hf" checkpoint) and its processor."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from gpu import get_bf16_dtype, get_device

    print(f"Loading {CAPTION_MODEL_ID} ...")
    processor = AutoProcessor.from_pretrained(CAPTION_MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(CAPTION_MODEL_ID, dtype=get_bf16_dtype())
    model = model.to(get_device()).eval()
    return {"model": model, "processor": processor, "torch": torch}


def ask_model(model_bundle, image, question):
    """Ask the VLM one question about a PIL image and return its text answer (greedy decoding)."""
    model = model_bundle["model"]
    processor = model_bundle["processor"]
    torch = model_bundle["torch"]

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question},
        ],
    }]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    ).to(model.device, dtype=model.dtype)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

    # Decode only the newly generated tokens, not the echoed prompt
    prompt_length = inputs["input_ids"].shape[1]
    return processor.decode(output_ids[0, prompt_length:], skip_special_tokens=True)


# ================== Text post-processing ==================
def clean_caption(raw_caption):
    """Keep the first line and at most CAPTION_MAX_WORDS words."""
    first_line = raw_caption.strip().splitlines()[0]
    words = first_line.split()
    if len(words) > CAPTION_MAX_WORDS:
        words = words[:CAPTION_MAX_WORDS]
    return " ".join(words).strip()


def parse_objects(raw_objects):
    """Turn "Anime girl, Cat , cat, flower." into ["anime girl", "cat", "flower"] (lower-case, unique)."""
    objects = []
    for piece in raw_objects.replace("\n", ",").split(","):
        word = piece.strip().strip(".").lower()
        if word == "" or word in objects:
            continue
        objects.append(word)
        if len(objects) >= MAX_OBJECTS:
            break
    return objects


def main():
    """Caption every prepared image that has no caption yet."""
    samples = read_manifest(INPUT_STEP)
    done = read_manifest_by_sample(STEP_NAME)
    todo = []
    for sample in samples:
        if sample["sample_id"] not in done:
            todo.append(sample)
    print(f"{len(samples)} prepared images, {len(done)} captioned, {len(todo)} to do")
    if len(todo) == 0:
        return

    model_bundle = load_caption_model()
    for index, sample in enumerate(todo, start=1):
        image = load_image(sample["file"])
        caption = clean_caption(ask_model(model_bundle, image, CAPTION_PROMPT))
        objects = parse_objects(ask_model(model_bundle, image, OBJECT_PROMPT))

        record = {"sample_id": sample["sample_id"], "caption": caption, "objects": objects}
        append_record(STEP_NAME, record)
        print(f"[{index}/{len(todo)}] {sample['sample_id']}: {objects} | {caption}")


if __name__ == "__main__":
    main()
