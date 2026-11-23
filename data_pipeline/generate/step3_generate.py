"""Step 3: generate fakes with one generator family: 1 text-to-image + 1 inpainting per image.

Input : manifests/caption.jsonl, manifests/segment.jsonl, prepared images and masks
Output: GEN_ROOT/<MODEL>/text2image/<sample_id>.png
        GEN_ROOT/<MODEL>/inpainting/<sample_id>.png   (same size as the real image and its mask)
        manifests/generate_<MODEL>.jsonl  {sample_id, model, task, file, prompt, seed, steps, ...}

Every (sample, model, task) gets its own reproducible random seed / steps / guidance / scheduler,
drawn from the pools in config.GENERATORS, so the test set covers varied settings.
Run once per model; only one pipeline is in GPU memory at a time.

Usage (from the project root, GPU required):
    python data_pipeline/generate/step3_generate.py --model SD
    python data_pipeline/generate/step3_generate.py --model SDXL --task inpaint
"""
import argparse
import random

from PIL import Image

from config import GENERATORS, INPAINT_GUIDANCE_FLUX, INPAINT_STRENGTH, NEGATIVE_PROMPT, PROMPT_SUFFIX, TASKS
from manifest import append_record, load_image, read_manifest, read_manifest_by_sample, save_image, stable_seed

TASK_FOLDERS = {"t2i": "text2image", "inpaint": "inpainting"}  # names used by AnimeDataset's docstring


# ================== Pipelines ==================
def load_pipeline(model_name, task):
    """Load the diffusers pipeline of one generator and task onto the GPU (fp16 weights)."""
    import diffusers

    from gpu import get_device, get_half_dtype

    if model_name == "FLUX":
        raise NotImplementedError("FLUX is not wired up yet (needs a larger GPU slice); run SD / SDXL first.")

    pipeline_classes = {
        ("SD", "t2i"): diffusers.StableDiffusionPipeline,
        ("SD", "inpaint"): diffusers.StableDiffusionInpaintPipeline,
        ("SDXL", "t2i"): diffusers.StableDiffusionXLPipeline,
        ("SDXL", "inpaint"): diffusers.AutoPipelineForInpainting,
    }
    model_id = GENERATORS[model_name][f"{task}_model_id"]
    print(f"Loading {model_name} {task}: {model_id} ...")

    load_kwargs = {"dtype": get_half_dtype(), "variant": "fp16", "use_safetensors": True}
    if model_name == "SD":
        # SD 1.5's safety checker often blanks harmless anime images to black; inputs are already SFW
        load_kwargs["safety_checker"] = None
        load_kwargs["requires_safety_checker"] = False

    pipeline = pipeline_classes[(model_name, task)].from_pretrained(model_id, **load_kwargs)
    pipeline = pipeline.to(get_device())
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def set_scheduler(pipeline, scheduler_name):
    """Swap the pipeline's scheduler ("euler_a", "dpmpp_2m", "ddim"; "default" keeps the original)."""
    import diffusers

    scheduler_classes = {
        "euler_a": diffusers.EulerAncestralDiscreteScheduler,
        "dpmpp_2m": diffusers.DPMSolverMultistepScheduler,
        "ddim": diffusers.DDIMScheduler,
    }
    if scheduler_name == "default":
        return
    pipeline.scheduler = scheduler_classes[scheduler_name].from_config(pipeline.scheduler.config)


def run_text_to_image(pipeline, model_name, prompt, params, size):
    """Generate one image of `size` (width, height) and return it as a PIL image."""
    from gpu import make_generator

    width, height = size
    result = pipeline(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=params["steps"],
        guidance_scale=params["guidance"],
        width=width,
        height=height,
        generator=make_generator(params["seed"]),
    )
    return result.images[0]


def run_inpainting(pipeline, model_name, prompt, image, mask, params):
    """Repaint the white area of `mask` in `image` (both already at generation size); return PIL."""
    from gpu import make_generator

    width, height = image.size
    result = pipeline(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        image=image,
        mask_image=mask,
        width=width,
        height=height,
        strength=INPAINT_STRENGTH,
        num_inference_steps=params["steps"],
        guidance_scale=params["guidance"],
        generator=make_generator(params["seed"]),
    )
    return result.images[0]


# ================== Settings ==================
def get_generation_size(width, height, long_side, multiple):
    """Keep the real image's aspect ratio, scale the longer side to long_side, round to `multiple`."""
    scale = long_side / max(width, height)
    new_width = max(multiple, round(width * scale / multiple) * multiple)
    new_height = max(multiple, round(height * scale / multiple) * multiple)
    return new_width, new_height


def sample_params(sample_id, model_name, task):
    """Draw a reproducible seed / steps / guidance / scheduler for one generation."""
    generator_config = GENERATORS[model_name]
    seed = stable_seed(sample_id, model_name, task)
    rng = random.Random(seed)

    guidance_pool = generator_config["guidance"]
    if model_name == "FLUX" and task == "inpaint":
        guidance_pool = INPAINT_GUIDANCE_FLUX

    params = {
        "seed": seed,
        "steps": rng.choice(generator_config["steps"]),
        "guidance": rng.choice(guidance_pool),
        "scheduler": rng.choice(generator_config["schedulers"]),
    }
    return params


def build_prompt(caption_record, segment_record, task):
    """Text-to-image: caption + style suffix. Inpainting: masked labels + caption + style suffix."""
    caption = caption_record["caption"]
    if task == "t2i":
        return f"{caption}, {PROMPT_SUFFIX}"
    labels = ", ".join(segment_record["labels"])
    return f"{labels}, {caption}, {PROMPT_SUFFIX}"


def get_output_path(model_name, task, sample_id):
    """Relative output path; the top folder is the model name AnimeDataset reads labels from."""
    return f"{model_name}/{TASK_FOLDERS[task]}/{sample_id}.png"


# ================== Main ==================
def list_todo(model_name, task, captions, segments):
    """Return sample ids that still need (model_name, task)."""
    done = set()
    for record in read_manifest(f"generate_{model_name}"):
        if record["task"] == task:
            done.add(record["sample_id"])

    todo = []
    for sample_id in captions:
        if sample_id in done:
            continue
        if task == "inpaint":
            # Inpainting needs a mask; samples without one only get text-to-image
            segment_record = segments.get(sample_id)
            if segment_record is None or segment_record["mask"] is None:
                continue
        todo.append(sample_id)
    return todo


def generate_task(model_name, task, captions, segments, prepared):
    """Run one task of one generator over every sample that still needs it."""
    todo = list_todo(model_name, task, captions, segments)
    print(f"{model_name} {task}: {len(todo)} images to generate")
    if len(todo) == 0:
        return

    generator_config = GENERATORS[model_name]
    pipeline = load_pipeline(model_name, task)
    for index, sample_id in enumerate(todo, start=1):
        sample = prepared[sample_id]
        params = sample_params(sample_id, model_name, task)
        prompt = build_prompt(captions[sample_id], segments.get(sample_id), task)
        size = get_generation_size(sample["width"], sample["height"],
                                   generator_config["long_side"], generator_config["size_multiple"])
        set_scheduler(pipeline, params["scheduler"])

        if task == "t2i":
            result = run_text_to_image(pipeline, model_name, prompt, params, size)
        else:
            image = load_image(sample["file"]).resize(size, Image.LANCZOS)
            mask = load_image(segments[sample_id]["mask"]).convert("L").resize(size, Image.NEAREST)
            result = run_inpainting(pipeline, model_name, prompt, image, mask, params)
            # Back to the real image's size, so the image matches its mask (AnimeDataset asserts this)
            result = result.resize((sample["width"], sample["height"]), Image.LANCZOS)

        output_path = get_output_path(model_name, task, sample_id)
        save_image(result, output_path)

        record = {
            "sample_id": sample_id,
            "model": model_name,
            "task": task,
            "file": output_path,
            "prompt": prompt,
            "negative_prompt": NEGATIVE_PROMPT,
            "generation_size": list(size),
        }
        record.update(params)
        append_record(f"generate_{model_name}", record)
        print(f"[{index}/{len(todo)}] {output_path} steps={params['steps']} cfg={params['guidance']} "
              f"{params['scheduler']}")

    # Free the GPU before the next task's pipeline is loaded
    del pipeline
    from gpu import free_gpu_memory
    free_gpu_memory()


def main():
    """Parse --model / --task and generate."""
    model_names = list(GENERATORS.keys())
    parser = argparse.ArgumentParser(description="Generate fake images with one generator family.")
    parser.add_argument("--model", required=True, choices=model_names)
    parser.add_argument("--task", default="all", choices=TASKS + ["all"])
    args = parser.parse_args()

    tasks = TASKS
    if args.task != "all":
        tasks = [args.task]

    captions = read_manifest_by_sample("caption")
    segments = read_manifest_by_sample("segment")
    prepared = read_manifest_by_sample("prepare")
    for task in tasks:
        generate_task(args.model, task, captions, segments, prepared)


if __name__ == "__main__":
    main()
