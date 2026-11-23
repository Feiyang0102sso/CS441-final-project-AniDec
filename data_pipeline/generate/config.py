"""All constants of the test-set generation pipeline (step0 ... step5).

Pipeline overview (one model loaded per step, every step resumable):
    step0_prepare   real images -> resized copies + prepare.jsonl
    step1_caption   InternVL3 -> caption + object words          -> caption.jsonl
    step2_segment   Grounding DINO + SAM2 -> one mask per image  -> segment.jsonl
    step3_generate  SD / SDXL / FLUX: 1 text-to-image + 1 inpainting per image -> generate_<MODEL>.jsonl
    step4_score     ImageReward score of every generated image   -> score.jsonl
    step5_build     AnimeDataset-ready JSON                       -> dataset.json
"""
from pathlib import Path

# ================== Paths ==================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_SOURCE_DIR = PROJECT_ROOT / "data" / "pixiv" / "real"  # human-drawn inputs (scrape_pixiv_real.py)

# Output root. AnimeDataset infers the source label from substrings of the FULL path
# ("FLUX", then "SDXL"/"Pony"/"Illustrious", then "SD"), so no folder above the generator
# folders may contain those strings (e.g. never put this under a folder named "SD_data").
GEN_ROOT = PROJECT_ROOT / "data" / "generated"
REAL_DIR = GEN_ROOT / "real"  # resized real images (also the inputs of generation)
MASK_DIR = GEN_ROOT / "mask"
MANIFEST_DIR = GEN_ROOT / "manifests"
DATASET_JSON = GEN_ROOT / "dataset.json"

# ================== Reproducibility ==================
RANDOM_SEED = 441

# ================== step0: prepare ==================
NUM_SAMPLES = None  # None = use every real image; set a small number (e.g. 3) for a local dry run
MAX_SIDE = 1024  # resize so the longer side is at most this (same as AnimeDL-2M)

# ================== step1: caption ==================
CAPTION_MODEL_ID = "OpenGVLab/InternVL3-2B-hf"
CAPTION_MAX_WORDS = 40  # generators' CLIP text encoders only take 77 tokens
CAPTION_PROMPT = (
    "Describe this anime illustration in one sentence of fewer than 40 words. "
    "Describe only the visible content. Ignore any text, signatures or watermarks."
)
OBJECT_PROMPT = (
    "List the main objects or regions in this image as short English noun phrases "
    "(for example: anime character, dress, cat, background), separated by commas. "
    "At most 5 items. Answer with the list only."
)
MAX_OBJECTS = 5

# ================== step2: segment ==================
DETECTOR_MODEL_ID = "IDEA-Research/grounding-dino-base"
SEGMENTER_MODEL_ID = "facebook/sam2.1-hiera-large"
BOX_THRESHOLD = 0.35  # detection score threshold (transformers argument name: `threshold`)
TEXT_THRESHOLD = 0.25
CLOSING_KERNEL_SIZE = 15  # pixels; morphological closing smooths edges and fills small holes
MERGE_IOU_THRESHOLD = 0.9  # masks of different labels overlapping more than this are merged (paper)
MIN_MASK_AREA = 0.02  # fraction of the image; smaller masks are too small to inpaint meaningfully
MAX_MASK_AREA = 0.60  # larger masks are closer to text-to-image than to local editing
MASK_TYPES = ["single_instance", "multi_instance", "multi_class"]  # one is picked per image

# ================== step3: generate ==================
# Folder names MUST stay "SD", "SDXL", "FLUX": AnimeDataset maps them to source labels.
PROMPT_SUFFIX = "anime style, best quality"
NEGATIVE_PROMPT = "nsfw, realistic, photo, worst quality, low quality"

GENERATORS = {
    "SD": {
        "t2i_model_id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "inpaint_model_id": "stable-diffusion-v1-5/stable-diffusion-inpainting",
        "long_side": 768,  # native 512; 768 keeps anime detail without heavy artifacts
        "size_multiple": 8,
        "steps": [25, 30, 40, 50],
        "guidance": [6.0, 7.0, 7.5, 9.0],
        "schedulers": ["euler_a", "dpmpp_2m", "ddim"],
    },
    "SDXL": {
        "t2i_model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "inpaint_model_id": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        "long_side": 1024,
        "size_multiple": 8,
        "steps": [25, 30, 40],
        "guidance": [5.0, 6.0, 7.0, 8.0],
        "schedulers": ["euler_a", "dpmpp_2m", "ddim"],
    },
    "FLUX": {
        "t2i_model_id": "black-forest-labs/FLUX.1-dev",  # gated: accept the license on Hugging Face
        "inpaint_model_id": "black-forest-labs/FLUX.1-Fill-dev",  # gated as well
        "long_side": 1024,
        "size_multiple": 16,
        "steps": [28, 40, 50],
        "guidance": [3.0, 3.5, 4.0],  # Fill-dev uses much higher guidance, see INPAINT_GUIDANCE_FLUX
        "schedulers": ["default"],  # FLUX ships one flow-matching scheduler
    },
}
INPAINT_GUIDANCE_FLUX = [20.0, 30.0]  # value range shown in the diffusers FluxFill docs
INPAINT_STRENGTH = 0.99  # SD / SDXL inpainting; FluxFill takes no strength
TASKS = ["t2i", "inpaint"]

# ================== step4: score ==================
SCORER_MODEL_ID = "ImageReward-v1.0"
# None = keep everything (first run: look at the score histogram, then pick a threshold)
SCORE_THRESHOLD = None
