"""AniDet demo: is this anime image AI-generated, which regions, and by which model?

Upload an image (or click an example) and press Detect:
    - verdict: Real / AI with the image-level probability
    - source: Real / FLUX / SDXL / SD probabilities
    - heatmap: pixels above the pixel threshold, overlaid on the image
    - click the heatmap to read the tampering probability at that pixel

Run from the project root (uses the local GPU when torch sees one):
    .venv\\Scripts\\python.exe app.py
then open the URL it prints (http://127.0.0.1:7860, or the next free port if 7860 is taken)
"""
import logging
import os
import sys
import time
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)  # timm / torch import-time notices
# No usage telemetry to gradio / huggingface servers; must be set before gradio is imported
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import cv2
import gradio as gr
import numpy as np
import torch

from src.models import AniDet
from src.transforms import get_albu_transforms

# ================== Constants ==================
CHECKPOINT_PATH = PROJECT_ROOT / "ckpts" / "best" / "anidet_best.pth"
IMAGE_SIZE = 512                 # the model sees a 512 x 512 resize, as in training
IMAGE_THRESHOLD = 0.5            # AI probability above this = "AI-generated"
DEFAULT_PIXEL_THRESHOLD = 0.5    # tampering probability above this is highlighted
OVERLAY_ALPHA = 0.45             # heatmap opacity on highlighted pixels
WHOLE_IMAGE_AREA = 0.9           # highlighted area above this = whole image generated
SOURCE_NAMES = ["Real", "FLUX", "SDXL", "SD"]  # source head classes 0..3
# None = gradio picks the first free port from 7860 up (7860-7959), so a second copy still starts
SERVER_PORT = None
EXAMPLE_IMAGES = [
    "data512/test/real/1018050.png",
    "data512/test/inpainting/1018050/SDXL_inpainting_1018050_white bandages.png",
    "data512/test/inpainting/1029050/SD_inpainting_1029050_background.png",
    "data512/test/inpainting/7147050/FLUX1_inpainting_7147050_bow.png",
    "data512/test/text2image/1018050/FLUX1_text2image_1018050.png",
    "data512/test-pixiv/ai/102120573_p0.png",
]
PROBE_HINT = "Click the heatmap to read the tampering probability at that pixel."

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
logging.getLogger("httpx").setLevel(logging.WARNING)  # hide gradio's per-request lines
logger = logging.getLogger("app")


# ================== Model ==================
def pick_device():
    """CUDA if this torch build sees a GPU, else CPU."""
    if torch.cuda.is_available():
        logger.info(f"Device: cuda ({torch.cuda.get_device_name(0)})")
        return torch.device("cuda")
    logger.info("Device: cpu (no CUDA GPU visible to torch)")
    return torch.device("cpu")


def load_model(checkpoint_path, device):
    """AniDet with the checkpoint's weights; the mask refiner is built only if the checkpoint has it."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model"]
    use_mask_refiner = False
    for key in state_dict.keys():
        if key.startswith("mask_refiner."):
            use_mask_refiner = True
            break
    model = AniDet(seg_pretrain_path=None, conv_pretrain_path=None, image_size=IMAGE_SIZE,
                   use_mask_refiner=use_mask_refiner)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    logger.info(f"Loaded {checkpoint_path.name} (epoch {checkpoint.get('epoch')}), mask refiner {use_mask_refiner}")
    return model


DEVICE = pick_device()
MODEL = load_model(CHECKPOINT_PATH, DEVICE)
# Same as the dataset's post transform: resize to 512, ImageNet normalization, to tensor
PREPROCESS = get_albu_transforms("resize", (IMAGE_SIZE, IMAGE_SIZE))


def run_model(image):
    """One forward pass.

    Args:
        image (np.ndarray): H x W x 3 RGB uint8.

    Returns:
        tuple: (AI probability, source probabilities [4], tampering probability map H x W).
    """
    tensor = PREPROCESS(image=image)["image"].unsqueeze(0).to(DEVICE)
    # forward() also computes the training losses, so it needs a mask and a label: zeros are fine
    dummy_mask = torch.zeros((1, 1, IMAGE_SIZE, IMAGE_SIZE), device=DEVICE)
    dummy_label = torch.zeros((1,), device=DEVICE)

    start_time = time.time()
    with torch.no_grad():
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            output = MODEL(tensor, dummy_mask, dummy_label)
    ai_prob = float(output["pred_label_prob"][0].item())
    source_probs = torch.softmax(output["raw_source_logit"][0].float(), dim=0).cpu().numpy()
    mask_prob = output["pred_mask"][0, 0].float().cpu().numpy()
    logger.info(f"Inference {(time.time() - start_time) * 1000:.0f} ms, AI prob {ai_prob:.3f}")

    # Back to the uploaded image's size, so the heatmap is not stretched
    height, width = image.shape[:2]
    mask_prob = cv2.resize(mask_prob, (width, height), interpolation=cv2.INTER_LINEAR)
    return ai_prob, source_probs, mask_prob


# ================== Visualization ==================
def make_overlay(image, mask_prob, pixel_threshold):
    """JET heatmap of the pixels above the threshold, blended onto the image."""
    heatmap = cv2.applyColorMap(np.uint8(mask_prob * 255), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    highlighted = (mask_prob > pixel_threshold)[..., np.newaxis]
    alpha = highlighted * OVERLAY_ALPHA
    overlay = image * (1 - alpha) + heatmap * alpha
    return overlay.astype(np.uint8)


def make_report(ai_prob, source_probs, mask_prob, pixel_threshold):
    """Markdown verdict: real / partly edited / whole image generated, plus the numbers."""
    area = float((mask_prob > pixel_threshold).mean())
    if ai_prob <= IMAGE_THRESHOLD:
        verdict = "✅ **Likely real (hand-drawn)**"
    elif area >= WHOLE_IMAGE_AREA:
        verdict = "🚨 **AI-generated: whole image**"
    else:
        verdict = "🚨 **AI-generated: partly edited (inpainting)**"

    top_index = int(np.argmax(source_probs))
    lines = [
        f"### {verdict}",
        f"- AI probability: **{ai_prob * 100:.1f}%** (threshold {IMAGE_THRESHOLD * 100:.0f}%)",
        f"- Highlighted area: **{area * 100:.1f}%** of the image (pixel threshold {pixel_threshold:.2f})",
        f"- Most likely source: **{SOURCE_NAMES[top_index]}** ({source_probs[top_index] * 100:.1f}%)",
    ]
    return "\n".join(lines)


def source_label_dict(source_probs):
    """{class name: probability} for gr.Label."""
    result = {}
    for index, name in enumerate(SOURCE_NAMES):
        result[name] = float(source_probs[index])
    return result


# ================== Gradio callbacks ==================
def detect(image, pixel_threshold):
    """Detect button: run the model once and keep its results for the slider and the probe."""
    if image is None:
        raise gr.Error("Upload an image first.")
    ai_prob, source_probs, mask_prob = run_model(image)
    result = {"image": image, "ai_prob": ai_prob, "source_probs": source_probs, "mask_prob": mask_prob}
    overlay = make_overlay(image, mask_prob, pixel_threshold)
    report = make_report(ai_prob, source_probs, mask_prob, pixel_threshold)
    return overlay, report, source_label_dict(source_probs), result, PROBE_HINT


def rethreshold(pixel_threshold, result):
    """Slider moved: redraw from the stored result without running the model again."""
    if result is None:
        return None, ""
    overlay = make_overlay(result["image"], result["mask_prob"], pixel_threshold)
    report = make_report(result["ai_prob"], result["source_probs"], result["mask_prob"], pixel_threshold)
    return overlay, report


def probe(result, evt: gr.SelectData):
    """Heatmap clicked: tampering probability at that pixel."""
    if result is None:
        return "Run Detect first."
    x, y = evt.index
    probability = result["mask_prob"][y, x]
    return f"Pixel ({x}, {y}): tampering probability {probability * 100:.1f}%"


def clear_all():
    """Clear button: empty every input and output."""
    return None, None, "", None, None, PROBE_HINT


# ================== UI ==================
def existing_examples():
    """Example images that exist on this machine (data512 may be missing)."""
    examples = []
    for relative_path in EXAMPLE_IMAGES:
        path = PROJECT_ROOT / relative_path
        if path.is_file():
            examples.append([str(path)])
    return examples


def build_ui():
    """Two-column Gradio page: input on the left, results on the right."""
    # analytics off: gradio would otherwise send usage telemetry to its servers
    with gr.Blocks(title="AniDet demo", analytics_enabled=False) as demo:
        gr.Markdown("# AniDet: AI-generated anime image detector")
        gr.Markdown("Detects AI-generated anime images, highlights generated / inpainted regions "
                    "and names the likely generator (FLUX / SDXL / SD).")
        result_state = gr.State()

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="Input image", type="numpy", image_mode="RGB")
                pixel_threshold = gr.Slider(0.05, 0.95, value=DEFAULT_PIXEL_THRESHOLD, step=0.05,
                                            label="Pixel threshold")
                with gr.Row():
                    detect_button = gr.Button("Detect", variant="primary", scale=3)
                    clear_button = gr.Button("Clear", scale=1)
                examples = existing_examples()
                if len(examples) > 0:
                    gr.Examples(examples=examples, inputs=[input_image], label="Test-set examples")

            with gr.Column(scale=1):
                output_image = gr.Image(label="Tampering heatmap (click to probe)", type="numpy",
                                        interactive=False)
                probe_box = gr.Textbox(label="Pixel probe", value=PROBE_HINT, interactive=False)
                report_box = gr.Markdown()
                source_box = gr.Label(label="Source", num_top_classes=len(SOURCE_NAMES))

        detect_button.click(detect, inputs=[input_image, pixel_threshold],
                            outputs=[output_image, report_box, source_box, result_state, probe_box])
        pixel_threshold.release(rethreshold, inputs=[pixel_threshold, result_state],
                                outputs=[output_image, report_box])
        output_image.select(probe, inputs=[result_state], outputs=[probe_box])
        clear_button.click(clear_all, inputs=[],
                           outputs=[input_image, output_image, report_box, source_box, result_state, probe_box])
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="127.0.0.1", server_port=SERVER_PORT)
