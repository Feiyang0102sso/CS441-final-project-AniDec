"""Save timm's ImageNet convnext_tiny weights as a local file for AniDet's ConvNeXt branch.

Run once on a machine with internet, then copy ckpts/pre-train/ to the server
(GPU nodes may be offline). The SegFormer weights (mit_b3.pth) must already be there.

Usage (from the project root):
    python script/download_pretrained.py
"""
from pathlib import Path

import timm
import torch

# ================== Constants ==================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRETRAIN_DIR = PROJECT_ROOT / "ckpts" / "pre-train"
TIMM_MODEL_NAME = "convnext_tiny"  # same name the old in-model download used
OUTPUT_FILE = PRETRAIN_DIR / "convnext_tiny.pth"


def main():
    """Download the weights through timm and save the plain state dict."""
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    model = timm.create_model(TIMM_MODEL_NAME, pretrained=True)
    print(f"Downloaded {TIMM_MODEL_NAME} ({model.pretrained_cfg.get('tag', 'default tag')})")
    torch.save(model.state_dict(), OUTPUT_FILE)
    print(f"Saved {len(model.state_dict())} tensors to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
