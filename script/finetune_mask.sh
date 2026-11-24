#!/usr/bin/env bash
# Localization-only fine-tune (step 1): start from the best checkpoint of the main run, keep
# backbones / detection / attribution frozen, retrain the mask decoder with
# edge-weighted BCE + Dice, and keep the epoch with the best val inpainting pixel F1.
#     nohup bash script/finetune_mask.sh > finetune_console.out 2>&1 &
# Any extra argument overrides the defaults below (same as train.sh).
set -euo pipefail

# ================== Settings ==================
BASE_CHECKPOINT="${BASE_CHECKPOINT:-output_dir/anidet_20261123-191032/checkpoints/checkpoint-best.pth}"
EPOCHS=5
WARMUP_EPOCHS=1
LR=5e-5
EDGE_MASK_WIDTH=7     # border band in pixels (odd), weighted by --edge_weight in BCE
DICE_WEIGHT=1.0
EDGE_WEIGHT=4.0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/train.sh" \
    --checkpoint_path "${BASE_CHECKPOINT}" \
    --train_mask_only \
    --mask_loss_type bce_dice_edge \
    --dice_weight "${DICE_WEIGHT}" \
    --edge_weight "${EDGE_WEIGHT}" \
    --edge_mask_width "${EDGE_MASK_WIDTH}" \
    --epochs "${EPOCHS}" \
    --warmup_epochs "${WARMUP_EPOCHS}" \
    --lr "${LR}" \
    --best_metric "pixel-level F1" \
    --run_name mask_ft \
    "$@"
