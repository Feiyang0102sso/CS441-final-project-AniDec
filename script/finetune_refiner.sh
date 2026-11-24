#!/usr/bin/env bash
# Localization fine-tune (step 2): add the high-resolution MaskRefiner (U-Net style skips from
# the 1/4 and 1/8 fused features + a 1/2 branch on the high-frequency input) on top of the
# mask-only fine-tune, and train it with the mask decoder. Backbones / fusion / detection /
# attribution stay frozen, so image-level and source results do not change.
# Motivation: error analysis showed images with < 10 % tampered area cause ~55 % of the F1 gap.
#     nohup bash script/finetune_refiner.sh > refiner_console.out 2>&1 &
# Any extra argument overrides the defaults below (same as train.sh).
set -euo pipefail

# ================== Settings ==================
BASE_CHECKPOINT="${BASE_CHECKPOINT:-output_dir/mask_ft_20261124-071819/weights/checkpoint-best.pth}"
export PYTHON="${PYTHON:-$HOME/envs/anidet/bin/python}"  # ICRN: the default python has no torch
EPOCHS=6
WARMUP_EPOCHS=1
LR=1e-4               # higher than finetune_mask.sh: the refiner starts from scratch
EDGE_MASK_WIDTH=7     # border band in pixels (odd), weighted by --edge_weight in BCE
DICE_WEIGHT=1.0
EDGE_WEIGHT=4.0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/train.sh" \
    --checkpoint_path "${BASE_CHECKPOINT}" \
    --train_mask_only \
    --mask_refiner \
    --mask_loss_type bce_dice_edge \
    --dice_weight "${DICE_WEIGHT}" \
    --edge_weight "${EDGE_WEIGHT}" \
    --edge_mask_width "${EDGE_MASK_WIDTH}" \
    --epochs "${EPOCHS}" \
    --warmup_epochs "${WARMUP_EPOCHS}" \
    --lr "${LR}" \
    --best_metric "pixel-level F1" \
    --run_name refiner_ft \
    "$@"
