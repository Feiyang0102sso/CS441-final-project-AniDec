#!/usr/bin/env bash
# Train AniDet on one GPU (school server). Run from anywhere:
#     nohup bash script/train.sh > train_console.out 2>&1 &
#     tail -f train_console.out                  # short progress lines
# Extra arguments override the defaults below, e.g. a 5-minute end-to-end check first:
#     bash script/train.sh --debug_subset 200 --epochs 1 --run_name smoke
# Resume an interrupted run:
#     bash script/train.sh --resume output_dir/<run>/checkpoints/checkpoint-last.pth
#
# Needs on the server (not in git): data512/ and ckpts/pre-train/{mit_b3,convnext_tiny}.pth
set -euo pipefail

# ================== Settings ==================
PYTHON="${PYTHON:-python}"   # e.g. PYTHON=~/venvs/anidet/bin/python bash script/train.sh
GPU_ID="${GPU_ID:-0}"         # which GPU to use

RUN_NAME="anidet"
EPOCHS=30
WARMUP_EPOCHS=2
BATCH_SIZE=8                  # lower it if CUDA runs out of memory
ACCUM_ITER=2                  # effective batch = BATCH_SIZE x ACCUM_ITER = 16
LR=1e-4
TEST_BATCH_SIZE=16
NUM_WORKERS=8

# ================== Run ==================
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "Project: ${PROJECT_DIR}"
echo "Python : $(${PYTHON} --version 2>&1), GPU ${GPU_ID}"

"${PYTHON}" script/train.py \
    --data_root data512 \
    --train_json data512/train.json data512/train-pixiv.json \
    --val_json data512/val.json data512/val-pixiv.json \
    --test_json data512/test.json data512/test-pixiv.json \
    --seg_pretrain_path ckpts/pre-train/mit_b3.pth \
    --conv_pretrain_path ckpts/pre-train/convnext_tiny.pth \
    --if_resizing \
    --image_size 512 \
    --epochs "${EPOCHS}" \
    --warmup_epochs "${WARMUP_EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --accum_iter "${ACCUM_ITER}" \
    --lr "${LR}" \
    --test_batch_size "${TEST_BATCH_SIZE}" \
    --num_workers "${NUM_WORKERS}" \
    --output_dir output_dir \
    --run_name "${RUN_NAME}" \
    "$@"
