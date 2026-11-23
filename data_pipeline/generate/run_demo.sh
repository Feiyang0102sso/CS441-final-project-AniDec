#!/usr/bin/env bash
# Demo: run the pipeline end to end on a few real images with SD and SDXL (no FLUX, no scoring).
# Usage (from anywhere): bash data_pipeline/generate/run_demo.sh [number_of_images]
set -e

# Project root = two levels above this script
cd "$(dirname "$0")/../.."

# Keep the ~25 GB of model weights in the persistent home directory
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
NUM_IMAGES="${1:-2}"

echo "=== step0: prepare ${NUM_IMAGES} real image(s) ==="
python data_pipeline/generate/step0_prepare.py --num-samples "${NUM_IMAGES}"
echo "=== step1: caption ==="
python data_pipeline/generate/step1_caption.py
echo "=== step2: segment ==="
python data_pipeline/generate/step2_segment.py
echo "=== step3: generate SD ==="
python data_pipeline/generate/step3_generate.py --model SD
echo "=== step3: generate SDXL ==="
python data_pipeline/generate/step3_generate.py --model SDXL
echo "=== step5: build dataset json ==="
python data_pipeline/generate/step5_build_dataset.py
echo "=== demo finished ==="
