# AniDet results

Evaluation results, training curves and error analysis of AniDet (AI-generated anime image detection,
localization and source attribution). All test numbers: `data512/test` (3698 images: real, SD / SDXL / FLUX
inpainting and text-to-image) + `data512/test-pixiv` (476 wild Pixiv images), 4174 in total.

## Training stages

Each stage starts from the best checkpoint of the previous one.

| stage | script | trained | change |
|---|---|---|---|
| `1_base` | `script/train.sh` | whole model | plain BCE mask loss |
| `2_mask_ft` | `script/finetune_mask.sh` | mask decoder only (3.6M params) | edge-weighted BCE + Dice |
| `3_refiner` | `script/finetune_refiner.sh` | mask decoder + MaskRefiner | high-res skips (1/4, 1/8 features, 1/2 high-frequency input) |

Stages 2 and 3 freeze the backbones, detection and attribution heads, so image-level and source results
are identical across stages. **Best model: `3_refiner`** (epoch 0 of its run, chosen by val pixel F1).

## Ablation (test set, thresholds 0.5)

| stage | px F1 (inpainting) | px IoU (inpainting) | px AUC (inpainting) | px F1 (all AI) | px IoU (all AI) | img AUC | img F1 | src macro F1 |
|---|---|---|---|---|---|---|---|---|
| 1_base | 0.7646 | 0.6843 | 0.9573 | 0.8838 | 0.8468 | 0.9959 | 0.9909 | 0.9920 |
| 2_mask_ft | 0.7919 | 0.7060 | 0.9576 | 0.8969 | 0.8572 | 0.9959 | 0.9909 | 0.9920 |
| 3_refiner | **0.7968** | **0.7143** | **0.9582** | **0.8993** | **0.8611** | 0.9959 | 0.9909 | 0.9920 |

Pixel metrics are computed per image, then averaged:
- **inpainting**: 1527 inpainting images only (masks with both tampered and authentic pixels): the real localization ability.
- **all AI**: inpainting + 1827 text-to-image images. Text-to-image masks are all white, so they score ~0.98 as soon as
  the image is detected as AI; this column is higher but says less about localization.

## Best model (`3_refiner`)

| task | metric | all | generated | pixiv |
|---|---|---|---|---|
| detection | AUC | 0.9959 | 0.9965 | 0.9882 |
| detection | F1 / accuracy | 0.9909 / 0.9854 | 0.9949 / 0.9916 | 0.9477 / 0.9370 |
| detection | false-positive rate on real | 0.0207 | 0.0233 | 0.0114 |
| attribution | macro F1 (Real / FLUX / SDXL / SD) | 0.9920 | 0.9909 | 1.0000 (real only) |
| localization | px F1 / IoU (inpainting) | 0.7968 / 0.7143 | same | no inpainting images |

Detection rate per generator: FLUX 0.999, SDXL 1.000, SD 0.985, Pixiv AI (unknown generator) 0.907.
Val-tuned thresholds change little: image 0.14 -> test F1 0.9910; pixel 0.40 -> test inpainting F1 0.7979.

### Error analysis (inpainting images)

- Median per-image F1 is 0.895, but 6.9 % of images score below 0.3: a failure tail lowers the mean.
- **Small regions are the main weakness**: images with < 5 % tampered area have F1 0.49 and cause 8.2 of the
  20.3 missing F1 points; < 10 % causes ~56 % of the gap. F1 rises steadily with area (0.68 / 0.76 / 0.87 / 0.92).
- Failure modes: 69 % good (F1 >= 0.8), 7 % over-segmented, 6 % under-segmented, 4 % missed, 0.5 % whole image.
- Not a threshold problem: 141 of the 179 images with F1 < 0.5 also have pixel AUC < 0.95.
- Per generator: SDXL 0.839 > SD 0.795 > FLUX 0.756.

## Files

```
README.md                       this file
metrics/
  ablation.csv                  the ablation table above
  {stage}_test_metrics.json     every test number of each stage (evaluate.py)
  {stage}_test_summary.md       readable test tables of each stage
  best_model_per_image.csv      one row per test image (scores, areas) for the best model
  best_model_error_analysis.md  full error-analysis tables (analyze_errors.py)
figures/
  best_model/                   test confusion matrices: detection, source attribution
  error_analysis/               F1 histogram, F1 vs area, predicted vs true area, cases_<mode>.png examples
  training/{stage}/             training curves: losses, lr / grad norm, image / pixel / source metrics,
                                val score, val confusion matrices (3_refiner has no confusion plots:
                                its run was stopped after 2 epochs)
training_logs/
  {stage}_epochs.csv            per-epoch train / val metrics
  {stage}_config.json           full training configuration
```

Not included (too large for the repo): model weights, TensorBoard event files, step-level logs and predicted masks.
They are on the ICRN server under `output_dir/<run>/`; a local copy of everything except weights and masks is in
`output_dir/server_runs/` (git-ignored).
