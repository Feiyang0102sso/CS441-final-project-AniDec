# Localization sampling and BatchNorm experiments

Completed November 28, 2026. The original checkpoint and dataset are linked from the
[project README](../../README.md). This folder contains aggregate results and a figure;
datasets, per-image predictions and model weights are stored outside Git.

## Protocol

- Training pool: 33,383 images. Validation: 4,174 images, including 1,530 inpainting
  and 327 small-region examples (109 original-image families, three generators each).
- Test: 4,174 images, including 1,527 inpainting and 246 small-region examples.
- Small region means binary ground-truth mask area strictly between 0 and 5%.
- Seed 42; batch size 1; gradient accumulation 16; AdamW; weight decay 0.05;
  edge-weighted BCE + Dice; float16 AMP with initial scale 1024.
- Only feature pyramid, mask decoder and MaskRefiner are trainable. Backbones,
  detection and source modules are frozen and stay in evaluation mode.
- Each arm draws 33,376 examples with replacement and completes 2,086 optimizer
  updates. The candidate pool is complete; a run does not necessarily visit every image.
- Selection uses validation only: maximize small-region mean per-image F1 while
  keeping overall inpainting F1 within 0.005 of original baseline. Keep baseline eligible.
- Pixel and image thresholds are fixed at 0.5. A newly selected candidate is tested
  once after the selection is locked; test scores do not alter the recipe.

Runtime: Windows, Python 3.12.10, PyTorch 2.9.1 + CUDA 12.8, timm 1.0.22, RTX 5070
Laptop GPU (8 GB). The frozen-BN trial took approximately 88 minutes to train and
8 minutes to validate on this machine; time varies with other GPU activity.

## 1. Small-region sampling

The uniform arm uses weight 1 for every image; the treatment uses weight 4 for small
inpainting images and weight 1 elsewhere. Both start from the original checkpoint,
use a maximum LR of 5e-5 with cosine decay to 1e-6, and allow localization BN statistics
to update. Small-region draws increase from 2,177 (6.52%) to 7,318 (21.93%). Unique
images visited are 21,058 and 19,700 respectively.

| Validation candidate | Small-region F1 | Overall inpainting F1 | Inpainting IoU |
|---|---:|---:|---:|
| Original baseline | 0.496643 | 0.776894 | 0.692616 |
| Uniform fine-tune | 0.462915 | 0.759774 | 0.675394 |
| Small-region-weighted fine-tune | 0.456437 | 0.756588 | 0.671851 |

Both fine-tunes regress. The original baseline remains selected, so no additional test
is needed for this stage. Weighted minus uniform small-region F1 is -0.006478, with a
95% original-family bootstrap interval of [-0.008976, -0.004107].

## 2. BN-statistic intervention

For each fine-tune, replace only the 24 running-statistic buffers in 8 localization
BatchNorm layers with the original checkpoint's values. Affine parameters and all
other learned weights are kept exactly as fine-tuned.

| Validation candidate | Small-region F1 | Overall inpainting F1 | Inpainting IoU |
|---|---:|---:|---:|
| Uniform fine-tune with original BN statistics | 0.243943 | 0.598236 | 0.493017 |
| Weighted fine-tune with original BN statistics | 0.048149 | 0.408458 | 0.303804 |

The swaps make results substantially worse. They do not repair the fine-tuned models.
This does not rule out an effect of BN during training: weights and statistics can
adapt together, so a post-hoc swap does not isolate their training interaction.

## 3. Combined stabilization candidate

Start again from the original checkpoint, reuse the exact uniform draw list, reduce
maximum LR to 1e-5, and freeze BN running statistics. Keep BN affine parameters
trainable, the minimum LR at 1e-6, and the remaining training budget and loss unchanged.

The initial diagnostic rule proposed lowering LR alone when the stat swap failed.
After the harmful swap was observed, and before the new training started, this branch
was amended to low LR **plus** frozen BN statistics. This is an exploratory combined
recipe, not a one-factor causal ablation. No new test feedback informed the amendment.

| Validation metric | Original baseline | Combined candidate |
|---|---:|---:|
| Small-region F1 | 0.496643 | 0.498371 |
| Overall inpainting F1 | 0.776894 | 0.778847 |
| Inpainting IoU | 0.692616 | 0.694566 |
| Mean predicted area on real images | 0.034136 | 0.033586 |

The candidate passes the guard and is selected. Its small-region F1 difference is
+0.001728; the 95% original-family bootstrap interval is [-0.001437, +0.004846].
Intervals use 5,000 bootstrap resamples of 109 families with seed 42. They describe
validation-sample uncertainty, omit retraining variance, and are not adjusted for
multiple candidate comparisons.

![Validation comparison](validation_comparison.png)

## Locked-candidate test

| Test metric | Original baseline | Combined candidate |
|---|---:|---:|
| Small-region F1 (246 images) | 0.493503 | 0.496938 |
| Inpainting F1 (1,527 images) | 0.796779 | 0.798336 |
| Inpainting IoU | 0.714279 | 0.715795 |
| Detection F1 (4,174 images) | 0.990870 | 0.990870 |

Detection and source hard decisions match baseline on every validation and test
image. Source evaluation excludes 300 Pixiv AI images with unknown generators.

The candidate has small gains on this validation and test split. The validation
interval includes zero, and only one training seed was run, so stable improvement
has not been established. Small regions remain the model's principal weakness.

## Verification and reproduction

- Every train/validation image and mask passed original ZIP size/CRC and decoding
  checks at 512x512; strict dataset access rejects random fallback to another image.
- All three training arms completed 2,086 optimizer updates with zero AMP skips.
- All 24 BN buffers and 737 frozen tensors in the combined candidate equal baseline
  exactly; 61 localization tensors changed.
- Validation and test per-image order, counts, and aggregate scores were independently
  recomputed. The original checkpoint hash and registered training source hashes match.
- The original checkpoint is preserved. The local demo still loads that checkpoint;
  experimental weights are separate and are not uploaded in this branch.

The original checkpoint SHA256 is
`4a5a374220cfe902e00c59e39172005deeec3f73d7cefd09a87983da58aebdf4`.
The optimized checkpoint SHA256 is
`ab2a9ad71d915237498f2b7024c9d39730d4e73cd0de48e88c0a6c65554cfec8`.
The reused uniform index file SHA256 is
`07b09a5518e083fa21c25613e9154f9741396759e962a9d2d0de49de828b98be`.

See [metrics.json](metrics.json) for full-precision aggregates, protocol settings,
sampling counts and verification evidence. Execution commands and prerequisites are
in the [project README](../../README.md), [sampling protocol](../../EXPERIMENT_SMALL_REGIONS.md),
and [BN protocol](../../OPTIMIZATION_BN.md).
