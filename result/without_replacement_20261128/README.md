# Uniform sampling without replacement

Completed November 28, 2026. Follow-up to the [low-LR/frozen-BN study](../localization_20261128/README.md).

## Controlled comparison

- Both arms start fresh from the same original checkpoint; the previous fine-tune is not used as initialization.
- Keep maximum LR 1e-5, minimum LR 1e-6, cosine schedule, AdamW, loss, augmentation, seed 42, and frozen BN running statistics.
- Batch size 1, accumulation 16, 33,376 draws and 2,086 optimizer updates in each arm.
- Only replace the uniform-with-replacement draw list with a seed-42 random permutation, truncated to the same draw count.
- Unique image coverage increases from 21,058 to 33,376 of 33,383 training entries (99.98%). Seven randomly ordered entries are omitted to preserve the budget.
- Small-region draws: 2,177 with replacement, 2,206 without replacement.
- Selection maximizes validation small-region F1 subject to overall inpainting F1 >= 0.7738468371886424, i.e. at most 0.005 below the prior incumbent.
- The original checkpoint and prior incumbent remain eligible. Only a newly selected candidate is tested, after selection is locked; thresholds are fixed at 0.5.

## Complete validation results

4,174 validation images; 1,530 inpainting images, including 327 small-region images from 109 original-image families.

| Candidate | Small-region F1 | Inpainting F1 | Inpainting IoU |
|---|---:|---:|---:|
| Original checkpoint | 0.496643 | 0.776894 | 0.692616 |
| Low LR + frozen BN, with replacement | 0.498371 | 0.778847 | 0.694566 |
| Low LR + frozen BN, without replacement | 0.498542 | 0.778462 | 0.694226 |

Without minus with replacement: small-region F1 +0.000171; 95% original-family bootstrap interval [-0.000739, +0.001089].
The interval uses 5,000 resamples and includes zero. It does not measure retraining variance and is not adjusted for multiple comparisons.
Validation-selected candidate: **Low LR + frozen BN, without replacement**. The selection rule has no minimum required primary-metric gain; passing it does not establish a meaningful improvement.

![Validation and paired interval](comparison.png)

## Locked-candidate test

4,174 test images; 1,527 inpainting images, including 246 small-region images.

| Metric | Original | Prior with replacement | Selected candidate |
|---|---:|---:|---:|
| Small-region F1 | 0.493503 | 0.496938 | 0.496837 |
| Inpainting F1 | 0.796779 | 0.798336 | 0.798051 |
| Inpainting IoU | 0.714279 | 0.715795 | 0.715569 |
| Detection F1 | 0.990870 | 0.990870 | 0.990870 |

## Interpretation and verification

Greater unique-image coverage did not establish a clear validation accuracy advantage in this run: small-region F1 is nearly tied and overall inpainting F1 is slightly lower. Only one training seed was tested.
On the full test set, selected minus prior incumbent small-region F1 is -0.000101, and overall inpainting F1 is -0.000286; both point estimates are slightly lower in this run.
The sampling policy changes coverage, repetition, order and realized sample composition together; this run cannot isolate those consequences individually. The same validation set has been used in earlier exploratory experiments.
The new run completed 2,086 updates with zero AMP skips. All 24 BN buffers and 737 frozen tensors equal baseline; 61 localization tensors changed.
Indices contain no repetition. Source/data hashes, per-image order, aggregate metrics and the selection rule were independently checked. Original and prior optimized checkpoints were preserved. Detection/source hard decisions match on every validation and selected-test image.
The original demo checkpoint remains the demo default. Experimental weights and datasets are excluded from Git.

See [metrics.json](metrics.json) for full-precision aggregates and verification, and the [experiment protocol](../../EXPERIMENT_WITHOUT_REPLACEMENT.md) for commands and limitations.
