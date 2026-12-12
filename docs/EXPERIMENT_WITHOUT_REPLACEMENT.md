# Uniform sampling without replacement

This follow-up tests whether greater unique-image coverage helps the completed
low-learning-rate, frozen-BN recipe. It changes only the training draw list.

## Registered comparison

- Start a fresh model from the original `ckpts/best/anidet_best.pth` in both arms.
  Do not continue training the previous fine-tune.
- Reuse the completed uniform-with-replacement low-LR/frozen-BN arm as control.
- New arm: a seed-42 uniform random permutation of all 33,383 training images;
  use its first 33,376 entries without replacement. Exactly seven randomly ordered
  images are omitted to retain the same 2,086-update budget. Record their paths.
- Coverage rises from 21,058 unique images (control) to 33,376 (99.98% of the pool).
- Keep batch size 1, accumulation 16, seed 42, maximum LR 1e-5, minimum LR 1e-6,
  cosine schedule, AdamW, weight decay 0.05, AMP settings, loss and augmentations.
- Freeze localization BN statistics; BN affine parameters remain trainable. Keep
  all backbones, detection and source weights/buffers frozen and in evaluation mode.
- Register draw indices, data/checkpoint/source hashes and protocol before training.
  Require a clean 16-example gradient benchmark and no AMP skips in the full run.

## Validation and selection

Evaluate all 4,174 validation images at pixel threshold 0.5. The primary comparison
is the new arm minus the completed with-replacement arm, especially the 327 small
inpainting images (109 original-image families). Bootstrap 5,000 original-family
resamples with seed 42. This does not measure retraining variance.

Select the greatest small-region F1 among original baseline, the prior incumbent and
the new arm, subject to overall inpainting F1 being no more than 0.005 below the prior
incumbent. This guard uses the incumbent rather than the older original baseline.
Only after this decision is locked, test a newly selected candidate once. Reuse the
existing test evaluation if an already evaluated candidate remains selected.

This is a single-seed follow-up on an already-used validation split. It changes
coverage, repetition and sample ordering together as consequences of the sampling
policy; it does not isolate these consequences individually. No new test feedback
changes the recipe or selection.

## Run

Prerequisites: complete train/validation preflight, original sampling experiment,
and the completed low-LR/frozen-BN candidate. See the root README for preparation.

```powershell
.venv\Scripts\python.exe script/without_replacement_experiment.py --plan_only
.venv\Scripts\python.exe script/without_replacement_experiment.py --benchmark
.venv\Scripts\python.exe -u script/without_replacement_experiment.py
```

Runtime artifacts are saved separately in `.local_demo/without_replacement/`.
The driver writes protocol, indices, omitted-image paths, source hashes, training
and validation records, paired effects and selection. The test evaluation and report
are separate steps. Original and prior optimized checkpoints are preserved.

## Observed results

| Metric | Prior with replacement | Without replacement |
|---|---:|---:|
| Validation small-region F1 | 0.498371 | 0.498542 |
| Validation inpainting F1 | 0.778847 | 0.778462 |
| Test small-region F1 | 0.496938 | 0.496837 |
| Test inpainting F1 | 0.798336 | 0.798051 |

The validation primary metric increased by only 0.000171, with a 95% family-bootstrap
interval of [-0.000739, +0.001089]. The new candidate was selected by the registered
maximum-F1 rule and tested once, but both test F1 point estimates are slightly lower.
No stable accuracy improvement was established. Training completed all 2,086 updates
without AMP skips; all 24 BN buffers and 737 frozen tensors matched baseline exactly.

See [the complete report and aggregates](result/without_replacement_20261128/README.md).
