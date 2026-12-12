# Small-region sampling ablation

Registered on 2026-11-28 before validation results or full training were observed.
The hypothesis comes from earlier error analysis. This experiment does not use new
test-set feedback to select a sampling weight, epoch, or checkpoint.

## Question

Does increasing exposure to inpainting images with less than 5% modified area improve
localization relative to an equal-budget uniform-sampling fine-tune?

Both arms start from the supplied `ckpts/best/anidet_best.pth` (SHA256
`4a5a374220cfe902e00c59e39172005deeec3f73d7cefd09a87983da58aebdf4`).
Only the feature pyramid, prediction decoder and MaskRefiner are trainable. Frozen
backbones and detection/source modules remain in evaluation mode; their parameters
and buffers are checked with SHA256 before/after training.

## Fixed protocol

- Full candidate pool: 33,383 training images; validation: 4,174 images.
- Small-region eligibility: inpainting only, original binary mask area strictly
  between 0 and 0.05. Real and text-to-image samples are never marked small.
- Control: every training image has sampling weight 1.
- Treatment: eligible images have sampling weight 4; every other image stays at 1.
- Both arms use replacement with seed 42 and exactly 33,376 draws (2,086 optimizer
  steps). The complete training pool is eligible; replacement does not guarantee that
  every image is seen in one run. Actual unique-image counts are reported.
- Batch size 1, gradient accumulation 16, one pass over each registered draw list.
  Accumulation does not make BatchNorm equivalent to a physical batch of 16; both
  arms use the same microbatch setting imposed by local GPU memory.
- Same augmentations: original random scaling and JPEG compression.
- AdamW: initial learning rate 5e-5, cosine decay to 1e-6, weight decay 0.05,
  no decay on bias/norm parameters; no warm-up.
- Same edge-weighted BCE + Dice loss, edge width 7, extra edge weight 4, Dice weight 1.
- AMP float16, initial gradient scale 1024; optimizer skips are logged explicitly.
- The full test set is not loaded by `script/small_region_experiment.py`.

The registered draw lists increase small-image exposure from 2,177/33,376 (6.52%)
to 7,318/33,376 (21.93%). Control sees 21,058 unique images; treatment sees 19,700.
Candidate images with small masks number 2,208. Validation contains 327 small-region
images (109 original-image families, with three generators per family).

## Evaluation and selection

Evaluate the original baseline and both final checkpoints on the same complete
validation set, with no augmentation and pixel threshold 0.5.

Primary metric: per-image mean pixel F1 on the <5% inpainting subset.
Guard: overall inpainting F1 may fall by at most 0.005 relative to the original
baseline. Select the highest primary metric among eligible baseline/control/treatment
checkpoints. Report overall IoU, region-size bins and per-generator results too.

The treatment-vs-control difference measures the sampling effect. Baseline-vs-fine-tune
differences also include the effect of extra training and cannot isolate sampling.
This is a single-seed experiment; a paired bootstrap over original-image families
describes validation-sample uncertainty, not retraining variance.

Only after validation selection, evaluate the selected new candidate once on the
existing full test set. If the original baseline remains selected, reuse its completed
test evaluation rather than rerunning it.

## Execution and artifacts

With extracted files and manifests in `data512/`, first run
`script/prepare_localization_experiment.py --archive_zip path/to/dataset.zip`
(or supply `--archive_index` with original ZIP size/CRC metadata). This creates the
verified preflight record, mask areas, and local manifest copies. It does not download
the dataset. Existing metadata is checked for equality before reuse.

```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe script\small_region_experiment.py --plan_only
.venv\Scripts\python.exe script\small_region_experiment.py --benchmark
.venv\Scripts\python.exe -u script\small_region_experiment.py
```

Runtime artifacts are in `.local_demo/small_region_experiment/`:

- `protocol.json`, `source_manifest.json`: registered settings and source hashes.
- `control_indices.npy`, `weighted_indices.npy`: immutable sampling plans.
- `mask_areas.json`, `training_inventory.json`: train/validation metadata.
- `data_preflight.json`: full image/mask integrity and decoding checks.
- `benchmark.json`: successful gradient update, peak memory, frozen-weight checks.
- `baseline/validation*`: original-model validation results.
- `{control,weighted}/steps.csv`, `checkpoint-last.pth`, `checkpoint-final.pth`:
  training logs and resumable checkpoints.
- `{control,weighted}/training.json`, `validation*`: actual optimizer budgets and
  complete per-image validation results.
- `selection.json`: validation-only decision.

Re-running the driver resumes from the most recent optimizer-boundary checkpoint
and restores Python/NumPy/PyTorch/CUDA RNG state. It preserves the original checkpoint.
Source manifests, plots, and report generation were recorded separately during the run;
the driver itself writes sampling plans, training records, validation scores and selection.

## Observed results

| Validation candidate | <5% inpainting F1 | Overall inpainting F1 |
|---|---:|---:|
| Original baseline | 0.496643 | 0.776894 |
| Uniform fine-tune | 0.462915 | 0.759774 |
| Small-region-weighted fine-tune | 0.456437 | 0.756588 |

Both arms completed 2,086 optimizer updates without AMP skips. The original baseline
remained selected. Weighting minus uniform sampling changed small-region F1 by
-0.006478, with a 95% family-bootstrap interval of [-0.008976, -0.004107]. This interval
reflects validation-sample uncertainty, not training-seed variance.
See [the consolidated report](result/localization_20261128/README.md).
