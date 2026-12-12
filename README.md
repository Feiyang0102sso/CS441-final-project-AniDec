# AniDec: Anime Image Detection and Localization

CS441 final project for detecting AI-generated anime images, locating edited regions,
and predicting their generation source.

- **Detection:** real vs. AI-generated image probability.
- **Localization:** a pixel-level tampering map, including local inpainting.
- **Source attribution:** Real, FLUX, SDXL, or SD.
- **Demo:** upload an image, inspect the overlay, adjust the pixel threshold, and query pixels.

The model combines RGB and frequency features (DCT and shearlet), ConvNeXt and
SegFormer branches, feature fusion, a localization decoder, and an optional
high-resolution MaskRefiner. Model implementation: [`src/models/AniDet/`](src/models/AniDet/).

## Data and checkpoints

Download these separately; images, weights, and generated run files are excluded from Git:

- [Dataset](https://drive.google.com/drive/folders/1d-Eg80uDVAQGKUf0017fU5gxXqtykp0I?usp=sharing)
- [Original best checkpoint](https://drive.google.com/drive/folders/1HgVnH92QUXScHi2qTITDq14MmK8e1Loa?usp=sharing)

Place the original checkpoint at `ckpts/best/anidet_best.pth`. The checkpoint used
for the results below is 243,675,523 bytes and has SHA256:

```text
4a5a374220cfe902e00c59e39172005deeec3f73d7cefd09a87983da58aebdf4
```

Extract the dataset while preserving its paths:

```text
data512/
  train.json              train-pixiv.json
  val.json                val-pixiv.json
  test.json               test-pixiv.json
  train/                  train-pixiv/
  val/                    val-pixiv/
  test/                   test-pixiv/
ckpts/
  best/anidet_best.pth
```

The manifests reference images and masks relative to `data512/`. Keep the generated
split folders' `real/`, `inpainting/`, `text2image/`, and `mask/` subdirectories intact.
The evaluated dataset contains 33,383 training, 4,174 validation, and 4,174 test images.
Image-info caption text files are not needed by the detector's dataset loader.

## Windows setup and demo

The pinned environment was validated with Python 3.12.10, PyTorch 2.9.1 + CUDA 12.8,
and an RTX 5070 Laptop GPU with 8 GB VRAM. From the repository root:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements-demo.lock.txt
.\script\start_demo.cmd
```

The launcher starts a hidden local server or reuses its existing instance, then opens
the browser. The actual address is saved in `.local_demo/server_info.json`; normally
it is <http://127.0.0.1:7860/>. It listens on the local computer only.

```powershell
# Start without opening a browser
powershell -NoProfile -ExecutionPolicy Bypass -File .\script\start_demo.ps1 -NoBrowser

# Original UI entry point
.venv\Scripts\python.exe app.py
```

The demo loads the **original checkpoint** above. The optimized experimental weights
are saved separately when the optimization scripts are run. Example buttons require
the corresponding test images; the upload workflow accepts your own image.

See [LOCAL_DEMO.md](docs/LOCAL_DEMO.md) for dependency details, functional checks, and stopping
the server. `requirements-demo.txt` lists direct dependencies; the lock file records
the complete tested environment. [`requirements.txt`](requirements.txt) covers the wider
training and data pipeline dependencies without pinning a complete environment.

## Evaluation

Run the evaluator with fixed image and pixel thresholds of 0.5:

```powershell
.venv\Scripts\python.exe script/evaluate.py --checkpoint ckpts/best/anidet_best.pth --data_root data512 --test_json data512/test.json data512/test-pixiv.json --batch_size 1 --num_workers 0 --device cuda --save_pred_masks --output_dir .local_demo/test_evaluation
.venv\Scripts\python.exe script/analyze_errors.py --eval_dir .local_demo/test_evaluation
```

Outputs include `metrics.json`, `summary.md`, per-image CSV scores, confusion matrices,
and optional predicted masks. Error analysis groups failures by region size and generator.

**Metric scope matters:** detection uses all 4,174 images; the main localization scores
average per-image pixel metrics over 1,527 inpainting images. All-white text-to-image
masks are reported separately. Source attribution uses 3,874 known-source images;
Pixiv AI works have unknown generators and are excluded from that task. The demo's
source prediction is limited to its four training classes.

## RGB classification baseline

[`script/resnet18_baseline.py`](script/resnet18_baseline.py) trains a standard RGB-only
ResNet-18 binary classifier initialized with ImageNet-1K weights. It uses the same
split manifests and full 512x512 images. Localization and source attribution are not
outputs of this baseline and are not assigned pixel/source scores.

```powershell
.venv\Scripts\python.exe script/resnet18_baseline.py --stage plan
.venv\Scripts\python.exe script/resnet18_baseline.py --stage benchmark
.venv\Scripts\python.exe -u script/resnet18_baseline.py --stage train
.venv\Scripts\python.exe -u script/resnet18_baseline.py --stage evaluate
.venv\Scripts\python.exe script/report_resnet18_baseline.py
```

The checkpoint is selected by validation AUC, with fixed-threshold F1 as the tie-break.
The selected model is tested once at threshold 0.5. See [BASELINE_RESNET18.md](docs/BASELINE_RESNET18.md)
for the recipe, training budget and scope of the comparison.
The completed run is summarized in the [ResNet-18 baseline report](result/resnet18_baseline_20261212/README.md),
with per-image predictions, training history and a paired comparison against AniDec.

## Localization and source baselines

Two additional independently trained RGB models complete the task coverage:
a width-32 U-Net predicts pixel masks, and an ImageNet-initialized ResNet-18 predicts
Real / FLUX / SDXL / SD. Source training excludes unknown-generator Pixiv AI images;
U-Net trains on all images with real/AI masks. Each model uses its own validation-only
checkpoint selection and a registered training budget. The binary detection baseline
above is reused unchanged.

Use [`script/task_baselines.py --task source`](script/task_baselines.py) for attribution
and [`script/unet_baseline.py`](script/unet_baseline.py) for the stable localization
recipe (BF16 convolutions, FP32 losses/probabilities and gradient clipping).

See [TASK_BASELINES.md](docs/TASK_BASELINES.md) for exact architecture variants,
losses, eligible image counts, commands and evaluation scope. The combined
[three-task report](result/task_baselines_20261212/README.md) contains the final
comparisons, training curves, confusion matrices and per-image scores. This comparison
does not isolate the contribution of a single AniDec component.

## Localization experiments

The experiment drivers use the same original checkpoint and select candidates using
the validation set. They require CUDA and complete extracted train/validation data.
Prepare their metadata by verifying image decoding, dimensions, and original ZIP CRCs:

```powershell
# A standard single-volume ZIP whose member paths begin with data512/
.venv\Scripts\python.exe script/prepare_localization_experiment.py --archive_zip path/to/dataset.zip

# Alternatively use an original ZIP metadata index: path -> {size, crc}
# .venv\Scripts\python.exe script/prepare_localization_experiment.py --archive_index path/to/archive_index.json

.venv\Scripts\python.exe script/small_region_experiment.py --plan_only
.venv\Scripts\python.exe script/small_region_experiment.py --benchmark
.venv\Scripts\python.exe -u script/small_region_experiment.py
.venv\Scripts\python.exe -u script/diagnose_bn.py
.venv\Scripts\python.exe -u script/optimize_localization.py
```

For split archives, use an archive tool to produce a standard single-volume ZIP first,
or supply the original size/CRC index. The preparation script reads already extracted
files; it does not download or extract them. Experiment files live in `.local_demo/`,
and interrupted training resumes from optimizer-boundary checkpoints.

The paired sampling experiment uses 33,376 draws from the complete training pool,
with replacement, in each arm. It compares uniform sampling with 4x weighting of
inpainting images whose modified area is below 5%. Replacement does not visit every
training image in a run. Both arms use batch size 1, accumulation 16, and 2,086 updates.

The follow-up optimization starts again from the original checkpoint, freezes
localization BatchNorm running statistics, and reduces the maximum learning rate from
5e-5 to 1e-5. BN affine parameters remain trainable. It reuses the exact uniform draw
list and training budget. This changes two settings together and does not isolate
their individual effects.

Selection maximizes validation small-region F1, subject to overall inpainting F1
falling by no more than 0.005 from baseline. Test only a new validation-selected
candidate after reading `.local_demo/bn_optimization/selection.json`; if the baseline
wins, reuse its prior evaluation. The drivers above do not run the test set automatically.
Pass the selected checkpoint to `script/evaluate.py` using the evaluation command above.

An equal-budget follow-up compares the completed low-LR/frozen-BN candidate with
uniform sampling **without replacement**. It visits 33,376 distinct training entries
instead of 21,058; seven entries are omitted to keep the update count identical.
After completing the preceding experiments:

```powershell
.venv\Scripts\python.exe script/without_replacement_experiment.py --plan_only
.venv\Scripts\python.exe script/without_replacement_experiment.py --benchmark
.venv\Scripts\python.exe -u script/without_replacement_experiment.py
```

Read `.local_demo/without_replacement/selection.json` before evaluating its selected
candidate. See [the sampling-policy protocol](docs/EXPERIMENT_WITHOUT_REPLACEMENT.md).

Protocol details: [sampling experiment](docs/EXPERIMENT_SMALL_REGIONS.md) and
[BatchNorm diagnosis and optimization](docs/OPTIMIZATION_BN.md).

## Results from the November 28, 2026 runs

Fixed thresholds: 0.5. One new candidate was tested after validation selection.

| Test metric | Original baseline | Low LR + frozen BN |
|---|---:|---:|
| Small-region pixel F1, area <5% (246 images) | 0.493503 | 0.496938 |
| Inpainting pixel F1 (1,527 images) | 0.796779 | 0.798336 |
| Inpainting pixel IoU | 0.714279 | 0.715795 |
| Detection F1 (4,174 images) | 0.990870 | 0.990870 |

The uniform and small-region-weighted fine-tunes both regressed on validation, so
the sampling experiment retained baseline. Directly swapping old BN statistics into
those fine-tuned weights made results worse. The subsequent combined optimization
produced small validation and test gains. Its validation small-region F1 difference
was +0.001728, with a family-bootstrap 95% interval of [-0.001437, +0.004846].
The interval includes zero, and this is a single-seed result; stable improvement has
not been established.

See the [experiment report and machine-readable metrics](result/localization_20261128/README.md)
and the [earlier project ablations](result/AniDec/README.md). Original and optimized
weights are not included in these result files.

The [without-replacement follow-up](result/without_replacement_20261128/README.md)
increased unique training coverage to 99.98% at the same update budget. Validation
small-region F1 was nearly tied (0.498542 vs. 0.498371); its paired 95% interval includes
zero. Test small-region F1 was 0.496837 versus 0.496938, and overall inpainting F1 was
0.798051 versus 0.798336. Broader coverage did not establish an accuracy improvement
in this single-seed comparison.

## Standard training and repository layout

For the original training pipeline, place SegFormer and ConvNeXt pretraining weights
under `ckpts/pre-train/`. `script/download_pretrained.py` downloads ConvNeXt weights;
`mit_b3.pth` must be supplied separately. See `script/train.sh` for defaults and overrides:

```bash
python -m pip install -r requirements.txt
bash script/train.sh --no_final_test
```

| Path | Purpose |
|---|---|
| `app.py`, `script/start_demo.*` | Interactive inference and Windows launchers |
| `src/models/AniDet/` | Model, frequency extractors, losses, and mask refinement |
| `src/datasets/`, `src/transforms/` | Manifest loading and augmentation |
| `src/engine/`, `src/evaluation/` | Training and metric implementations |
| `script/` | Training, evaluation, auditing, and experiment entry points |
| `data_pipeline/` | Data collection, generation, and dataset construction |
| `result/` | Project ablations and localization experiment reports |

`script/audit_splits.py --help` describes the manifest, ZIP-fingerprint, and Pixiv
artist checks. The completed audit found no cross-split work/origin IDs, Pixiv artist
IDs, or size+CRC fingerprints. These checks do not establish the absence of perceptual
duplicates or artist overlap outside the available Pixiv metadata.
