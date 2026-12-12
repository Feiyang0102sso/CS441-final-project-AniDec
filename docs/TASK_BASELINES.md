# Independent baselines for all three tasks

Three separately trained RGB models cover the project's three evaluation tasks.
They are method comparisons, not a controlled ablation of AniDec's components.
Each uses the provided train/validation/test split and complete 512x512 images.

| Task | Model | Training examples | Validation selection | Main test metric |
|---|---|---:|---|---|
| Real/AI detection | ImageNet ResNet-18, binary head | 33,383 | AUC; F1 tie-break | AUC / F1 |
| Source attribution | ImageNet ResNet-18, four-class head | 30,983 | Macro-F1; accuracy tie-break | Macro-F1 / accuracy |
| Pixel localization | U-Net, one-channel mask head | 33,383 | Mean inpainting pixel F1; IoU tie-break | Mean inpainting pixel F1 / IoU |

The detection model is the completed [RGB baseline](BASELINE_RESNET18.md), reused
without retraining or selecting a new threshold. The two additional models are
implemented in [`task_baselines.py`](../script/task_baselines.py) for source attribution
and [`unet_baseline.py`](../script/unet_baseline.py) for localization.

## Registered additional recipes

- Source attribution predicts Real / FLUX / SDXL / SD using unweighted cross entropy.
  Start fresh from ImageNet-1K V1, replace the final layer with Linear(512,4), and
  fine-tune all parameters. Unknown-generator Pixiv AI images (2,400 train; 300
  validation; 300 test) are excluded; Pixiv real images retain class Real.
  Batch 8, accumulation 4, initial learning rate 1e-4.
- Localization uses a U-Net variant with encoder channels 32/64/128/256/512,
  two padded 3x3 convolutions, BatchNorm and ReLU at each stage, four max pools,
  four transposed-convolution upsampling stages with skip concatenation, and a
  1x1 binary output. It starts from PyTorch random initialization. This is a
  width-32 implementation, not an exact reproduction of the original width-64
  biomedical model and its training recipe. Batch 4, accumulation 8, initial LR 1e-3.
- Localization trains on **all** training images: real masks are zero, full-generation
  masks are one, and inpainting masks are thresholded at RGB mean >127.5. Joint
  geometric transforms and nearest-neighbor mask resizing preserve binary labels.
  Loss is 0.5 pixel-mean BCEWithLogits plus 0.5 per-image soft Dice loss, smoothing 1.
- Both use AdamW, weight decay 1e-4, cosine decay to 1e-6, no warmup, seed 42,
  and effective batch 32. Source attribution uses CUDA float16 autocast with
  GradScaler. Localization uses CUDA bfloat16 autocast, explicitly FP32 loss
  reductions and sigmoid probabilities, and gradient norm clipping at 1.0 without
  GradScaler. The final partial accumulation
  window is divided by its actual number of images. Every eligible image is used
  once per epoch, shuffled without replacement.
- Register up to 10 epochs, stopping after 3 consecutive epochs with no new best
  validation model. Exact primary-metric ties use the stated secondary metric.
  Localization validation selection uses the 1,530 inpainting images only.
  Selection is locked before one test evaluation. Pixel threshold is fixed at 0.5
  with a strict > comparison; source labels use argmax. Test data never tune settings.
- Unreadable files, invalid split paths and missing mask entries fail explicitly.
  Protocol, source, split and checkpoint hashes are recorded. Interrupted training
  resumes from completed epochs; partial epochs restart with deterministic loader seeds.

## Reproduce

Use the tested environment in the root README and extract the complete data512/.
Run from the repository root; the registered additional recipes require CUDA.

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p test_task_baselines.py -v

.venv\Scripts\python.exe script/task_baselines.py --task source --stage plan
.venv\Scripts\python.exe script/task_baselines.py --task source --stage benchmark
.venv\Scripts\python.exe -u script/task_baselines.py --task source --stage train
.venv\Scripts\python.exe -u script/task_baselines.py --task source --stage evaluate

# U-Net requires CUDA BF16 support.
.venv\Scripts\python.exe script/unet_baseline.py --stage plan
.venv\Scripts\python.exe script/unet_baseline.py --stage benchmark
.venv\Scripts\python.exe -u script/unet_baseline.py --stage train
.venv\Scripts\python.exe -u script/unet_baseline.py --stage evaluate

.venv\Scripts\python.exe script/report_task_baselines.py
```

Outputs default to `.local_demo/task_baselines/{source,localization}/`.
Run `benchmark` before `train`; benchmark weights are discarded before full training.
Model-specific overrides are accepted by the command line and registered in the protocol;
use another `--output_dir` when changing settings. Report verification requires the
original ImageNet cache and original AniDec reference predictions shipped in this repo.

## Numerical stability retry

The first FP16 U-Net attempt completed one epoch (validation pixel F1 0.432528)
and stopped near the end of epoch 2 when the finite-loss guard failed. Its last
completed model and optimizer states were finite; the precise numerical cause
was not isolated. No localization test had been evaluated. The failed run is kept
under `.local_demo/task_baselines/localization_fp16_failed_20261212/`.

Before any localization test evaluation, the recipe was amended to BF16 with
FP32 loss/probability arithmetic and gradient norm clipping. The retry starts
fresh from seed 42; it does not resume the failed model. Architecture, data,
loss formula, learning-rate schedule, epoch cap and selection rule are unchanged.
The original FP16 implementation remains in `task_baselines.py` as the source
classifier entry point and the historical localization attempt. The current U-Net
entry point is `unet_baseline.py`. Future non-finite training forwards or gradients save a
diagnostic snapshot and stop rather than dropping or replacing an image.

## Evaluation scope

- Detection: all 4,174 test images, including 820 real images for false-positive rate.
- Source: 3,874 known-source images; report class-wise F1, confusion matrices and
  generated/Pixiv breakdowns. The Pixiv known-source subset contains **only real
  images**, so its score is not a benchmark of recognizing unknown AI generators.
  Macro-F1 follows the existing evaluator's labels-present convention.
- Localization: mean **per-image** pixel F1, IoU, precision, recall and AUC on 1,527
  inpainting images with mixed authentic/AI pixels. Small-region masks (area <=5%)
  are broken out. All-white full-generation masks are reported separately. Real
  masks are not included in the main F1; mean predicted mask area is reported instead.

The combined report is exported under `result/task_baselines_20261212/` after both
additional runs complete. It reuses the original AniDec best-model predictions for
aligned comparisons and the completed detection baseline. Finetuned AniDec
localization results remain a separate study. One seed and a finite training budget
do not establish convergence or variation across training runs. Evaluation-family
bootstrap intervals quantify sample uncertainty only. These runs collect no new data.

The local `task_baselines_bundle.zip` includes all three selected checkpoints,
registered settings, training records, results and handoff instructions. Weights,
raw data and private local paths are excluded from Git.
Checkpoint evaluation verifies exact training-source bytes. If another checkout changes
line endings and fails that check, restore the recorded files from the archive's
`source/` tree to their corresponding repository paths. The report accepts LF/CRLF-only
differences while rejecting other source changes; new training registers its own sources.

References: [U-Net](https://arxiv.org/abs/1505.04597),
[ResNet](https://arxiv.org/abs/1512.03385),
[torchvision ResNet-18](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet18.html).
Precision reference: [PyTorch AMP](https://docs.pytorch.org/docs/2.9/amp.html).
