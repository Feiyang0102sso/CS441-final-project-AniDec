# RGB ResNet-18 classification baseline

This independent baseline tests real/AI classification with a standard RGB network.
It does not predict masks or generation sources; those metrics are not applicable.
It complements the existing AniDec training-stage ablation rather than replacing it.

## Registered recipe

- torchvision ResNet-18, ImageNet-1K V1 initialization, `Linear(512, 1)` output.
- Train all parameters with unweighted BCEWithLogits and AdamW, learning rate 1e-4,
  weight decay 1e-4, cosine schedule to 1e-6, no warmup, seed 42.
- Complete RGB images resized to 512x512, ImageNet normalization, no center crop.
  Reuse the project's training RandomScale/JPEG augmentations; evaluation has no augmentation.
- Batch 8, accumulation 4. Shuffle without replacement and include every training
  image once per epoch, including the final partial accumulation window.
- Up to 10 epochs. Stop after 3 consecutive epochs without a new best model.
- Select the largest validation ROC-AUC; break exact ties using F1 at threshold 0.5.
  Lock that checkpoint before testing. Do not choose epochs or thresholds on test data.
- Use CUDA float16 autocast during training and inference. Like the existing evaluator,
  sigmoid probabilities retain the logit's inference dtype before conversion to CSV.
- Use the same 33,383 / 4,174 / 4,174 train/validation/test image manifests. Pixiv AI
  images remain positive classification examples even though their generators are unknown.
- The image-only loader never opens masks and rejects unreadable files instead of
  substituting another example. Source, protocol and manifest hashes are recorded.

Report detection AUC, F1, accuracy, precision, recall, real-image false-positive rate,
confusion matrices and generated/Pixiv breakdowns. The comparison with full AniDec is
a method comparison: architectures, pretraining and complete training histories differ.
It does not isolate the benefit of a single frequency or decoder component.

## Run

Install the tested environment from the root README and extract the dataset first.
ImageNet weights are downloaded by torchvision if absent from its local cache.

```powershell
.venv\Scripts\python.exe script/resnet18_baseline.py --stage plan
.venv\Scripts\python.exe script/resnet18_baseline.py --stage benchmark
.venv\Scripts\python.exe -u script/resnet18_baseline.py --stage train
.venv\Scripts\python.exe -u script/resnet18_baseline.py --stage evaluate
.venv\Scripts\python.exe script/report_resnet18_baseline.py
```

Outputs are in `.local_demo/resnet18_baseline/` by default: registered protocol,
gradient benchmark, per-epoch training logs, checkpoints, validation predictions,
locked selection and full-test predictions/metrics. Interrupted training resumes from
the last completed epoch; incomplete epochs are restarted with deterministic loader seeds.
Checkpoints and raw data are excluded from Git. Existing AniDec checkpoints are preserved.

## Results and handoff

See the [completed baseline report](../result/resnet18_baseline_20261212/README.md) for
test metrics, generated/Pixiv breakdowns, confusion matrices, ROC curves, training
history and the paired original-work-family F1 interval. AniDec reference predictions
come from `result/AniDec/metrics/best_model_per_image.csv`; image identities and labels
are aligned before comparison. Different pretraining and training histories are disclosed.
`script/report_resnet18_baseline.py` regenerates the tables, plots, paired interval and
handoff archive, and cross-checks detection metrics against the original evaluator.
Only ImageNet weights are needed to train this classifier; it never initializes from
the AniDec checkpoint.

The local handoff archive `.local_demo/resnet18_baseline/resnet18_baseline_bundle.zip`
contains the selected weight file, protocol, selection record, results and instructions.
Use it alongside a checkout of the repository; it does not contain raw images or the
complete dependency environment. The weights predict one real/AI logit per RGB image.
