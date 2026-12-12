# RGB ResNet-18 classification baseline

A standard image classifier trained on the same split manifests as AniDec. It predicts real/AI labels only; localization and source attribution are not applicable.

## Training and selection

ImageNet-1K V1 initialization; all parameters fine-tuned; 512x512 complete RGB image, ImageNet normalization, and the existing RandomScale/JPEG augmentations. No frequency input, segmentation backbone or mask decoder.
AdamW, initial LR 1e-4, cosine decay to 1e-6, weight decay 1e-4, batch 8, accumulation 4, seed 42. Trained 10 epochs; selected epoch 10 by validation AUC, breaking exact ties with validation F1. Maximum 10 epochs; patience 3.
Validation AUC 0.982745, F1 0.963798. Threshold fixed at 0.5 before testing.
Every completed epoch visits all 33,383 training images once. Validation and test each contain 4,174 images. Parameters: 11,177,025.
Actual optimizer attempts: 10,440; successful updates: 10,440; AMP skips: 0.
Train and evaluation use float16 CUDA autocast; probability output precision and the strict >0.5 decision follow the existing evaluator.

![Training history](training.png)

## Complete test comparison

| Method | AUC | Accuracy | F1 | Real-image FPR |
|---|---:|---:|---:|---:|
| Always predict training-majority class (AI) | 0.500000 | 0.803546 | 0.891073 | 1.000000 |
| RGB ResNet-18 | 0.984609 | 0.948251 | 0.967401 | 0.081707 |
| Full AniDec (provided best-model predictions) | 0.995920 | 0.985386 | 0.990870 | 0.020732 |

## Subset breakdown

| Subset | ResNet AUC | AniDec AUC | ResNet F1 | AniDec F1 | ResNet FPR | AniDec FPR |
|---|---:|---:|---:|---:|---:|---:|
| generated | 0.987012 | 0.996452 | 0.973384 | 0.994924 | 0.079193 | 0.023292 |
| pixiv | 0.959574 | 0.988191 | 0.904679 | 0.947735 | 0.090909 | 0.011364 |

## Image classification by edit type

Generated subset only; each comparison includes the same 644 real images and 1,527 AI images. These are image-level classification scores, not pixel localization scores.

| AI image type | ResNet AUC | AniDec AUC | ResNet F1 | AniDec F1 |
|---|---:|---:|---:|---:|
| Local inpainting | 0.975599 | 0.996009 | 0.946947 | 0.989846 |
| Full generation | 0.998425 | 0.996894 | 0.982920 | 0.995112 |

![Test comparison](test_comparison.png)

## Scope and uncertainty

ResNet minus AniDec test F1: -0.023468; paired original-work-family bootstrap 95% interval [-0.028177, -0.018892] over 1120 families (5,000 resamples, seed 42). This measures evaluation-sample uncertainty, not variation across training seeds.
This is a method comparison, not a controlled ablation of one AniDec component. Model architecture, pretraining and complete training histories differ. AniDec reference predictions are reused from the provided project results; input identities and labels were matched one-to-one. No baseline test result selected epochs, hyperparameters or thresholds.
The majority-class row is a class-imbalance sanity reference. It uses the training majority, not a test-selected label. Pixiv AI images have unknown generators but retain valid positive real/AI labels.
All source/manifest hashes, epoch budgets, checkpoint selection and per-image metric aggregates were independently verified. The original AniDec checkpoint remains unchanged. This experiment does not collect a new evaluation dataset.

## Files

- [metrics.json](metrics.json): full-precision metrics, registered recipe and verification.
- [epochs.csv](epochs.csv): complete epoch history.
- [resnet18_per_image.csv](resnet18_per_image.csv): test identities, labels and probabilities.
- [Training and evaluation commands](../../docs/BASELINE_RESNET18.md). Checkpoints are kept outside Git.
- Model references: [ResNet paper](https://arxiv.org/abs/1512.03385), [torchvision implementation](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet18.html).
