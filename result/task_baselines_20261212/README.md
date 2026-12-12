# Independent RGB baselines: all three tasks

Three independently trained standard RGB models cover detection, source attribution and pixel localization. The completed binary ResNet-18 is reused unchanged. The provided AniDec best-model per-image predictions supply the reference; image identities and labels are aligned.

## Main test comparison

| Task | Baseline | Eligible test images | Metric | Baseline result | AniDec result |
|---|---|---:|---|---:|---:|
| Detection | ImageNet ResNet-18, binary head | 4,174 | AUC | 0.984609 | 0.995920 |
| Detection | Same model | 4,174 | F1 | 0.967401 | 0.990870 |
| Source | ImageNet ResNet-18, four classes | 3,874 | Macro-F1 | 0.962776 | 0.992047 |
| Source | Same model | 3,874 | Accuracy | 0.964636 | 0.992514 |
| Localization | U-Net width32, random initialization | 1,527 | Mean pixel F1 | 0.470626 | 0.796776 |
| Localization | Same model | 1,527 | Mean pixel IoU | 0.357626 | 0.714277 |
| Localization | Same model | 1,527 | Mean pixel AUC | 0.673959 | 0.958222 |

## Training and selection

| Model | Eligible training images | Completed epochs | Selected epoch | Validation primary score | Successful updates |
|---|---:|---:|---:|---:|---:|
| Source | 30,983 | 10 | 9 | 0.957083 | 9,690 |
| Localization | 33,383 | 4 | 1 | 0.437492 | 4,176 |

Parameters: source ResNet-18 11,178,564; U-Net 7,763,041. AMP-skipped updates: source 0; localization 0.

Source selection maximizes validation Macro-F1, using accuracy for exact ties. Localization selection maximizes mean inpainting validation pixel F1 at threshold 0.5, using IoU for exact ties. Maximum 10 epochs, patience 3. Each completed epoch visits every eligible training image once. Both models use effective batch 32, AdamW, cosine decay and seed42. Source uses float16 autocast with GradScaler. U-Net uses bfloat16 autocast, FP32 loss/probability arithmetic, and gradient norm clipping at1.0 without GradScaler. The U-Net has encoder width32, padded convolutions, BatchNorm and transposed upsampling; it is not an exact reproduction of the original biomedical U-Net recipe.

Source starts independently from ImageNet-1K V1 (LR1e-4, unweighted cross entropy). U-Net starts from random initialization (LR1e-3, equal-weight BCE and soft Dice). Full architecture, label construction and reproduction commands are in [TASK_BASELINES.md](../../docs/TASK_BASELINES.md).

The initial FP16 U-Net attempt stopped near the end of epoch2 on a non-finite loss after one completed epoch (validation F1 0.432528). Before any localization test, training restarted from scratch with the BF16/clipping stability recipe. Data, architecture, loss formula and selection rule were retained. The exact numerical failure cause was not isolated; this is not an ablation of precision versus clipping. [Failure record](fp16_failure.json) and the training guide preserve the amendment. The detection and source experiments are unchanged.

![Training curves](training.png)

## Source attribution

Classes: Real / FLUX / SDXL / SD. Unknown-generator Pixiv AI images are excluded. The Pixiv known-source subset contains only 176 real images; its score does not measure recognition of unknown AI sources. Macro-F1 uses classes present in each subset, matching the project evaluator.

| Subset | Images | ResNet Macro-F1 | AniDec Macro-F1 | ResNet accuracy | AniDec accuracy |
|---|---:|---:|---:|---:|---:|
| all | 3874 | 0.962776 | 0.992047 | 0.964636 | 0.992514 |
| generated | 3698 | 0.958753 | 0.990887 | 0.963764 | 0.992158 |
| pixiv | 176 | 0.991404 | 1.000000 | 0.982955 | 1.000000 |

| Class | ResNet F1 | AniDec F1 |
|---|---:|---:|
| Real | 0.923529 | 0.982968 |
| FLUX | 0.994106 | 0.996570 |
| SDXL | 0.991159 | 0.997550 |
| SD | 0.942308 | 0.991098 |

Sanity reference: always predict the training-majority class (FLUX, smallest-label tie-break). Test Macro-F1: 0.104047. This class is chosen from training counts only.

![Source confusion matrices](source_confusion.png)

## Pixel localization

Main results are averages of per-image scores over inpainting images only. Full-generation all-one masks and authentic all-zero masks do not enter this main mean. Threshold0.5 is fixed before test; no post-test tuning.

| Region group | Images | U-Net F1 | AniDec F1 | U-Net IoU | AniDec IoU |
|---|---:|---:|---:|---:|---:|
| All inpainting | 1527 | 0.470626 | 0.796776 | 0.357626 | 0.714277 |
| Mask area <=5% | 246 | 0.063902 | 0.493458 | 0.033382 | 0.382033 |

Sanity reference: predicting every pixel as AI gives inpainting F1 0.426822 and IoU 0.305861.

The U-Net is a weak localization baseline under this recipe: test precision 0.391084 versus recall 0.893251 indicates substantial overprediction. Validation F1 declined after the selected epoch; the early-stopped result does not establish a well-tuned segmentation model. No additional settings were selected using the test scores.

![Localization by mask area](localization_by_area.png)

U-Net mean predicted AI-mask area on the 820 real test images: 0.717831. Full-generation reference mask scores are available in metrics.json.

## Paired comparison

| Task / metric | Baseline minus AniDec | Family bootstrap 95% interval | Original-work families |
|---|---:|---|---:|
| Source Macro-F1 | -0.029271 | [-0.035356, -0.023377] | 820 |
| Inpainting pixel F1 | -0.326150 | [-0.343912, -0.308474] | 509 |

## Existing AniDec finetuning references

The main comparison uses the provided original best-model CSV, consistently with the completed detection baseline. Prior finetuned AniDec candidates are listed separately from their already published studies; these baseline test results do not select between them.

| Existing candidate | Inpainting pixel F1 | Inpainting IoU | Small-region F1 |
|---|---:|---:|---:|
| [Low LR + frozen BN](../localization_20261128/README.md) | 0.798336 | 0.715795 | 0.496938 |
| [Without replacement](../without_replacement_20261128/README.md) | 0.798051 | 0.715569 | 0.496837 |

## Scope and verification

Paired bootstrap uses5,000 resamples, seed42, grouping generated variants by original work and Pixiv images by work ID. Intervals measure evaluation-sample uncertainty only; one training seed does not estimate training variability. A finite budget does not establish convergence.

Architectures, pretraining and complete training histories differ. These are independent method comparisons, not causal evidence for any one AniDec module or for multitask learning. AniDec reference predictions are reused from the provided project CSV; source/labels/mask areas were matched. Separately reported finetuned AniDec models are not selected using these baseline test results. No new evaluation dataset was collected.

Wall-clock fields include local data-loader startup and varying GPU/thermal load; they are not controlled speed comparisons.

Verification checked source/split/checkpoint hashes, finite and loadable weights, completed-epoch image counts, optimizer steps, validation-only selection, per-image test alignment, source confusion matrices and pixel-score aggregates. Weight files and raw data stay outside Git.

## Files

- [metrics.json](metrics.json): full-precision metrics, recipes, selection and verification.
- [Source per-image predictions](source_per_image.csv) and [epoch history](source_epochs.csv).
- [Localization per-image scores](localization_per_image.csv) and [epoch history](localization_epochs.csv).
- [Detection baseline report](../resnet18_baseline_20261212/README.md).
- [Reproduction and label definitions](../../docs/TASK_BASELINES.md).
- Model references: [U-Net](https://arxiv.org/abs/1505.04597), [ResNet](https://arxiv.org/abs/1512.03385).
