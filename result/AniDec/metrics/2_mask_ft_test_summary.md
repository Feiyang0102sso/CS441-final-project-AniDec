# AniDet test evaluation

- checkpoint: `output_dir/mask_ft_20261124-071819/weights/checkpoint-best.pth` (epoch 2)
- test json: ['data512/test.json', 'data512/test-pixiv.json']
- image threshold 0.5, pixel threshold 0.5
- generated = our SD / SDXL / FLUX test set; pixiv = wild Pixiv works

### Detection (all images, threshold 0.5)

| subset | images | AUC | Acc | F1 | Precision | Recall | FPR (real) |
|---|---|---|---|---|---|---|---|
| all | 4174 | 0.9959 | 0.9854 | 0.9909 | 0.9949 | 0.9869 | 0.0207 |
| generated | 3698 | 0.9965 | 0.9916 | 0.9949 | 0.9951 | 0.9948 | 0.0233 |
| pixiv | 476 | 0.9882 | 0.9370 | 0.9477 | 0.9927 | 0.9067 | 0.0114 |

### Localization (inpainting images only) - main result

| subset | images | F1 | IoU | Precision | Recall | AUC |
|---|---|---|---|---|---|---|
| all | 1527 | 0.7919 | 0.7060 | 0.8059 | 0.8177 | 0.9576 |
| generated | 1527 | 0.7919 | 0.7060 | 0.8059 | 0.8177 | 0.9576 |
| pixiv | 0 | - | - | - | - | - |

### Localization on text-to-image images (all-one masks, reference only)

| subset | images | F1 | IoU | Precision | Recall |
|---|---|---|---|---|---|
| all | 1827 | 0.9847 | 0.9837 | 0.9929 | 0.9837 |
| generated | 1527 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| pixiv | 300 | 0.9067 | 0.9006 | 0.9567 | 0.9006 |

### Localization on all AI images (same rule as the training log, for comparison)

| subset | images | F1 | IoU | Precision | Recall |
|---|---|---|---|---|---|
| all | 3354 | 0.8969 | 0.8572 | 0.9078 | 0.9081 |
| generated | 3054 | 0.8960 | 0.8530 | 0.9030 | 0.9088 |
| pixiv | 300 | 0.9067 | 0.9006 | 0.9567 | 0.9006 |

### Source attribution (images with a known source)

| subset | images | Acc | Macro F1 | F1 Real | F1 FLUX | F1 SDXL | F1 SD |
|---|---|---|---|---|---|---|---|
| all | 3874 | 0.9925 | 0.9920 | 0.9830 | 0.9966 | 0.9976 | 0.9911 |
| generated | 3698 | 0.9922 | 0.9909 | 0.9783 | 0.9966 | 0.9976 | 0.9911 |
| pixiv | 176 | 1.0000 | 1.0000 | 1.0000 | - | - | - |

### Detection rate per generator

| generator | images | detected as AI |
|---|---|---|
| FLUX | 1018 | 0.9990 |
| SDXL | 1018 | 1.0000 |
| SD | 1018 | 0.9853 |
| Pixiv AI | 300 | 0.9067 |

### Detection at the val-tuned threshold 0.14 (val F1 0.9903)

| subset | images | AUC | Acc | F1 | Precision | Recall | FPR (real) |
|---|---|---|---|---|---|---|---|
| all | 4174 | 0.9959 | 0.9856 | 0.9910 | 0.9922 | 0.9899 | 0.0317 |
| generated | 3698 | 0.9965 | 0.9905 | 0.9943 | 0.9928 | 0.9957 | 0.0342 |
| pixiv | 476 | 0.9882 | 0.9475 | 0.9571 | 0.9859 | 0.9300 | 0.0227 |

### Localization (inpainting only) at the val-tuned pixel threshold 0.45 (val inpainting F1 0.7729)

| subset | images | F1 | IoU | Precision | Recall |
|---|---|---|---|---|---|
| all | 1527 | 0.7924 | 0.7062 | 0.7995 | 0.8254 |
| generated | 1527 | 0.7924 | 0.7062 | 0.7995 | 0.8254 |
| pixiv | 0 | - | - | - | - |
