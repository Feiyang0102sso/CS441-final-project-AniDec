# CS 441 - Final Project

**AniDec: AI-Generated Anime Image Detection, Localization, and Source Attribution**

> *You only need to complete and submit this once for the group. Be sure to add the other group members to the submission in Gradescope. List them here also.*

| Group Member Names | NetIDs |
| :--- | :--- |
| Feiyang Wu | fwu17 |
| Lezhi Fu | lezhifu2 |

Complete the sections below.

## Grading Criteria (see assignment for details)

**Total points available: 165** [150 target]

| # | Component | Points |
| :--- | :--- | ---: |
| 1 | Problem Description | 15 |
| 2 | ML Approach | 40 |
| 3 | Data | 40 |
| 4 | Experiments & Analysis | 40 |
| 5 | Video | 30 |

**Checklist items (deductions)**

- a. Project requirements not met (e.g. test data is from an ML source): **-20**
- b. No group attribution or contributions listed: **-10**
- c. Link to code or data missing: **-30**

---

## 1. Problem Description

### Motivation

> What is the purpose of your machine learning model or application? What problem does it address? (2-4 sentences)

Illustration platforms such as Pixiv and X are flooded with AI-generated anime images, many of them posted without disclosure or with only part of a hand-drawn work repainted by a diffusion model. Metadata and watermarks are easily stripped, so the evidence left is subtle pixel and frequency artifacts. Existing forgery detectors mostly target photographs and deepfaked faces; anime art, with flat colors, sharp line work and no camera noise, has received little attention and has no suitable public evaluation data. AniDec tells whether an anime image is AI-generated, marks which pixels were generated, and names the likely generator.

### Use case

> Who is the intended user? When would it be used? What is the benefit? (2-4 sentences)

The intended users are moderators of illustration platforms, organizers of art contests and commission clients, who would run it whenever artwork is uploaded or submitted. Artists can also use it to check a suspicious copy of their style. It gives a fast first screening with a probability, a heat map of suspicious regions and a generator guess, so humans only review the flagged images, and the heat map shows them where to look. The decision stays with a human; the tool reduces manual work.

### Formalize the machine learning problem

> What are the raw inputs, and what are you trying to predict? (2-4 sentences)

The input is a single anime-style RGB image, either hand-drawn or fully or partly AI-generated, resized to 512 × 512. The model predicts three outputs jointly: (1) **detection**, the probability that the image is AI-generated (positive class = AI, threshold 0.5); (2) **localization**, a 512 × 512 per-pixel probability map of generated pixels, thresholded into a binary mask; (3) **source attribution**, a 4-way class among Real, SD 1.5, SDXL and FLUX.1. Inpainted images have mixed masks, text-to-image images are fully generated, and real images contain no generated pixels.

---

## 2. ML Approach

### Approach design

> For each baseline and proposed approach, explain in 3-4 sentences: (1) what is the model and features; (2) what are the reasons this is chosen as a suitable baseline or approach; (3) how is it trained; (4) what hyperparameters need to be tested.

**Baseline: RGB ResNet-18 classifier.** (1) An ImageNet-pretrained ResNet-18 takes the full RGB image at 512 × 512 and outputs a single real/AI logit; there is no frequency input and no mask or source head. (2) A plain pretrained CNN is the standard first choice for image classification, so it shows how much a strong generic model achieves and whether AniDec's frequency branches and multi-task design add value. We used ResNet-18 rather than the ConvNeXt-Tiny named in the proposal because ConvNeXt-Tiny is already AniDec's texture backbone; a different architecture makes the comparison less tied to one backbone. (3) All 11.2M parameters are fine-tuned with BCE loss and AdamW (LR 1e-4, weight decay 1e-4, cosine decay to 1e-6, batch 8 × accumulation 4, seed 42, the project's RandomScale/JPEG augmentation) on the same train/val/test splits as AniDec. (4) The recipe was fixed before training to avoid tuning on test data: up to 10 epochs with early-stopping patience 3, and the epoch is selected by validation ROC-AUC. Learning rate and training length are the main hyperparameters to vary; the selected epoch was the last one, so a longer budget may help slightly.

**Proposed: AniDec, a dual-branch multi-task network.** (1) The image is split into a high-frequency stream (DCT high-pass averaged with a directional Shearlet response) and a low-frequency stream (DCT low-pass), each concatenated with RGB into 6 channels. A ConvNeXt-Tiny branch reads the high-frequency stream for local texture, a SegFormer MiT-b3 branch reads the low-frequency stream for global context, and their features are fused at 1/4, 1/8 and 1/16 scale with 1 × 1 convolutions. A feature pyramid and decoder output the mask, with an optional high-resolution MaskRefiner; two small MLP adapters feed the detection head and the 4-class source head. (2) Generators leave traces in the frequency domain, and anime line art makes directional high-frequency cues (broken or wobbly strokes in hair and fabric) informative; one shared backbone also serves all three tasks. (3) Training has three stages, each starting from the best checkpoint of the previous one: (a) the whole model for 15 epochs with mask BCE + detection BCE + source cross-entropy combined by learned uncertainty weights, AdamW, LR 1e-4 with 2 warm-up epochs and cosine decay, weight decay 0.05, batch 8 × accumulation 2; (b) the mask decoder only (3.6M parameters) with edge-weighted BCE + Dice, LR 5e-5; (c) decoder + MaskRefiner, LR 1e-4. Checkpoints are selected on validation metrics. (4) Hyperparameters tested: mask loss (BCE vs. edge-weighted BCE + Dice), adding the MaskRefiner, image and pixel thresholds (tuned on validation), fine-tuning learning rate, frozen vs. updated BatchNorm statistics, and training-sample selection (uniform, small-region-weighted, with vs. without replacement).

### Approach innovation

> Optionally, highlight innovations in the proposed approach, such as feature or model design. This explanation is needed to score more than "average" for the design component.

- **Frequency-split dual backbone.** Instead of feeding RGB to one network, AniDec routes high frequencies to a CNN, which is good at local texture, and low frequencies to a transformer, which is good at global context, and fuses them at three scales. The Shearlet module with eight directional kernels is added specifically for anime line art, where generation artifacts follow stroke directions.
- **One model, three tasks.** Detection, pixel localization and 4-way source attribution share one backbone. Learned uncertainty weighting balances the three losses without hand-tuning, and separate adapters keep the classification heads from disturbing the mask pipeline.
- **Staged localization refinement.** After the joint training, only the mask path is fine-tuned with an edge-weighted BCE + Dice loss, aimed at stroke-thin boundaries. Then a MaskRefiner adds a residual at 1/2 resolution, using 1/4 and 1/8 fused features and the high-frequency input. It is zero-initialized, so it starts exactly at the previous model.
- **Partial labels.** Pixiv AI works have unknown generators. They still train detection and localization, but are ignored by the source loss (`ignore_index`) instead of being given a wrong label or dropped.

---

## 3. Data

### Data design

> What are your data sources? How did you collect the training and test data? How did you curate it and organize it into train/val/test sets?

The dataset has two parts, both collected and built by us; no ML benchmark dataset is used for training or testing.

1. **Generated subset (controlled, with pixel masks).** Real images are hand-drawn SFW illustrations from Danbooru, downloaded from the `deepghs/danbooru2024-sfw` image mirror. Our pipeline (`data_pipeline/generate/`) creates the AI images. InternVL3-2B writes a caption and up to five object words for each real image. Grounding DINO + SAM 2.1 turn the object words into a mask: closed, merged and kept only if it covers 2–60% of the image. Each of SD 1.5, SDXL and FLUX.1 then produces one **inpainting** result (only the masked region is repainted) and one **text-to-image** result from the caption. Steps, guidance and scheduler are sampled randomly per image. PickScore removes broken outputs: text-to-image images below a score threshold, and inpainting results that score clearly worse than their source image. Labels come for free: the generator gives the source label, the inpainting mask gives pixel ground truth, and text-to-image masks are all ones.
2. **Pixiv "in the wild" subset.** Real works are scraped from a hand-picked list of human artists. We keep only SFW single illustrations published on or after 2024-11-01, after the Danbooru 2024 snapshot ends (2024-10-29), and skip anything flagged or tagged as AI. AI works are Pixiv illustrations flagged by Pixiv as AI-generated (up to 3,000). Their generators are unknown, so they are labeled AI with a fully generated mask and no source label.

Every image is resized to 512 × 512 and saved as lossless PNG, so that file format and size cannot act as label shortcuts (most real images are JPEG). Splits are made by **origin**: a real Danbooru image and all six of its derived images always go to the same split, and Pixiv works are split by artist. An audit script found no shared work/origin IDs, Pixiv artist IDs or file fingerprints across splits.

| Split | Danbooru real | Inpainting | Text-to-image | Pixiv real | Pixiv AI | Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 5,159 | 12,225 | 12,225 | 1,374 | 2,400 | 33,383 |
| Val | 646 | 1,530 | 1,530 | 168 | 300 | 4,174 |
| Test | 644 | 1,527 | 1,527 | 176 | 300 | 4,174 |

The generated test set has 1,018 images per generator. The test set is used once at the end; all model, epoch and threshold choices are made on validation.

### Data innovation/effort

> Explain any particular innovative or effortful aspects of data procurement. For example, was the data collection challenging (e.g. need to collect through a manual process or contact an organization)? Did the data require careful annotation? Did you make use of synthetic data, self-supervision, or a clever way to scale up data? This explanation is needed to score more than "average" for the data component.

- **Synthetic data with automatic pixel-level annotation.** Hand-labeling generated regions is impossible, so we built a resumable six-step pipeline: caption → ground and segment → generate → score → build. From 6,449 Danbooru images it produced 30,564 generated images with exact masks and source labels and no manual annotation. It chains InternVL3, Grounding DINO, SAM 2.1, PickScore and three generator families. 
- **Realistic diversity.** Three generator generations (SD 1.5, SDXL, FLUX.1), two edit types (local inpainting and full generation), three mask types and randomized sampler settings. The quality filter removes only clearly broken images and does not keep only the best, so the test set is not limited to the most convincing fakes.
- **Wild data with contamination control.** The Pixiv crawler logs in through the Pixiv API, filters by artist list, date, SFW level, work type and AI tags, and stores metadata for each work. The date cut-off guarantees that Pixiv real works cannot appear among the Danbooru images, and the hand-picked artist list reduces hidden AI art in the "real" class.
- **Shortcut removal and leakage audit.** Uniform lossless 512 × 512 PNG removes compression and resolution cues. Origin- and artist-level splitting plus a fingerprint audit prevent near-identical images from appearing in both training and test.

---

## 4. Experiments & Analysis

### Experiments

> Describe your metrics and present your tables or plots of results. This can include validation (hyperparameters, feature design, etc) and final testing (compare baseline and proposed with details set by validation).

**Metrics.** Detection: ROC-AUC, accuracy, F1 with AI as the positive class, and the false-positive rate on real images. Localization: per-image pixel F1 and IoU averaged over the **1,527 inpainting test images**; text-to-image masks are all ones and score about 0.98 once the image is detected, so they are reported separately. Source attribution: accuracy and macro F1 over the 3,874 test images with a known source (Pixiv AI excluded). Thresholds are 0.5 unless stated otherwise.

**Table 1. Detection on the full test set (4,174 images): baseline vs. proposed.**

| Method | AUC | Accuracy | F1 | Real-image FPR |
| :--- | ---: | ---: | ---: | ---: |
| Always predict AI (majority class) | 0.5000 | 0.8035 | 0.8911 | 1.0000 |
| RGB ResNet-18 (baseline) | 0.9846 | 0.9483 | 0.9674 | 0.0817 |
| **AniDec (proposed)** | **0.9959** | **0.9854** | **0.9909** | **0.0207** |

**Table 2. Detection by subset and edit type (test).**

| Subset | ResNet AUC | AniDec AUC | ResNet F1 | AniDec F1 | ResNet FPR | AniDec FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Generated (3,698) | 0.9870 | 0.9965 | 0.9734 | 0.9949 | 0.0792 | 0.0233 |
| Pixiv wild (476) | 0.9596 | 0.9882 | 0.9047 | 0.9477 | 0.0909 | 0.0114 |
| Local inpainting vs. real | 0.9756 | 0.9960 | 0.9469 | 0.9898 | – | – |
| Full generation vs. real | 0.9984 | 0.9969 | 0.9829 | 0.9951 | – | – |

![Baseline vs. AniDec on the test set](Ani_detector/result/resnet18_baseline_20261212/test_comparison.png)

**Table 3. AniDec training-stage ablation (test).** Stages 2 and 3 freeze the backbones and classification heads, so image-level and source scores do not change.

| Stage | Pixel F1 (inpainting) | Pixel IoU (inpainting) | Pixel AUC (inpainting) | Pixel F1 (all AI) | Image AUC | Image F1 | Source macro F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Joint training, BCE mask loss | 0.7646 | 0.6843 | 0.9573 | 0.8838 | 0.9959 | 0.9909 | 0.9920 |
| 2. + mask fine-tune, edge BCE + Dice | 0.7919 | 0.7060 | 0.9576 | 0.8969 | 0.9959 | 0.9909 | 0.9920 |
| 3. + MaskRefiner (**final**) | **0.7968** | **0.7143** | **0.9582** | **0.8993** | 0.9959 | 0.9909 | 0.9920 |

**Table 4. Final AniDec model, all tasks (test).**

| Task | Metric | Result |
| :--- | :--- | ---: |
| Detection | Detection rate: FLUX / SDXL / SD / Pixiv AI | 0.999 / 1.000 / 0.985 / 0.907 |
| Localization | Pixel precision / recall (inpainting) | 0.822 / 0.812 |
| Source attribution | Accuracy / macro F1 (3,874 images) | 0.9925 / 0.9920 |
| Source attribution | Per-class F1: Real / FLUX / SDXL / SD | 0.983 / 0.997 / 0.998 / 0.991 |
| Validation-tuned thresholds | Image 0.14 → test F1; pixel 0.40 → inpainting F1 | 0.9910; 0.7979 |

**Table 5. Validation-selected localization experiments.** Each starts from the final model, trains only the localization path with the same update budget (2,086 updates), and is selected on validation small-region F1 (mask area < 5%), with overall inpainting F1 allowed to drop by at most 0.005.

| Candidate | Val small-region F1 | Val inpainting F1 | Outcome |
| :--- | ---: | ---: | :--- |
| Final model (no extra training) | 0.4966 | 0.7769 | reference |
| Uniform fine-tune (LR 5e-5) | 0.4629 | 0.7598 | regressed |
| 4× weight on small-region images | 0.4564 | 0.7566 | regressed |
| Low LR 1e-5 + frozen BN statistics | 0.4984 | 0.7788 | selected, tested once |
| … + sampling without replacement | 0.4985 | 0.7785 | tie |

The selected low-LR/frozen-BN candidate changed test small-region F1 from 0.4935 to 0.4969 and inpainting F1 from 0.7968 to 0.7983. Its validation gain (+0.0017) has a family-bootstrap 95% interval of [-0.0014, +0.0048], so it is not a reliable improvement.

**Error analysis (final model, inpainting).** The median per-image F1 is 0.895, but 6.9% of images score below 0.3. Masks smaller than 5% of the image reach only F1 0.49 and account for 8.2 of the 20.3 missing F1 points. F1 rises with region size: 0.68 / 0.76 / 0.87 / 0.92 across area bins. By generator, inpainting F1 is SDXL 0.839 > SD 0.795 > FLUX 0.756.

![Per-image pixel F1 vs. tampered area](Ani_detector/result/AniDec/figures/error_analysis/f1_by_area.png)

### Conclusions

> What can you conclude about the effectiveness of your proposed approach and design decisions? Support your conclusions by referring to experiment tables/plots.

- **AniDec beats the RGB baseline, and the gap is significant.** Its test F1 is 0.023 higher (Table 1). A paired bootstrap over 1,120 original-work families gives a 95% interval of [0.019, 0.028] for the gap, which excludes zero. The largest practical gain is fewer false alarms on human art: the real-image FPR drops from 8.2% to 2.1%, and to 1.1% on Pixiv.
- **The gain comes from partial edits and wild images, not full generation.** On fully generated images, the plain ResNet already reaches 0.998 AUC (Table 2). The baseline falls behind on local inpainting (F1 0.947 vs. 0.990) and on Pixiv works (0.905 vs. 0.948), where a small repainted area or an unknown generator leaves weaker global cues. This supports the frequency-split, localization-aware design.
- **Localization design choices each helped.** The edge-weighted BCE + Dice fine-tune added 2.7 F1 points and the MaskRefiner 0.5 more (Table 3), without changing detection. Pixel AUC barely moves (0.957 → 0.958): the gains come from sharper masks, not better ranking of pixels.
- **Against the proposal targets:** detection F1 0.991 (target ≥ 0.90) and source macro F1 0.992 (target ≥ 0.80) are met. Localization IoU on inpainting images is 0.714 and misses the 0.75 target; it is 0.861 when text-to-image images are included. Small regions are the main weakness (figure above). Re-training only the localization path with small-region re-weighting, a lower LR with frozen BN, or broader data coverage did not reliably fix this (Table 5). We suspect the limit is in the frozen backbone features rather than in the decoder's training recipe, but have not verified it.
- **Remaining limits.** Pixiv AI works from unknown generators are detected at 90.7%, lower than our three known generators (≥ 98.5%). FLUX inpainting is the hardest to localize. All results come from a single training seed.

### Experimental Thoroughness and Innovation

> If you believe your experimental process was especially thorough or innovative in some way, explain. This explanation is needed to score more than "average" for the experiments component.

- **Strict validation/test separation.** Every checkpoint, threshold and experimental candidate was chosen on validation, and the selection was recorded before any test run. The baseline recipe, budget and selection rule were registered before training. Only one new localization candidate was ever tested.
- **Statistical testing at the right level.** Confidence intervals use a paired bootstrap that resamples whole original-work families (a source image with its six derived images), so correlated images are not counted as independent evidence.
- **Honest metric scope.** Localization is reported on inpainting images only, because the all-AI average is inflated by trivial all-ones masks. Source attribution excludes Pixiv AI works whose generator is unknown. We also report a majority-class reference, since 80% of test images are AI.
- **Diagnosis beyond the headline number.** Per-image error analysis by region size, generator and failure mode (good, over-, under-segmented, missed) identified small regions as the main weakness. We then ran targeted experiments on it: a sampling-weight A/B test, a post-hoc BatchNorm-statistic swap that ruled out BN drift as the cause, and an equal-budget with- vs. without-replacement comparison. We report them even though they did not produce a reliable gain.

---

## 5. Video

> **Put your link here (e.g. to YouTube or drive). Make sure it's publicly viewable.**

_TODO_

---

## 6. Acknowledgments / Attribution

### Link to your code (required!!)

https://github.com/Feiyang0102sso/CS441-final-project-AniDec

### Link to your data

> Can be a GitHub page or repo. If data is private, link to a data card type document instead.

https://drive.google.com/drive/folders/1d-Eg80uDVAQGKUf0017fU5gxXqtykp0I?usp=sharing

### External citations or resources

**Pretrained backbones used by AniDec**

- SegFormer MiT-b3 (ImageNet pretrained, low-frequency branch): Xie et al., *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS 2021. https://github.com/NVlabs/SegFormer
- ConvNeXt-Tiny (ImageNet pretrained, via timm `convnext_tiny`, high-frequency branch): Liu et al., *A ConvNet for the 2020s*, CVPR 2022. https://github.com/facebookresearch/ConvNeXt, https://github.com/huggingface/pytorch-image-models

**Other resources**

- Baseline: ResNet-18 (He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016), torchvision ImageNet-1K V1 weights.
- Real images: Danbooru via `deepghs/danbooru2024-sfw` (https://huggingface.co/datasets/deepghs/danbooru2024-sfw); Pixiv (https://www.pixiv.net) through pixivpy3.
- Data pipeline models: InternVL3-2B (https://huggingface.co/OpenGVLab/InternVL3-2B-hf), Grounding DINO (https://huggingface.co/IDEA-Research/grounding-dino-base), SAM 2.1 (https://huggingface.co/facebook/sam2.1-hiera-large), Stable Diffusion 1.5 and its inpainting model, SDXL 1.0 and SDXL inpainting 0.1, FLUX.1-dev and FLUX.1-Fill-dev, PickScore (https://huggingface.co/yuvalkirstain/PickScore_v1).
- Compute: Illinois ICRN server (NVIDIA A100 MIG 2g.20gb) for AniDec training; an RTX 5070 Laptop GPU for the localization experiments.

### Group member contributions

- **Feiyang Wu:** built the data pipeline, scraped and filtered the Pixiv real and AI subsets, designed and trained the main AniDec model through all three stages, wrote the evaluation and error-analysis scripts, and built the demo app.
- **Lezhi Fu:** ran the localization fine-tuning experiments, trained and evaluated the RGB ResNet-18 baseline with the paired significance test, wrote the split audit, built the reproducible Windows demo setup, and documented the setup and results.

### Contribution balance

> Did group members contribute roughly equally or unequally? If unequally, explain and specify whether one member went above and beyond, or someone contributed less than agreed or expected.

**Roughly equal**
