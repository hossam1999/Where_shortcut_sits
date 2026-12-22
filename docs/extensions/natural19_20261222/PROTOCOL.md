# A77 — T4 and the value of erasure on natural artifacts, ISIC 2019 trap sets (NAT19-20261222-v1)

Registered by the author on 2026-12-22 (UTC), before any T4-family feature, fit or score exists on these trap sets. Registration of record; not edited after the first fit on
real labels. Later facts go to `STATUS.md` here.

## 0. What was known when this was written
- T4's evidence on natural artifacts comes from one benchmark, the ISIC 2018 trap sets: 0.690 against 0.498 for our CBDebug reproduction; erasure (T4 − T3) added 0.232.
- The ISIC 2019 trap sets (Bissoto et al. 2022; the benchmark of EPVT, MICCAI 2023) **have been used in this project**: arms a–d, v7L and vF-img-PD were scored on split 1, bias 1 and 0.9.
  vF-img-PD, which shares T4's encoder and also erases artifact labels, scored 0.743 and 0.804. **T4 and its ablations were never run here.** So this is a new model on a used
  benchmark, and every row is marked "*".
- **EPVT is already reproduced and is not rerun.** Our five seeds: bias 1, 0.696 (published 0.746, read from Fig. 3a; gap 0.0497, just inside the 0.05 limit and within the ±0.005 reading
  error of it); bias 0.9, 0.775 (published 0.792). An older table of this project (`results/final/complete_rows/epvt.csv`) prints 0.786 for the last value; `third_party/epvt/SOURCE.md` (0.792) is correct.
- The two benchmarks are **not independent**: of the 975 test images of the ISIC 2018 trap sets, 770 are also in the bias-1 test set here and 727 in the bias-0.9 one.

## 1. Questions
- **Q1 (primary):** does T4 beat our reproduction of EPVT at bias 1, split 1?
- **Q2 (primary):** does erasure help again? T4 − T3 at bias 1, mean over splits 1–5.
- Family of two; both use 97.5 % intervals. Everything else is descriptive with 95 % intervals.

## 2. Data
- Trap sets: `alceubissoto/artifact-generalization-skin` @ 54b20fbcd53524616f64bb5b9237eebc2cb270b8, `trap_sets/{train,val,test}_bias_{b}_{k}.csv`. Used: bias 1, splits k = 1–5; bias 0.9, split 1.
  EPVT exists for split 1 only.
- Assert for split 1: train 12,359, validation 2,059, test 6,181 images (1,123 melanomas) at bias 1; test 6,154 (1,120) at bias 0.9; test IDs and labels equal
  `results/replication/epvt/arms/scores_test_bias1_0.9.csv.gz` (method EPVT). In every split, no image may be in two parts. A failure stops the study.
- Images: official ISIC 2019 training images. `*_downsampled` names map to the plain ID.
- **Artifact labels:** the eight columns dark_corner, hair, gel_border, gel_bubble, ruler, ink, patches, vasc, binarised at > 0.6 (Bissoto's rule, as in A41). These are **probabilities
  inferred by a classifier, not hand labels.** They are used for training images only. EPVT also uses these annotations, as training domains.
- The released splits are used unchanged, because EPVT was scored on them. Report how many test images share a `lesion_id` (ISIC 2019 metadata) with a training image, per split.

## 3. Images and disc views
- One path for every version, as in A74: decode to RGB, downscale once (LANCZOS) only if the longer side exceeds 1,024 px, then draw, then PanDerm's transform (resize 256, centre crop 224), W blocks, 8 views.
- Lesion mask, disc, placements, feasibility rule and render audit exactly as A74 section 3, with the U-Net recorded there. Training and validation images only.
- An image that is infeasible or has an empty mask leaves training and validation **for every arm**, so all arms see the same originals. Counts are reported.
- **Test images: unmodified, all of them, no mask, no artifact label, no exclusion.**
- Disc presence for the validation versions: `presence_vector(ids, y, 0, "train_corr")`, as T4's existing code.

## 4. Classifiers (existing code; frozen PanDerm-L features)
| Name | Training images | Erasure | Consistency |
|---|---|---|---|
| N0 | clean only | – | – |
| N1 | clean only | 8 artifact labels | – |
| T1 | clean + disc inside + disc outside | – | – |
| T2 | the same | artifact labels + disc presence | – |
| T3 | the same | – | yes |
| **T4** | the same | artifact labels + disc presence | yes |

- T1–T4 are `stages.fit8` unchanged. N0 and N1 use the same head class, normalisation and grid with the clean rows only. Label eligibility is the existing rule (`vf.eligible`).
- **Selection on validation only, separately per split and bias:** C ∈ {0.3, 1, 3, 10, 30}; λ ∈ {0.01, 0.1, 1} for T3 and T4. T1–T4 by the mean of the inside and outside validation AUROC (their existing rule); N0 and N1 by
  clean validation AUROC. Ties and the grid-failure rule as in A74. The validation sets carry the training bias; nothing else is available without using test data.
- No other arm, flag set, threshold, grid or encoder is tried, whatever the result.

## 5. Analysis
- Metric: AUROC on the test set. Split values are averaged with equal weight.
- **Q1:** T4 against EPVT's five saved seeds: mean over seeds of the paired AUROC difference; 10,000 draws of seeds crossed with **lesion groups** (`lesion_id`; an image without one is its own group).
- **Q2:** 10,000 paired draws; one weight per lesion group, shared across splits and arms (test sets of different splits share images). Splits are fixed. Report every split's difference.
- Bootstrap seed 20261224; at least 9,900 valid draws, else no verdict. The image-level version (P6's unit) is reported beside both.
- **Wording fixed now:**

| Contrast | 97.5 % interval | What may be written |
|---|---|---|
| Q1 | above 0 | "T4 exceeded our reproduction of EPVT" |
| Q1 | includes 0 | "T4 and our reproduction of EPVT were not separated" |
| Q1 | below 0 | "Our reproduction of EPVT exceeded T4" |
| Q2 | above 0 | "Erasure improved discrimination under natural artifact reversal in a second benchmark" |
| Q2 | includes 0 | "The benefit of erasure was not confirmed in the second benchmark" |
| Q2 | below 0 | "Erasure reduced discrimination in the second benchmark" |

- **Against the published number:** T4's split-1 AUROC is set beside 0.746, unpaired. "Above the published value" may be written only if it is ≥ 0.751 (reading error ±0.005).
- **Descriptive "*" rows:** all six arms at every split and at bias 0.9; T4 − EPVT at bias 0.9; T2 − T1; N1 − N0; T4 − N0; T4 − N1 (do the disc copies matter for natural artifacts?); the saved vF-img-PD, v7L and ERM values from
  committed files; T4 and T3 on test images outside the 2,594 ISIC 2018 Task 1/2 images; on test images whose lesion is not in training; AUROC per artifact group (test labels used for grouping only); balanced accuracy,
  sensitivity and specificity at 0.5.
- **Unbiased check:** T4, T3, N0 and EPVT's saved scores on `test_bias_0_1`, only on images that are in no training or validation file of that bias and split. Report the count.

## 6. Always stated with the results
- T4 uses a dermatology foundation model; EPVT uses an ImageNet ViT-B/16. Q1 compares complete methods, not their parts. Q2 and the N rows compare parts on the same features.
- The artifacts are real, but the trap sets choose images so that artifacts and diagnosis are strongly linked. This is a stress test, not clinical prevalence.
- PanDerm's stated public pretraining sources do not name ISIC 2019; its in-house sources cannot be checked.
- PanDerm's crop can remove marks at the image border, such as dark corners, before the classifier sees them. EPVT resizes the whole image.
- The benchmark had been used in this project, and it shares images with the ISIC 2018 trap sets.

## 7. Order and rules
- Data checks → features, with their hashes pushed → tests → selection → `choices.json` pushed and verified on the remote → every test set scored once behind a start marker → report.
- **May run beside A75.** Neither study may read, change, stop or restart the other's runs; no A75 result may influence A77 or the reverse.
- **No number that is already committed is recomputed**: EPVT, ERM, v7L and vF-img-PD come from committed files.
- Failures and nulls are reported in the same table as gains.
- Only aggregates, code, tests, counts and hashes are committed. Images, masks, features and per-image predictions stay private.
