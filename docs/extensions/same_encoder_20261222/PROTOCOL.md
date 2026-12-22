# A78 — T4's training method on the competitors' own encoders (SAMEENC-20261222-v1)

Registered by the author on 2026-12-22 (UTC), before any test score of A75 (CPT) or A77 (ISIC 2019) exists and before any feature, fit or score of this study. Registration of
record; not edited after the first fit on real labels. Later facts go to `STATUS.md` here.

## 0. Why, and what was known when this was written
- T4 uses PanDerm-L, a dermatology ViT-L/16. CPT (ICML 2024) uses a ViT-B/16 pretrained on ImageNet-21k, EPVT (MICCAI 2023) a ViT-B/16 pretrained on ImageNet-1k. A win of T4 over either could come
  from the encoder alone. This study gives T4's training method the competitor's own pretrained encoder.
- Known: T4 with PanDerm-L on the ISIC 2018 trap sets (mean 0.690; refit 0.6885); our EPVT runs (bias 1, 0.696); the published numbers; CPT's and some of A77's **validation** scores. Not known: any CPT test score, any A77 test
  score, any T4 score with these two encoders.
- Both benchmarks have been used in this project. Every row is marked "*".

## 1. Questions (family of two, 97.5 % intervals)
- **E1:** T4 on CPT's encoder − our CPT; ISIC 2018 trap sets, mean over the five splits.
- **E2:** T4 on EPVT's encoder − our EPVT; ISIC 2019 trap set, bias 1, split 1.

Everything else is descriptive with 95 % intervals.

## 2. Encoders
| Name | Weights | Used against |
|---|---|---|
| B21k | ViT-B/16 ImageNet-21k, the exact file of A75 (`ViT-B_16.npz`, md5 checked there) | CPT |
| B1k | torchvision `ViT_B_16_Weights.IMAGENET1K_V1` (`vit_b_16-c867db91.pth`; the file's hash prefix is checked) | EPVT |

- Both stay **frozen**, as T4 keeps PanDerm-L frozen. CPT also keeps its encoder frozen and trains prompts inside it. **EPVT trains its whole encoder**; T4 here starts from the same weights but does not. E2 is therefore
  a comparison from the same pretrained weights, not with the same final encoder. EPVT's trained checkpoints are not on this machine and are not retrained.

## 3. Features: only the encoder changes
- T4's four blocks, moved to 12 layers: mean patch token after blocks 8, 9 and 11 (PanDerm-L: 15, 18 and 21 of 24, halved and rounded up), taken as in `pdfeat.py`, and the class token after the final
  normalisation, which is the feature CPT and EPVT classify. Four blocks of 768. Mean over the same 8 views (`v17feat.views`).
- Input: the same image arrays as T4 with PanDerm-L. ISIC 2018: P16's 224 px images and disc renders of A75 step 4. ISIC 2019: the arrays, masks, placements and disc renders of A77. Resize to 224 × 224 without a
  crop where the array is not already 224 px, then ImageNet mean and standard deviation.
- Same originals, exclusions, artifact labels, disc assignment and splits as T4 in A75 and A77. Test images are unmodified and complete.

## 4. Classifiers
On each encoder: **T4**, T3 (T4 without erasure) and N0 (plain classifier, clean images only), defined as in A77 section 4 and fitted with the existing code.
- **Selection on validation only,** per split: C ∈ {0.3, 1, 3, 10, 30}, λ ∈ {0.01, 0.1, 1}; T3 and T4 by the mean of the inside and outside validation AUROC, N0 by clean validation AUROC; ties and grid failures as in A77. PanDerm's chosen settings
  are not carried over.
- No other layer set, pooling, view count, grid, arm or encoder is tried, whatever the result. No fine-tuning.

## 5. Analysis
- **E1:** T4's one run per split against CPT's three seeds (variant P): AUROC per seed, averaged over seeds, then over splits. Same estimator, weights and seed as A75 section 5; 10,000 paired draws.
- **E2:** as A77's Q1: EPVT's five saved seeds crossed with lesion groups; seed 20261225; 10,000 draws; the image-level version beside it.
- At least 9,900 valid draws, else no verdict.
- **Wording fixed now** (X = CPT or EPVT):

| 97.5 % interval of T4 − X | What may be written |
|---|---|
| above 0 | "With X's own pretrained encoder, T4 still exceeded our reproduction of X" |
| includes 0 | "With X's own pretrained encoder, T4 and our reproduction of X were not separated"; the advantage of T4 with PanDerm-L is then described as that of the encoder and the method together |
| below 0 | "With X's own pretrained encoder, our reproduction of X exceeded T4"; the paper says that T4's lead depends on the dermatology encoder |

- If CPT fails A75's reproduction gate, E1 concerns our implementation only and supports no claim against the paper.
- **Descriptive "*" rows:** per split AUROC of every arm; T4 with PanDerm-L − T4 on the ViT-B (what the encoder adds), paired, from the saved predictions of A75 and A77; T4 − T3 and T4 − N0 on each encoder; T4 on B1k against the published 0.746, unpaired;
  test images whose lesion is not in training (ISIC 2019); balanced accuracy, sensitivity and specificity at 0.5.

## 6. Always stated with the results
- T4 uses artifact labels, lesion masks for its training views and 8 views per image. CPT uses one artifact label and one view; EPVT uses artifact labels as domains and one view.
- For ISIC 2018, T4 sees the centre square of the photograph (P16's images) and CPT the whole photograph resized.
- Same pretrained weights do not make the methods equal in training cost or tuning.

## 7. Order and rules
- Tests → features, hashes pushed → selection → `choices.json` pushed and verified on the remote → each benchmark scored once behind a start marker → report. E1 is computed only after A75 has scored CPT, E2 needs only committed EPVT files.
- Both E1 and E2 are run and reported whatever A75, A77 or the first of them shows.
- Nothing already committed is recomputed: no CPT, EPVT or PanDerm-L T4 run. The three studies may run side by side; none may change another's files, choices or runs.
- Failures and nulls stand in the same table as gains. Only aggregates, code, tests, counts and hashes are committed.
