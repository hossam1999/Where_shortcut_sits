# A74 — pre-registered location test on HIBA and MSKCC (LOC-CONF-20261222-v1)

Registered by the author on 2026-12-21 (UTC), before any location render, location feature, fit or score exists on either dataset. This file
is the registration of record. After the first fit it is not edited; later facts go to `STATUS.md` in this folder.

## 0. What was known when this was written
- The training-position × test-position interaction of the masked classifier was found on BCN20000 (+0.450 [0.417, 0.487]) and
  PAD-UFES-20 (+0.407 [0.352, 0.461]) in reused data (`results/extensions/overnight_20261221/csv/p0_binary_a11.csv`). Those two are
  exploratory and are **not** part of the family below.
- Clean images of HIBA and MSKCC **have been used**: A73 Step 3 scored clean test images of both, for vF-img-PD, the PanDerm-L probe and
  DermLIP models. T4 was never run on them. **No mark was ever drawn on them and no location quantity was ever computed.**
- So this is a confirmatory test of a fixed hypothesis on two new cohorts. It is not a test on never-seen images; every report says so.
- PanDerm's paper lists neither HIBA nor MSKCC among its pretraining sources. Its in-house sources cannot be checked.

## 1. Question and hypothesis
Does masking stop protecting when the mark was inside the lesion during training, on two further dermoscopy cohorts?

For a fixed masked classifier, **location loss = AUROC(disc outside) − AUROC(disc inside)** under reversed assignment.
**Interaction I = loss(classifier trained with the disc inside) − loss(classifier trained with the disc outside).**

- **H1 (primary, one per dataset, k = 2):** I > 0 for the masked classifier A1.
- **H2 (secondary, k = 2, gatekept: tested on a dataset only if its H1 passed):** loss(A1 trained inside) − loss(T4) > 0.

## 2. Data
- PanDerm's archive files as in Step 3: HIBA 1,635 images, MSKCC 8,984. Label `binary_label` (melanoma vs other). **The released splits
  are not used** (239 of 628 HIBA patients and 388 of 5,551 MSKCC patients appear in more than one split).
- **Exclusions, applied in this order, label-free, before anything is rendered:**
  1. `image_type` is not dermoscopic (exact values are listed first; case-insensitive "dermoscopic" is kept). If `image_type` is missing
     for more than 20 % of a dataset, stop that dataset and ask the author.
  2. Any image whose ISIC ID is among the 2,594 ISIC 2018 Task 1/2 images or in the ISIC 2019 training set: earlier project data, and the
     lesion U-Net's training source. `s3._isic_ids()` reads image folders and returns too few IDs if a folder is missing, so the run must
     assert, before excluding anything, that MSKCC (8,984 images) matches 1,726 images of the first list and 1,907 of the second, and HIBA
     matches none (`results/final/datasets.md`). If the folders are gone, take the IDs from the official ISIC ground-truth CSVs.
  3. Byte-identical files: keep the first by image ID. If copies carry different labels, drop all copies.
- **Groups:** `patient_id`; an image without one is its own group. Groups that shared a byte-identical file are merged.
- **Folds:** `StratifiedGroupKFold(5, shuffle=True, random_state=20261222)`, stratified by label. For k = 0–4: test k, validation (k + 1) mod 5,
  training the other three. Every eligible image is tested once.
- **Support rule:** each test fold needs ≥ 15 melanoma images after feasibility (section 3). Otherwise that dataset stops as "insufficient support";
  the family stays k = 2.

## 3. Images, masks, disc
- **One path for every version.** Each image is decoded to RGB and, only if its longer side exceeds 1,024 px, downscaled once (LANCZOS) to 1,024.
  Clean, disc and neutral versions all start from this same array. Cached Step 3 features are **not** reused, so no version can differ by pipeline.
- **Lesion mask:** the shared lesion U-Net `unet_resnet34_384.pt` with P27's procedure (224 grid, flip average, threshold 0.5, largest component).
  An empty mask makes the image ineligible (no full-frame fallback here).
- **Disc:** `P27.render`: black, diameter 27 px on the 224 grid. Placements from `find_best_placements_for_mask(mask, image_id, [0, 1], 27, 27)`.
  Feasible = achieved ≤ 0.02 outside **and** ≥ 0.95 inside. Only feasible images enter any arm or test.
- **Assignment:** `presence_vector(ids, y, seed 0, env)`; training and validation `train_corr` (90 % / 10 %), test `test_rev` (10 % / 90 %).
  The same images are marked at both positions.
- **Neutral fill:** the same disc in `MEAN_RGB`, on the marked test images only.
- **Render audit, 0 tolerance:** no pixel outside the drawn footprint may differ from the clean array, on every rendered image.

## 4. Classifiers (existing code; PanDerm-L features, no new model)
| Name | Definition | Trained on |
|---|---|---|
| **A1-in** | `ablate.Arm("A1")`: masked view only, no erasure | disc inside |
| **A1-out** | the same | disc outside |
| **T4** | `stages.fit8("T4")`: whole-image W blocks, clean + inside + outside views, within-class LEACE, consistency penalty | all three views |
| T0 (descriptive) | `stages.fit8("T0")` | correlated single view |

- **Erasure flag for T4:** disc presence only. Neither dataset has artifact flags.
- **Grids and ties, unchanged:** A1 α ∈ {0.5, 1}, C ∈ {0.3, 1, 3, 10, 30}, by validation AUROC at its own training position. T0 / T4 C as above, T4 λ ∈ {0.01, 0.1, 1}, by the
  mean of inside and outside validation AUROC. Ties: smaller α or λ, then smaller C. Grid-failure rule: a failed setting is never chosen; an arm stops if more
  than half of its grid fails.
- Fits run on the CPU in float64 with 4 threads, CUDA hidden. Test data never enter selection.
- Each frozen classifier is scored on the same test images: disc outside, disc inside, clean, and (A1-in only) neutral inside and outside.

## 5. Analysis
- **Estimate:** AUROC per fold, then the equal-weight mean of the five folds, then the losses and I.
- **Bootstrap:** 10,000 paired draws, seed 20261222. Patient groups are resampled within each test fold, with shared weights for every classifier and
  position. A draw with a single-class fold is undefined. At least 9,900 valid draws are needed, otherwise no verdict.
- **H1 passes on a dataset if the lower end of its 97.5 % percentile interval is above 0.** H2 uses the same rule and level. k is never reduced.
- **Overall wording, fixed now:** both datasets pass H1 → "the interaction was confirmed in two further cohorts"; one → "confirmed in one of two"
  (both named); none → "not confirmed". A dataset stopped by a rule counts as not confirmed, with the reason.
- **Informativeness:** if A1's clean AUROC (either classifier) has a 95 % interval reaching 0.5, that dataset is also reported as "uninformative".
- **Descriptive only, no verdict:** every AUROC with 95 % intervals; both losses; T4 and T0; black vs neutral inside for A1-in; clean scores; balanced
  accuracy, sensitivity and specificity at 0.5; per-fold values of I; counts at every exclusion step.

## 6. Checks before any test score
1. **Code parity:** if the PAD-UFES-20 features still exist, the new scoring code must reproduce the PAD interaction 0.40653 and losses 0.41721 and 0.01068
   (each within 0.005). If they do not exist, record that and rely on the tests.
2. **Synthetic tests:** patient separation; same marked images at both positions; I = 0 when both classifiers are identical; sign of loss and I on a made-up
   example; shuffling test labels changes no chosen setting.
3. **Outside disc removed by the mask:** report the share of A1 test inputs that differ between clean and disc outside, and the largest feature difference.
4. **Freeze:** all chosen settings, fold and exclusion hashes and counts are committed and pushed, and the push verified, before the test script runs. The test
   script runs once per dataset behind a start marker.

## 7. Rules
- Both datasets are scored whatever the first one shows. No other dataset, encoder, disc, exclusion or grid is tried after a score.
- Failures and nulls are reported in the same table as passes.
- Row label: "pre-registered" for H1 and H2, "*" for everything else. The earlier BCN and PAD rows keep their own label.
- No diagnosis-level, clinical or patient-benefit claim follows from this test.
- Only aggregates are committed. Images, masks, features and per-image predictions stay private.

## Addendum 1 — 2026-12-22 12:55 UTC (author's decision; no A74 render, feature, fit or score exists)
- **Rule.** After the exclusions of section 2, groups that share a lesion ID are merged as well (transitively), in addition to groups that share a byte-identical file. The folds are then rebuilt
  with the same function and seed (`StratifiedGroupKFold(5, shuffle=True, random_state=20261222)`), and the support check and everything that depends on the folds is done on the new folds.
- **Reason.** 2,030 of the 7,064 MSKCC images left after the exclusions have no `patient_id`; each was its own group. Images of one lesion could therefore fall in different folds.
- **Source.** `lesion_id` in the released tables. ISIC's public metadata (no login) gives the same `lesion_id` and `patient_id` for all 8,342 images.
- **Counts, after the exclusions.**

| | HIBA | MSKCC |
|---|---|---|
| Images | 1,278 | 7,064 |
| Images without a patient ID | 0 | 2,030 |
| of these, with a lesion ID / with neither | 0 / 0 | 953 / 1,077 |
| Images with a lesion ID (lesion IDs) | 1,278 (1,200) | 2,758 (2,288) |
| Lesion IDs in more than one group (images) | 0 (0) | 2 (5) |
| Lesion IDs in more than one fold (images) | 0 (0) | 2 (5) |
| Groups before / after | 587 / 587 | 3,951 / 3,948 |
| Lesion IDs in more than one group or fold after | 0 | 0 |

- **Effect on the folds.** HIBA: unchanged. MSKCC: the seeded function returns a new partition of the merged groups; 4,606 images change fold.
- **Limit.** 1,077 MSKCC images have neither ID, and a patient's other lesions cannot be linked through a lesion ID. Patient separation therefore cannot be guaranteed for images without a patient ID.
  Reports say "groups", not "patients", and give the number of images without a patient ID.
- Everything else stays as registered.
