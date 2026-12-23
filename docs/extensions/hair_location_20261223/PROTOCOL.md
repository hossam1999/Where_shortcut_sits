# A79 — Does the location effect hold for real, naturally occurring hair? (HAIRLOC-20261223-v1)

Registered by the author on 2026-12-23 (UTC), before any fit or score of this study. Registration of record; not edited after the first fit on real labels. Later facts go to `STATUS.md` here.
This is the last planned experiment of the paper.

## 0. Why, and what was known when this was written
- The paper's main result (a masked classifier fails when the mark was inside the lesion during training) rests on a **drawn disc** in four cohorts. The question here is whether it holds for real hair in unaltered photographs.
- **Related results already seen** (DINOv2, `results/review2/`, `results/real/isic2019/`): masking helped more when natural hair lay outside the lesion than inside, difference +0.147; +0.154 after metadata matching; +0.253 for transplanted hair, of
  which a neutral paste reproduced +0.204. The effect vanished with the DermLIP encoder. The direction is therefore expected. **The training × test interaction below was never computed, and no PanDerm-L, erasure or T4 score exists on these hair groups.**
- ISIC 2019 images have been used throughout this project. Every row is marked "*".
- **Known confounder, found by a label-free count before registration:** lesions with hair inside are much larger than lesions with hair outside (median 47 % against 8 % of the image). The main design balances lesion size.

## 1. Questions (family of two, 97.5 % intervals)
- **H1:** interaction I > 0 for the masked classifier M0, where loss = AUROC(hair-outside test) − AUROC(hair-inside test) and I = loss(trained with hair inside) − loss(trained with hair outside).
- **H2:** with hair inside in training and test, erasure on top of masking helps: AUROC(M1) − AUROC(M0) > 0.

**Part B (descriptive, no verdict):** on the ISIC 2018 trap sets, does erasure on unmodified images alone (N1) match the full model T4, as it did on ISIC 2019 (A77)?

## 2. Images and hair groups (no pixel-mask download)
- ISIC 2019 training images and metadata as in A77. Label: melanoma against all other classes.
- Hair amount and position come from the committed table `results/replication/isic2019_artifacts/artifact_overlap.csv` (kind `hairmask`; Wegley et al. masks of **hair and rulers in one channel**, on the 224 grid with the project's lesion
  U-Net). An image without a row has no hair. Images with an ink mark are excluded.
- **Free:** hair area < 0.001 of the image. **Inside:** area ≥ 0.005 and at least 0.5 of it inside the lesion. **Outside:** area ≥ 0.005 and less than 0.1 of it inside. Everything else is unused. (The thresholds of `docs/PREREGISTRATION_ISIC2019_TRAPS.md`.)
- Expected counts, benign / melanoma: free 3,551 / 817, inside 4,507 / 1,502, outside 2,264 / 293. Assert them.
- Lesion masks: U-Net and procedure of A74 and A77. An image with an empty mask is excluded.
- **Folds:** `StratifiedGroupKFold(5, shuffle=True, random_state=20261223)` on lesion groups (`lesion_id`; images without one are their own group; byte-identical files merged). Fold k test, k + 1 validation, the other three training.

## 3. Training and test sets
- **Main design, size-balanced.** Strata: source (HAM, BCN, MSK, other, as in `src/wtss/data/isic2019.py`) × lesion area (cut at 0.05, 0.15, 0.30, 0.50). Inside every stratum and label the hair rate is fixed by maximum-size random subsampling, so **within each label, hair is
  independent of source and lesion size**. Each hair group is built separately, with its own free images.
  - Training and validation: hair on 90 % of melanomas and 10 % of the others. Reversed test: 10 % and 90 %. Correlated test: 90 % and 10 %. Clean test: every free image of the test fold.
  - The two training sets of a fold are cut to equal numbers of melanomas and of other images (seeded).
- **Second design, source-matched only:** `build_trap_envs` unchanged, plus a validation set built by the same rule. It allows comparison with the earlier DINOv2 result.
- Every classifier is scored on **both** reversed test sets. The images of a test set are the same for every classifier, so differences in difficulty between the two sets cancel in I.
- **Support rule (main design):** every training set at least 60 melanomas with hair, every reversed test set at least 20 melanomas and 60 others. If a fold fails, merge the two smallest area bins once. If it still fails, stop and report "insufficient support".

## 4. Classifiers (existing code, frozen PanDerm-L, W blocks, 8 views)
| Name | Image | Erasure |
|---|---|---|
| N0 | whole | – |
| N1 | whole | hair label |
| **M0** | lesion only | – |
| **M1** | lesion only | hair label |
| T4 | whole, clean + both disc copies | hair label + disc presence, with consistency |

- Masked images as in A1 (`mask_image`, mean fill), then exactly the same W-block pipeline as the whole image. All arms use the same head code as A77. Every arm is trained twice per fold: hair inside, hair outside.
- **Erasure label:** hair present or absent (the group label), training images only. No label or hair mask is used at test. Lesion masks are used at test by M0 and M1 only.
- Selection on the validation set of the same hair position: C ∈ {0.3, 1, 3, 10, 30}; T4 also λ ∈ {0.01, 0.1, 1}. Ties and failures as in A77. T4 leaves out training images without a valid disc place; its count is reported.
- **Part B:** N0 and N1 on the PanDerm-L features of A75's clean ISIC 2018 images (`cbd224`), its five splits, its natural artifact labels, C by validation AUROC. Compared with the saved T4 refit of A75. T4 is not refitted.

## 5. Analysis
- AUROC per fold, equal-weight mean over folds. 10,000 paired draws with one weight per lesion group shared across classifiers and test sets; seed 20261226; at least 9,900 valid draws, else no verdict. Part B uses A75's estimator and seed.
- **Wording fixed now:**

| Contrast | 97.5 % interval | What may be written |
|---|---|---|
| H1 | above 0 | "The location effect also appeared with naturally occurring hair" |
| H1 | includes 0 | "The location effect was not confirmed with naturally occurring hair"; the paper then limits its main claim to added marks |
| H1 | below 0 | "With naturally occurring hair the interaction was reversed" |
| H2 | above 0 | "Erasure improved the masked classifier when hair lay inside the lesion" |
| H2 | includes 0 or below 0 | "Erasure did not improve" or "Erasure reduced", respectively |

- **Over-correction check for H2:** if M1's reversed AUROC exceeds its correlated AUROC by more than 0.02, the text must say that erasure over-corrected and the gain is not called robustness.
- **Descriptive "*" rows:** every AUROC (reversed, correlated, clean) for each arm, training position and test position; I for N0, N1, M1 and T4; M0 − N0 with hair outside and inside, and their difference (the earlier crossover); N1 − M0 and T4 − M0 with hair inside; the whole
  analysis in the second design; the main design without images that have a dark corner (`mvig`); lesion-area balance (standardised difference between hair and free images, per label) before and after; per-fold I.
- **Part B:** T4 − N1 and N1 − N0, mean of five splits, 95 %. If the interval of T4 − N1 lies within ±0.02, "erasure alone matched the full model" may be written; otherwise the estimate and interval are given without that phrase.

## 6. Always stated with the results
- Hair is natural and unaltered, but the sets are selected so that hair and diagnosis are strongly linked. This is a stress test, not clinical prevalence.
- Hair can stand for site, age and sex. Source and lesion size are balanced; those three are not. Earlier work here found that removing the hair pixels closed less than half of the gap.
- The hair channel includes rulers. Its masks come from a published archive and were not checked by a clinician.
- The direction was expected from earlier results of this project.

## 7. Order and rules
- Counts and balance → tests → features, hashes pushed → selection → `choices.json` pushed and verified on the remote → each test set scored once behind a start marker → report.
- Nothing already committed is recomputed. No other threshold, bin, arm, encoder or artifact is tried after a score.
- Failures and nulls stand in the same table as gains. Only aggregates, code, tests, counts and hashes are committed.
