# MILK10k with T4-11: private registration (append-only; outside Git)

- **Registration ID:** MILK-T4-20261220-v1
- **Frozen:** 2026-12-20, about 15:05 UTC, before any image processing, feature extraction or fit.
- **Authorization:** Hossam: "Plan it" → "Approve download" → "Start after P1".
- **Data:** the six official MILK10k files from isic-archive.s3.amazonaws.com/challenges/milk10k/, hashes in SHA256SUMS. Licence
  CC-BY-NC, research use.
- **Code:** `<WORKSPACE>/milk10k_v1/milk.py` and `test_milk.py` (3 / 3 pass). Kit `bench.py` / `adapters.py` are unchanged
  (fingerprint ab951ebe…). HEAD dab7726.

## Design (as PLAN.md; no alternatives)

**Images.**
- Masks: the shared lesion U-Net (P27.masks), applied to both modalities.
- Disc placement and feasibility: the P26 / P27 rule. Inside overlap ≥ 0.95; outside overlap ≤ 0.02; disc of 27 px on the 224 grid.
- Renders: P27.render, feasible training images only, with a render audit (0 pixels changed outside the disc).
- Features: PanDerm-L W blocks via pdfeat (8-view mean).

**Method: T4-11**, the T4-9 method with K = 11.
- The training unit is the image: a triplet if feasible, otherwise a clean singleton. Modality is not an input.
- Within-class LEACE on synthetic disc presence plus MONET hair, gel / water drop and skin markings / pen ink. Each flag is binarized
  at ≥ 0.5; the existing eligibility rule applies; the presence column is required.
- Per-block standardization and unit norms; L2 penalty; consistency penalty.

**Grid and selection.**
- Grid: C ∈ {0.3, 3, 30} × λ ∈ {0.01, 0.1}.
- Validation: 5-fold StratifiedGroupKFold on training images (y = class, groups = lesion; shuffle, random state 0).
- Selection: mean fold macro F1 at lesion level, under the official ≥ 0.5 rule with the registered encoding.
  - A setting counts only if it converges in all 5 folds.
  - Ties go to the smaller λ, then the smaller C.
  - The run stops if a majority of settings fail.

**Final model.** Refit on all 5,240 training lesions with the selected setting. Its state sha256 is sealed before the test prediction.

**Test.** The 479 lesions are predicted once. Each lesion's probability is the mean of its two images' softmax probabilities.

**Submission encoding:** argmax class → max(p, 0.5); every other class → min(p, 0.499).

**Submission CSV:**
- Header: lesion, AKIEC, BCC, BEN_OTH, BKL, DF, INF, MAL_OTH, MEL, NV, SCCKA, VASC.
- 479 rows; exactly one class ≥ 0.5 per row.

**Not used:** metadata (age, sex, site, skin tone), clinical MONET concepts, threshold or encoding search, ensembles, external data
beyond frozen PanDerm-L, and any test-set information.

**Reported:**
- the leaderboard value, exactly as returned after Hossam uploads;
- out-of-fold macro F1 with a lesion bootstrap 95 % interval (10,000 draws, seed 20261220). It is optimistic because the setting was
  selected on the same folds.
- per-class F1;
- the feasibility table by class × modality.

**Stops:** unsafe zip paths, missing images, render audit failure, an ineligible presence column, majority grid failure, seal mismatch,
an invalid CSV, budget or time. No rescue or second submission strategy without a new authorization.

## Budget

- **Gate:** spend + forecast + max(1, 15 %) ≤ 25 before each stage.
- **Fixed end:** 2026-12-20 22:00 UTC.
- **Forecast:** ≤ 3.5 h of compute after Priority 1.
