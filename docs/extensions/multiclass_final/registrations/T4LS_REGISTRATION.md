# T4-9 on the lesion-disjoint BCN20000 re-splits: private registration (append-only; outside Git)

- **Registration ID:** T4LS-20261220-v1
- **Frozen:** 2026-12-20, about 14:55 UTC, before any fit or score.
- **Authorization:** Hossam, 2026-12-20: "Approve Priority 1". The comparison was chosen by Hossam as option 2: "go with option 2 with
  statistical confidence".
- **Status:** exploratory. The underlying datasets have been evaluated before. The completed benchmark results (T4B-20261220-v1) are
  untouched.

## Code

- **Runner:** `<WORKSPACE>/t4_ls_v1/t4ls.py`. **Tests:** `test_t4ls.py`, 2 / 2 pass.
- **Kit modules** (bench.py, adapters.py, <WORKSPACE>/t4_bench_kit/kit) are imported unchanged: fingerprint
  ab951ebe56786869400a958bd568e4969dc3534fdc153111ec989b5329116f89, as for T4B.
- **HEAD:** dab77260b47c291159533ba94faba1cc0df15d7d.
- **Hashes:** sha256 of runner and tests in `run_log.jsonl`.

## Design

**Splits.** P26 / E1 lesion-disjoint re-splits rs0–rs4: StratifiedGroupKFold(10, shuffle, random_state 0) grouped by lesion_id; test =
fold k, validation = fold k+1, train = the rest. These are identical to round 7 (`test7l.py` asserts the same test indices) and to E1
(test rows verified equal).

**T4-9.** Exactly the T4B method: `adapters.develop_bcn` unchanged.
- **Grid:** the original six settings, C ∈ {0.3, 3, 30} × λ ∈ {0.01, 0.1}. No grid extension.
- **Selection:** independently per re-split on its own validation fold by weighted F1. Ties go to the smaller λ, then the smaller C.
- **Training:** a training-only model. The feasible training originals form triplets; the infeasible ones are clean singletons.
- **Erasure:** presence plus the eligible BCN flags, using the existing rule.
- **Leakage guard:** any feature request for a test-fold image during development aborts.
- **Seal and scoring:** the five states are sealed by sha256 before any test scoring. Each test fold is scored once, on all of its images
  (1,241–1,242), whole image.

**Comparators (owner's option 2):**
- **Table values:** the existing round-7 lesion-disjoint values are kept as reported. PanDerm: weighted F1 0.651, BACC 0.409,
  AUROC 0.901. v7L: 0.654 / 0.516 / 0.910. Their per-image predictions no longer exist, so they are not recomputed.
- **Statistical confidence:**
  - T4-9 gets its own 95 % intervals.
  - The paired tests use the per-image predictions that exist on the identical folds: E1 R0 (PanDerm-L probe) and E1 R7 (v7L, the
    P1 implementation), from `results/v7l_p1/e1_scores.csv.gz`.

**Metrics:**
- **Primary:** weighted F1, the mean over the five re-splits.
- **Secondary:** balanced accuracy, weighted OvR AUROC, weighted AP, per-class recall and F1.

**Uncertainty.** A crossed re-split × lesion bootstrap.
- Each replicate draws 5 re-splits with replacement, then lesions with replacement within each drawn test fold. The metric is computed
  per drawn re-split and averaged.
- The draws are paired across arms: 10,000 draws, seed 20261220.
- **Primary family:** T4-9 − R0 and T4-9 − R7 on weighted F1, k = 2, Bonferroni 98.75 / 1.25 percentiles (97.5 % intervals). The other
  intervals are 95 % and descriptive.
- **At least 9,900 valid draws are required.**
- **Check:** E1's own lesion FoldBoot (seed 20261215) must reproduce E1's stored R0 / R7 intervals. T4-9 contrasts are reported beside
  it.

**Audit before development:**
- **Disjointness:** 0 lesions and 0 images may cross train / validation / test in any re-split, and the test folds must be disjoint.
- **Duplicates:**
  - exact duplicates by file sha256;
  - near-duplicates by pHash Hamming ≤ 2 (the docs/DATA.md cohort_groups rule) and by clean PanDerm-L feature cosine ≥ 0.99.
  - Cross-partition pairs with different lesion ids are reported per re-split. This is descriptive: no re-split and no exclusion.

**Verdict per comparator:**
- (a) Coverage: 5 folds, all images.
- (b) Point difference in weighted F1.
- (c) Adjusted lower bound above 0.
- "T4-9 improves on X" only if (c) holds. The round-7 table values have no paired test.

**Stops:** leakage, misalignment, label mismatch, failed majority of grid fits, non-finite values, seal mismatch, budget or time. No
rescue, no new candidates and no rerun of completed comparisons.

## Budget

- **Spend at registration:** about US$22.63, at US$0.1865 / h including idle time.
- **Forecast:** ≤ 3.5 h (about US$0.65).
- **Gate:** spend + forecast + max(1, 15 %) ≤ 25 before each stage.
- **Fixed end:** 2026-12-20 19:00 UTC (epoch 1797793200).

## Private paths

- **Output:** `<WORKSPACE>/data/extensions/t4_ls_v1`.
- **Record:** this folder.
- **Backup:** none (`/workspace` is not persistent).
