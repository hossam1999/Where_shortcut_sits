# v14 — Matched-reference local correction of the v13 G+L base (registration)

Registered 2026-12-16 (UTC time in the commit; A72 amendment 11). It follows the author's research brief "V14 | Comparing lesions
with similar whole-image appearances" and its prototype `V14_Prototype.zip` (sha256 `b1c2fbd3…f5ec`; `v14.py` `5bfa4e25…2ebf`,
`test_v14.py` `e23550cf…ea12`, `audit_v13.py` `d3403359…809`). The author uploaded the brief as the next version, under their
standing instruction to pursue solutions in parallel.

## 0. Disclosure (strongly adaptive)

- **v14 was designed after v13's test results were seen.** That includes the test accuracy of the base it builds on: v13 G+L tuned
  scored HAM 1,386 / 1,503 and PAD 379 / 461, and was then audited descriptively on the saved test predictions. The brief's
  planning numbers (fixes / breaks, a 3 : 1 upper bound) are test-derived.
- Also seen: every v8, v8L, v9, v11 and v13 test score, and the DermFM-Zero-Open reference.
- Not seen: any v10 or v12 test score.
- Consequence: any v14 result on the reused E7 HAM / PAD test sets is **adaptive benchmark evidence**, not confirmatory. A
  confirmatory claim needs independent data.
- **The base saw shared groups.** The E7 splits share groups between training and test: PAD has 201 of 404 test patients and 155
  lesions in training; HAM has 553 of 1,437 test lesions in training. v14's reference step excludes the query's group from the bank,
  but that cannot undo exposure in the fitted base.

## 1. Inputs (pinned)

- **Loaders:** `scripts/replication/v13/v13.py` (`task_data`, `fit`, `proba`), reviewed for import side effects: it creates only
  directories under `/workspace/data/v13` and `results/v13`, and no marker is written on import.
- **G:** DermFM-Zero-Open 1,024-d pre-head embedding (v13 registration §2–3; weights sha256 83f498e3…).
- **L:** the E7 local block, 7,168-d, in the order PanDerm-L masked | PanDerm-L ring | DermLIP PanDerm-B masked | ring.
  - HAM: v8 cache on manual masks.
  - PAD: re-extracted on E7 pixels with U-Net masks; no P27 JPEG cache is used.
- **Excluded:** v13's R, new encoders, and metadata predictors.
- **Groups:** HAM uses `lesion_id` (HAM_clean metadata). PAD uses `patient_id`; the `PAT_<id>` keys match the PAD-UFES metadata for
  2,298 / 2,298 images. IDs are used only for grouping and exclusion.
- **Base (unchanged):** v13's frozen G+L tuned fits (HAM α 1, C 10; PAD α 1, C 1), loaded from the frozen model files (sha256s are
  recorded in `results/v13/frozen.json`).
  - Parity: the validation accuracy of the loaded model must equal v13's logged value exactly.
  - At scoring, its test probabilities must equal v13's saved predictions (max |Δ| < 1e-9).

## 2. Method (the prototype, unchanged in its numbers)

1. **Cross-fit on training rows only.**
   - Training rows are sorted by image key and split by `StratifiedGroupKFold(5, shuffle=True, random_state=14)` on the groups.
   - For each fold, the base is refit on four folds (same α, C) to predict the fifth. The bank and its normalisation come from those
     four folds.
   - Class coverage and fold assignments are recorded.
2. **Retrieval normalisation.** Five blocks (G, PM, PZ, DM, DZ). Each is standardised with bank means and SDs (floor 1e-6), then
   L2-normalised.
3. **Matching.**
   - Take the top-2 base classes a and b. For each, find the nearest 16 distinct bank groups by G cosine, excluding the query's group.
   - Candidate cross-class pairs have |Δ similarity| ≤ 0.025. Order: largest minimum similarity, then smallest gap, then stable order.
   - Choose greedily up to 5 pairs with no repeated group. With fewer than 3 pairs, the base is kept.
4. **Evidence.**
   - For each pair and each encoder: local cosine to the b reference minus to the a reference, averaged over the two encoders within
     a view.
   - Take the median over pairs, separately for the masked and ring views.
   - If the two medians differ in sign, evidence is 0; otherwise it is the signed smaller magnitude.
5. **Strength.**
   - s is the median non-zero |training evidence| (floor 1e-6).
   - Corrected margin: log(p_a / p_b) − β·tanh(evidence / s), with β ∈ [0, log 3].
   - β is fit on out-of-fold training cases whose label is a or b, minimising mean binary log-loss plus 0.002·(β / log 3)².
   - The update is symmetric on the two logits, followed by softmax; there is no class-specific gate.
6. **Validation and test queries** use a bank of all training rows, with the query's group excluded.

## 3. Arms and controls (each control's strength fitted on the same training folds; none may be promoted after scoring)

| Arm | Definition |
|---|---|
| **v14** | matched pairs + agreement rule (above) |
| control: unmatched retrieval | same 16-nearest candidate lists per class, paired by rank with no similarity matching (≤ 5 pairs) |
| control: matched, views averaged | matched pairs; evidence = mean of the masked and ring medians, with no agreement condition |
| G+L tuned | the base (v13), unchanged |
| G | v13 G (saved predictions) |

The brief's spatially shuffled mask and within-class shuffled reference negative controls are **not run** (scope); this is stated
in the report.

## 4. Feasibility screen (validation only) and stop rule

- On each dataset's validation rows, compare with the identical base. Log β, s, helped / hurt / changed / inactive counts, the
  number of queries with fewer than 3 pairs, and per-class accuracy (`results/v14/screen.csv`).
- **If β = 0, or no validation decision changes, on either dataset,** the pilot gives no support for the mechanism there, and v14
  is **not test-scored**.
  - In that case its test output would equal G+L, whose test results are already known.
  - It is recorded as unrun, and no other design is substituted.
- If the screen passes, `results/v14/frozen.json` is written and pushed before any v14 test prediction. It contains β, s, the code,
  the reference keys, the groups, the base model hashes and the base choices.

## 5. Decisions (T2 HAM 1,503, T3 PAD 461; paired bootstrap, 10,000 shared draws, seed 20261215, HAM lesion / PAD patient clusters)

- **Primary (brief):** v14 vs the reproduced official DermFM-Zero-Open probe on HAM and PAD.
  - Holm over the two two-sided tests; positive change and adjusted p < 0.05 are required on both.
  - Output `V14_PRIMARY_SUCCESS` or `V14_PRIMARY_NOT_BEATEN`.
- **Thesis rule (pre-existing; its own family):** v14 vs both reproduced DermLIP probes on HAM and PAD, Holm over 4; all four must
  be beaten.
- **Attribution:** v14 vs the identical G+L base on both datasets, Holm over 2. A win over Open without a gain over G+L supports the
  base, not the correction.
- **Reported:** effect sizes, 95 % CIs, raw and adjusted p, both discordant counts, all controls vs every comparator, calibration
  (ECE, Brier), per-class recall, and the share of active corrections.
- **Location** (E5 PAD / E2 BCN on the separate protocol) runs only if both the primary and the thesis rule succeed and the author's
  rules allow it. Otherwise it is unrun, with no mitigation claim.
- **PAD grouped assessment** (the v13 §6.5(a) folds; base selection repeated inside each training partition; separate grouped
  validation) is secondary. It runs only on the author's go-ahead, which is pending for v13's.

## 6. Budget

Five extra base fits per dataset (cross-fitting), plus retrieval on training, validation and test rows. Threads are capped at 4.
The cumulative US$20 cap stands (about US$5 spent at registration).
