# A73 X2-C and conditional X2-D: exploratory registration (frozen before any real-data fit of either arm)

Status: **exploratory ("x")**. Designed after the X2 CBDebug audit, on data whose test results have already been seen. Authorized by the
author on 2026-12-20 ("I authorize X2-C and, only if it fails according to the attached protocol, X2-D").

- Brief: `X2_FINAL_AGENT.md`.
- Adapter: `X2_final.zip` (`last_arms.py`, `last_decision.py`, `test_last.py`), copied unchanged.
- The adapter's 14 synthetic tests pass.

## Disclosure

**Prior results known.**
- X2-A met its X2 criterion on PAD disc, BCN disc and BCN hair.
- On CBDebug, X2-A is far below T2 / T4 (clean AUROC 0.45 vs 0.69).
- The audit (`results/extensions/x2/x2_cbd_audit.csv`) found:
  - no label, mapping, alignment or split error;
  - training-to-test reversal of every natural-artifact association;
  - T2 / T4 erase disc presence and all seven natural flags.

**Consequences.**
- Both arms are post-audit and data-informed. X2-D is a conditional fallback.
- The Bonferroni adjustment cannot remove prior test reuse or conditional selection.
- Every table is labeled exploratory.

**Earlier work.** A search of the repository and private store found no earlier X2-C or X2-D (natural flags erased with LEACE on the C2 rows).
T2 / T4 are different designs (triplets, own frozen settings) and are historical comparators only.

## Arms

| arm | rows used to estimate LEACE | training flags | classifier rows | inference |
|---|---|---|---|---|
| X2-A (saved, "presence") | C2 single views | disc presence | C2 single views | whole-image features |
| **X2-C** (run first) | C2 single views | disc presence + eligible natural flags | C2 single views | whole-image features |
| X2-D (only if X2-C = `failed`) | all three cached training views (when a natural flag is eligible) | as X2-C | C2 single views | whole-image features |
| T2 / T4 (saved) | triplets | their own frozen flags | triplets | whole-image features |

**Fixed settings.**
- PanDerm-L W blocks (4 × 1024).
- `x2_run.leace_state`, shrinkage 0.1, before block standardization.
- PairHead with λ = 0.
- Each split's frozen C2 regularization `C` (`choices_p1b.json`; P6 extras `choices_p6.json`).
- X1 C2 view assignment (`x1.c_rows`).

**Not used.** Validation search, class weighting, tuning, pair penalty, location flag and threshold selection.

**Flag eligibility.** Decided once per split on the C2 rows (one row per original). A flag is kept only if each class has ≥ 3 training
originals with it and ≥ 3 without (`vf.eligible`; the adapter re-checks this). No test artifact or test outcome is used.

**Flag sources.**
- CBDebug: the seven trap-set flags.
- BCN: `common.flags`, with missing set to 0.
- PAD: none, so X2-C = X2-A (identity check only).

## Preflight (no real-label fit)

See `results/extensions/x2_final/x2cd_preflight.json`.

- **Result:** `ok` True, from preflight at 10:48 UTC. No real-label fit was run for X2-C or X2-D.
- **Alignment with saved X2** (PAD E5, BCN rs0–rs4, CBDebug split1–5):
  - test rows, labels and groups are identical;
  - intervention indicators are identical;
  - the C2 view counts equal the frozen counts;
  - the C2 training rows equal X2-A's stored rows (PAD / BCN; CBDebug rows are re-derived by the same deterministic `x1.c_rows`);
  - train / test overlap is 0 for both ids and groups.
- **Flags:**
  - presence is column 0 on every split;
  - natural flags are constant across the three views of each original.
- **Flag eligibility on the C2 rows:**
  - **CBDebug** (each split): presence, dark_corner, hair, gel_border, gel_bubble, ruler, ink.
    - `patches` is excluded: only 2 malignant training originals have it.
    - T2's triplet eligibility included `patches`, because it counted three views per original.
  - **BCN** (each split): presence, mvig_in_roi, mvig_any, inkmark_in_roi. None is excluded.
    - Missingness: 0 of 12,413 images lack a flag.
  - **PAD:** presence only, so X2-C = X2-A (identity).
  - The smallest class × value support among eligible flags is 29 originals (BCN rs3).
- **A9:** 4,392 recipients, 389 donors and 6,050 rows, as saved.
- **Resources:**
  - 129 GB memory available, 61 GB disk free.
  - Synthetic BCN-size fits: X2-C 21 s, X2-D 27 s.
- **Dry run.** The table builder ran on saved X2-A predictions relabelled, in scratch. There was no X2-C fit, and it reproduced X2-A's known
  values. Its output is not a preview of X2-C.

## Endpoints

1. **Primary per candidate.** CBDebug split1–5 clean AUROC and worst-position reversed-disc AUROC.
2. **Safeguards.** BCN E2 rs0–rs4 clean, reversed disc, and A9 transferred hair (real donor hair, transplanted).
   - These use the saved neutral and clean controls.
3. **Required identity checks.** PAD E5 clean and disc.
   - X2-C on PAD must reproduce saved X2-A to < 1e-9; this is checked in parity.
   - The overlapping HAM split stays excluded. No multiclass study.

**Fits and scoring.**
- One fit per split; every frozen view is scored with that head.
- No training or selection on hair.

**Statistics.**
- X1 `Ev`: 10,000 shared draws per endpoint, seed 20261215.
- Groups: image ids in CBDebug, lesion groups in BCN. Splits have equal weights.
- The worst position is taken per draw, per arm, before subtracting.
- Clean uses the inside / clean key after checking that both clean copies agree.

**Adapter rows** (`last_decision.summarize`): the candidate vs saved X2-A ("presence"), T2 and T4, plus X2-C for X2-D.

**Intervals.**
- The four possible CBDebug candidate − X2-A differences (two endpoints × two candidates): k = 4, Bonferroni 98.75 %. k stays 4 even if
  X2-D is skipped.
- Other rows: 95 %.
- Each required contrast needs ≥ 9,900 finite draws.

**Descriptive rows** (no decision):
- C2, T1, C0, T0, T3;
- balanced accuracy, sensitivity, specificity;
- worst supported label × artifact group (≥ 20) at 0.5;
- clean → test shifts;
- A9 donor-block leave-one-out and donor-cluster sensitivity;
- CBDebug within-artifact-count strata and Spearman correlation with the artifact count (diagnostics only: relying less on the artifact count
  does not make a classifier artifact-independent).

## Decision (adapter `last_decision.verdict`, unrounded; editorial thresholds, not equivalence tests)

- **failed:** a valid, complete score with either
  - a loss > 0.020 AUROC vs T2 on CBDebug clean or reversed, or
  - a loss > 0.010 vs X2-A on any BCN safeguard.
- **criterion met:** the point safeguards hold, and the adjusted lower bounds vs X2-A are > 0 on both CBDebug endpoints.
- **inconclusive:** the point safeguards hold, but an adjusted interval includes 0 or favours X2-A.
- **unresolved:** missing or invalid evidence. A technical failure is unresolved and never triggers X2-D.

## Conditional fallback

1. Before X2-D is considered, the X2-C verdict, contrasts, parity and checkpoint hashes are committed and pushed.
2. `score_d` reads the committed verdict. It runs only if the verdict is exactly `failed` and the budget gate passes.
3. X2-D uses the same adapter once (`mode="X2-D", c_verdict=<recorded>`):
   - the map is estimated on all three training views;
   - normalization and the head are fitted on the C2 rows only;
   - everything else is fixed.
4. X2-D is scored by the same rules, with X2-D − X2-C on each endpoint. Work ends after X2-D, whatever the outcome.

## Optional descriptive extras (locked before scoring; run after X2-C, in this order; no selection from observed wins)

OPTIONAL SCOPE: bcn_a11_square, p6_bcn

1. **`bcn_a11_square`:** BCN A11 overlap levels and the P1A / P4 square, neutral and no-change variants.
   - Uses X2-C restored from its saved state (no refit; must reproduce its scored predictions to < 1e-12), on the X2 rows.
   - Saved X2 / A11 / P1A arms are the controls.
2. **`p6_bcn`:** the four annotated BCN P6 cells (dl, dfz, dino, r34) with their frozen C2 `C`.
   - The three PAD P6 cells are identity checks against saved X2-A (< 1e-9): reused, with no independent win.
- If X2-D is triggered, its core is prioritized; no extras are run for X2-D, and the missing comparisons are disclosed.

## Integrity and stop rules

**Checks before scoring (parity):**
- saved X2-A rebuilt from its stored state reproduces its scores (< 1e-9) on every PAD / BCN / CBDebug split;
- saved T2 / T4 equal the am. 17 A8 predictions on identical rows;
- A9 T2 / T4 hair rows equal the saved A9 file;
- PAD X2-C identity (< 1e-9).

**Checks on every fit:**
- training ids, labels and C2 rows match the X2-A layout (adapter checks);
- presence is column 0; natural flags are constant across views;
- the map rank is between 1 and the number of flags; any rank drop from dependent flags is recorded;
- residual pooled within-class cross-covariance ≈ 0 (adapter, < 1e-8 relative);
- convergence (`core.material_failure`);
- the restored state reproduces the predictions (< 1e-9).

**Stops.** Work stops on nonfinite values, leakage, unresolved alignment, nonconvergence, failed parity, or corrupted artifacts. Data and
masks are never altered to obtain a pass.

**Immutability.**
- Every X2 file and verdict is left unchanged.
- New code, checkpoints (`x2cd_X2-C`, `x2cd_X2-D`, `x2cd_opt`), markers and locks live under `/workspace/data/extensions/x2_final` and
  `results/extensions/x2_final`.

## Cost and time

- **Rate.** US$0.1865 per hour; spend = (now − 1797341493 s) / 3600 × 0.1865, idle time included.
- **Spend at registration:** US$21.92 (11:03 UTC); cap ends about 13:50 UTC.
- **Cap.** 3 hours in total for this follow-up, including integration and reporting.
- **Gate before each stage:** spend + stage + remaining stages + 0.3 h reporting + max(US$1, 15 %) ≤ US$25 (`run.budget_ok`).
- **Deferral order if short:** optional extras, then X2-D, then the core.

## Code (sha1)

| file | sha1 |
|---|---|
| `x2_final/last_arms.py` | 81b733b99940f18bdf6b0d2dd6c0999ebb27e576 |
| `x2_final/last_decision.py` | 50012132fdb652f5a062b84262198882cb55edcb |
| `x2_final/private_inventory.py` | 4a25400774e55195c5af78af5de71c852bf77490 |
| `x2_final/test_last.py` | 204a41358f5968aed1e21cf67ff88957c9e546a2 |
| `x2_final/x2cd_run.py` | fa0061c23a03f854236fd8265f9ec055b33dea66 |
| `x2_final/x2cd_run.sh` | 46501943722ee2aa9d1d499640edc845483f407f |
| `x2/x2_run.py` (frozen X2 runner after Correction 1; helpers only) | 044db079ce67a2a102c32f82913820848a75950b |

The adapter files are byte-identical to `X2_final.zip` (zip sha256 begins acd2b6a215450c9d; brief sha256 begins ffdc26a412431b6b).

## Correction A (2026-12-20 11:08 UTC; before any X2-C / X2-D fit or score)

**What stopped.** Parity at 11:03 stopped on an assertion in the reference reader. It stopped before any value comparison and before any
X2-C fit. The check expected the am. 17 A8 file to store clean rows per position, but the file stores them once, under position `clean`.
X2-A rebuilt from its state had already reproduced its scores on PAD at that point.

**The fix.** The reader selects `position == "clean"` for clean rows. Nothing else changes: same check, tolerance, arms, endpoints and
rules.

**Offline check of the corrected reader** (no fit): saved T2 / T4 equal the A8 predictions with max |Δ| 0.0 on PAD E5, BCN rs0–rs4 and
CBDebug split1–5, and A9 T2 / T4 hair has max |Δ| 0.0.

**New sha1:** `x2_final/x2cd_run.py` 7641f8c8a705d82f64f45160ebd473fc55d5f907. The other files are unchanged.
