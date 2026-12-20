# A73 X2-C and conditional X2-D: final exploratory report (2026-12-20)

**Status: exploratory ("x").** This is a post-audit design on test data that had already been examined.
- X2-D was a conditional fallback and was triggered.
- The Bonferroni adjustment (k = 4) cannot remove prior test reuse or conditional selection.
- No claim is made of clinical superiority, untouched external validation, equivalence, or generalization to every artifact.
- B1 stays the separate multiclass reference.
- BCN hair is real donor hair, transplanted.

**Documents.**
- Registration: `REGISTRATION.md`, frozen at 049a2de before any X2-C / X2-D fit. Correction A (743a116) fixed the reference-file reader
  before any fit.
- Log: `STATUS.md`. Tables: `results/extensions/x2_final/`.

## Registry

| step | commit | result |
|---|---|---|
| X2 queue finished first | 49d3f9d | X2 report, regeneration (5 / 5 exact), private inventory |
| Preflight (no real-label fit) | 049a2de | ok; flag eligibility frozen; 14 / 14 adapter tests pass |
| Registration (both arms frozen) | 049a2de | thresholds, endpoints, optional scope, code hashes |
| Correction A (reader layout; before any fit) | 743a116 | reference check unchanged; offline max \|Δ\| 0.0 |
| Parity | 97d8681 | X2-A rebuilt vs saved ≤ 3e-16 (11 splits); T2 / T4 vs am. 17 A8 0.0; A9 T2 / T4 0.0; PAD X2-C = X2-A 1.0e-11 |
| X2-C score; verdict persisted before X2-D | 97d8681 | **failed**; checkpoint hashes in `x2cd_checkpoints_after_c.json` |
| X2-D score (trigger: committed "failed") | b667e0e | **failed** |
| Optional extras (X2-C) | cancelled | **cancelled by the author at 11:59 UTC** before any optional table was written; no optional results are reported |
| Regeneration (no fit; core only, via x2cd_regen_core.py after the cancellation) | this commit | 6 / 6 tables identical: family, results, verdict for X2-C and X2-C + X2-D (max \|Δ\| 0.0, 0 text mismatches) |
| Private inventory | this commit | x2cd_private_inventory.json: names, sizes, sha256 only |

## Fits

**X2-C and X2-D:** 10 fits each (CBDebug split1–5, BCN rs0–rs4).
- Frozen C2 `C`, λ = 0, shrinkage 0.1.
- Every fit converged.
- Restored-state predictions match to < 1e-9.
- Pooled residual within-class cross-covariance ≈ 0 (adapter check).

**Flags erased** (eligibility on the C2 rows, one row per original):

| data | flags erased | map rank |
|---|---|---|
| CBDebug | presence + dark_corner, hair, gel_border, gel_bubble, ruler, ink | 7 (full) |
| BCN | presence + mvig_in_roi, mvig_any, inkmark_in_roi | 4 (full) |

- `patches` was excluded on CBDebug: only 2 malignant training originals have it. T2's triplet rule kept it because it counted three
  views per original.
- PAD has no natural flag, so X2-C = X2-A there. This was verified to 1.0e-11 and is a reused identity, not a win.

## Decision rows (worst-position AUROC; clean = inside / clean)

| endpoint | X2-A | X2-C | X2-D | T2 | T4 |
|---|---|---|---|---|---|
| CBDebug clean | 0.454 | 0.622 | 0.626 | 0.687 | 0.685 |
| CBDebug reversed disc | 0.431 | 0.603 | 0.605 | 0.675 | 0.680 |
| BCN clean | 0.875 | 0.872 | 0.873 | 0.874 | 0.881 |
| BCN reversed disc | 0.876 | 0.874 | 0.874 | 0.875 | 0.881 |
| BCN transferred hair | 0.861 | 0.856 | 0.856 | 0.857 | 0.869 |

| contrast | X2-C | X2-D |
|---|---|---|
| CBDebug clean − X2-A [98.75 %, k = 4] | +0.168 [+0.153, +0.183] | +0.172 [+0.157, +0.186] |
| CBDebug reversed − X2-A [98.75 %] | +0.172 [+0.157, +0.187] | +0.174 [+0.159, +0.189] |
| CBDebug clean − T2 [95 %] (failure if < −0.020) | **−0.065** [−0.077, −0.053] | **−0.062** [−0.073, −0.050] |
| CBDebug reversed − T2 [95 %] | **−0.072** [−0.085, −0.059] | **−0.070** [−0.083, −0.057] |
| BCN clean − X2-A (failure if < −0.010) | −0.002 [−0.006, +0.001] | −0.002 [−0.006, +0.001] |
| BCN reversed disc − X2-A | −0.002 [−0.006, +0.001] | −0.003 [−0.006, +0.001] |
| BCN hair − X2-A | −0.005 [−0.009, −0.002] | −0.005 [−0.009, −0.001] |
| X2-D − X2-C: CBDebug clean / reversed | — | +0.003 [+0.002, +0.005] / +0.002 [+0.000, +0.004] |
| X2-D − X2-C: BCN clean / disc / hair | — | +0.0002 / −0.0005 [−0.0010, −0.0000] / +0.0001 |

All required contrasts have 10,000 / 10,000 finite draws.

- **X2-C: failed.** It is a valid, complete score. The CBDebug loss vs T2 exceeds 0.020 on both endpoints. The BCN safeguards hold.
- **X2-D: failed**, by the same rule. Estimating the map on all three training views adds only +0.002 to +0.003 on CBDebug over X2-C.
- Experiment work ended after X2-D. There was no further search.

**Interpretation.**
- Giving the single-view LEACE the natural annotations closes about 70 % of the CBDebug gap between X2-A and T2: 0.454 → 0.622, vs 0.687.
- The BCN cost is 0.002–0.005 AUROC, and the BCN hair loss vs X2-A has an interval below 0.
- The remaining 0.06–0.07 gap to T2 / T4 is not explained by the rows used to estimate the map, because X2-D ≈ X2-C. Other differences
  remain between X2-C and T2:
  - T2's triplet head rows;
  - its own frozen settings;
  - its inclusion of `patches`.
- These differences were not isolated. That would need another arm, which the brief does not allow.

## Descriptive diagnostics (CBDebug, means over splits; 0.5 threshold)

| arm | balanced acc. | sensitivity | specificity | worst supported label × disc group | AUROC within artifact-count strata | Spearman ρ vs artifact count |
|---|---|---|---|---|---|---|
| C2 | 0.468 | 0.174 | 0.762 | 0.167 | 0.582 | +0.095 |
| X2-A | 0.469 | 0.174 | 0.764 | 0.167 | 0.585 | +0.094 |
| X2-C | 0.529 | 0.241 | 0.817 | 0.204 | 0.689 | −0.065 |
| X2-D | 0.525 | 0.231 | 0.819 | 0.231 | 0.690 | −0.064 |
| T2 | 0.560 | 0.246 | 0.875 | 0.093 | 0.719 | −0.138 |
| T4 | 0.541 | 0.195 | 0.886 | 0.093 | 0.715 | −0.134 |

- Sensitivity at 0.5 stays low for every arm, because the prevalence and the reversed artifacts shift the scores.
- A score less tied to the artifact count is not an artifact-independent classifier.
- **A9 donor-block deletion:** X2-C − X2-A on hair ranges from −0.0059 to −0.0052, so the hair loss is not driven by single donor blocks.

## Comparison table (worst-position AUROC; the exact rows behind each value are in the results files)

| arm | supervision at training | training rows (head / erasure map) | inference | CBDebug clean | CBDebug rev. | BCN rev. disc | BCN hair | PAD rev. disc |
|---|---|---|---|---|---|---|---|---|
| C0 / ERM-type (saved) | labels | clean originals | whole image | 0.446 | 0.332 | 0.864 | — | see X1 |
| C2 (saved) | labels | one view per original | whole image | 0.452 | 0.430 | 0.875 | 0.860 | 0.908 |
| X2-A (saved) | + disc presence | C2 / C2 | whole image | 0.454 | 0.431 | 0.876 | 0.861 | 0.912 |
| X2-B (saved) | + disc location | C2 / C2 | whole image | 0.455 | 0.428 | 0.876 | 0.861 | 0.911 |
| **X2-C** | + presence + natural flags | C2 / C2 | whole image | 0.622 | 0.603 | 0.874 | 0.856 | = X2-A |
| **X2-D** | + presence + natural flags | C2 / all three views | whole image | 0.626 | 0.605 | 0.874 | 0.856 | not run (identity) |
| T1 (saved) | + presence | triplets | whole image | 0.456 | 0.427 | 0.874 | 0.859 | — |
| T2 (saved) | + presence + natural flags | triplets | whole image | 0.687 | 0.675 | 0.875 | 0.857 | — |
| T3 (saved) | + presence, pair penalty | triplets | whole image | 0.454 | 0.437 | 0.883 | 0.867 | — |
| T4 (saved) | + presence + natural flags, pair penalty | triplets | whole image | 0.685 | 0.680 | 0.881 | 0.869 | — |

**Notes on the table.**
- T2 / T4 have their own frozen settings and flag eligibility. They are historical comparators.
- PAD values for the T-arms and C0 are in the X1 / am. 17 tables. PAD here is an identity check only.

**Published baseline.**
- The reproduced CBDebug method (P16: 0.498 ± 0.110 vs the paper's 0.580) was evaluated on its own 618-image trap-set tests with its
  own split rule.
- The X2 CBDebug rows are the 565–570 test images per split that carry registered disc renders. Task and metric match, but the rows do
  not, so the baseline is not placed in the table.

**Gap in the supervisor's reproduce-and-improve requirement.** None of the X2 arms is compared with the reproduced published CBDebug
baseline on identical rows. Improvement over that baseline is not established here. It was established only by the earlier thesis arms
on P16's own test (`docs/REPLICATION_RESULTS.md`).

**Simplest supported method.**
- With only disc labels: X2-A (criterion met in X2).
- Where natural-artifact annotations exist: X2-C is the simplest single-view option and recovers most of the CBDebug gap, but it does
  not meet the locked T2 target.
- T2 / T4 (triplet training) remain stronger on CBDebug, and T4 / T3 on BCN.

## Optional extras: cancelled

The author cancelled the remaining optional extras at 11:59 UTC. The process was stopped during the final optional table build.

**State at the cancellation:**
- **Predictions saved privately, no table built:** BCN A11 / square and BCN P6 (dl, dfz, dino, r34). These are not reported.
- **PAD P6 r34 and dfz:** X2-C = X2-A identity verified (a reused identity, not a result).
- **PAD P6 dino:** stopped on its own on the identity check (max |Δ| 5.9e-5 > 1e-9). This was not investigated.

**Consequences.**
- X2-C is untested on overlap levels, square variants and other encoders.
- X2-D had no extras (registered).
- The marker `x2cd_opt_c` stays "started", which records the cancellation.
- Nothing is resumed.

## Limitations

- **Reused data.** All test data had already been examined, and the design came after the audit. This is hypothesis-generating only.
- **Repeated splits.** Splits within each data set share images across folds, so dependence across splits is not modeled beyond the
  grouped bootstrap.
- **Not tested.** Natural artifacts beyond the annotated flags, and other data sets.
- **HAM** stays excluded (overlapping split). No multiclass study.

## Cost and time

- **Timeline.** Authorized 10:10 UTC (after the X2 queue).
  - X2 archived 10:50.
  - Registration frozen 11:02; Correction A 11:08.
  - Parity 11:09; X2-C 11:26; X2-D 11:44.
  - Optional extras cancelled 11:59; regeneration 12:26.
- **Elapsed.** About 2 h 20 min, within the 3-hour cap.
- **Spend.** US$22.18 at archive, against the US$25 ceiling, which includes idle time.
- **Idle runway.** About (25 − 22.18) / 0.1865 ≈ 15.1 h, until the ceiling is reached. Machine control stays with the author.
