# A73 exploratory X2 — report (2026-12-20)

**Status: exploratory ("x").** These are binary shortcut-robustness experiments on evaluation data that am. 17 and X1 had already scored.
They support no confirmatory, fresh-test, clinical, equivalence or universal-superiority claim. B1 stays the separate multiclass
reference. The A9 hair was transplanted from real donors onto BCN images under controlled placement: these results do not validate the
arms on naturally occurring artifacts.

- **Registration:** `REGISTRATION.md`, commit 7597c82, frozen before any X2 fit on real labels or any score.
- **Log:** `STATUS.md`.
- **Tables:** `results/extensions/x2/`.

## Registry

| step | commit | result |
|---|---|---|
| Preflight (no real-label fit) | 7597c82 | checks_ok True (`x2_preflight.json`) |
| Registration, adapter (unchanged), runner | 7597c82 | 14 / 14 adapter tests pass |
| Parity | cda72e0 | C2 refit vs saved P1B: max \|Δ\| 0.0 on all 6 splits; A9 loader (refit T1 vs saved A9 T1): 0.0 on all 5 splits |
| Core score (once) | 854bc87 | `x2_family.csv`, `x2_verdicts.json`, `x2_results.csv`, `x2_fits.csv` |
| Optional scope | edeb9ec | `x2_optional.csv`, `x2_opt_dispositions.json`, `x2_opt_fits.csv` |
| Correction 1 (author-requested; after scores) | 49c74bd | isolated adapter import; resume only PAD `a11_square`; CBDebug audit script |
| PAD `a11_square` (after Correction 1) | beff358 | `x2_optional_pad.csv`, `x2_opt_dispositions_pad.json`; frozen-state pre-checks passed |
| CBDebug audit (diagnostic, no fit) | beff358 | `x2_cbd_audit.csv` |
| Regeneration | this commit | all 5 tables identical (`x2_regen_check.csv`) |
| Private inventory | this commit | `x2_private_inventory.json` (names, sizes, sha256 only) |

## Fits

- **Folds:** 18 core fits, three arms on each of 6 splits (PAD E5 and BCN rs0–rs4).
- **C value:** each split used its frozen P1B C2 value.
- **Convergence:** every fit converged.
- **Effective rank:** 1 for X2-A and 2 for X2-B on every split, as required.
- **Residual cross-covariance:** pooled residual ratio 0 to 12 decimals.
- **Stored LEACE state** reproduces the adapter map to ≤ 1e-9 on the training rows.
- **C2 parity:** inside every scoring unit, C2 equalled the saved P1B C2 predictions to < 1e-9.

## X2-A — does standard (presence) LEACE improve C2?

| endpoint | C2 | X2-A | Δ | 99.44 % CI (k = 9) | 95 % CI |
|---|---|---|---|---|---|
| PAD reversed disc | 0.9084 | 0.9115 | +0.0031 | [+0.0005, +0.0068] | [+0.0013, +0.0056] |
| BCN reversed disc | 0.8746 | 0.8765 | +0.0019 | [+0.0010, +0.0037] | [+0.0012, +0.0033] |
| BCN transferred hair | 0.8599 | 0.8612 | +0.0012 | [+0.0004, +0.0021] | [+0.0006, +0.0019] |

- **Safeguard:** clean AUROC changes are −0.0008 on PAD and −0.0002 on BCN, and no core point estimate is below C2. All draws were
  usable (10,000 / 10,000).
- **Disposition: criterion met.** The adjusted lower bound exceeds 0 on hair and on both disc datasets, and the safeguard holds.
- **Size of the effect.** The gain is consistent but small: 0.1–0.3 AUROC points.

## X2-B — does encoding location add value beyond presence, and improve on C2?

| endpoint | X2-B | X2-B − X2-A [99.44 %] | X2-B − C2 [99.44 %] |
|---|---|---|---|
| PAD reversed disc | 0.9114 | −0.0001 [−0.0051, +0.0045] | +0.0030 [−0.0011, +0.0087] |
| BCN reversed disc | 0.8761 | −0.0004 [−0.0009, +0.0002] | +0.0015 [+0.0005, +0.0036] |
| BCN transferred hair | 0.8612 | −0.0000 [−0.0006, +0.0005] | +0.0012 [+0.0003, +0.0023] |

- **Safeguard:** clean changes vs C2 are −0.0011 on PAD and −0.0004 on BCN, and no core point estimate is below C2.
- **Disposition: criterion not met.** No endpoint shows a gain over X2-A. The gain over C2 matches the presence effect and does not
  clear zero on PAD.

## Combined comparison and recommendation

- **Recommendation under the registered rules: X2-A**, because only X2-A meets its criterion. Location encoding adds no measurable
  value over presence on these endpoints.
- **Against earlier arms** (descriptive 95 % intervals, worst-position AUROC, from saved predictions aligned by image):
  - X2-A is level with T1 and T2 on all three endpoints (−0.002 to +0.004).
  - X2-A is below T3 and T4 on BCN disc and hair (−0.005 to −0.008).
  - X2-A is far above A4 (+0.04 hair, +0.12 BCN disc, +0.15 PAD disc) and T0 (+0.34).
  - Training exposure differs: T-arms use triplet rows, and T2 / T4 also use natural flags and a pair penalty (T3 / T4).
- **Hair detail (BCN):**
  - Neutral → hair loss is −0.012 for every arm.
  - Donor-block deletions move the X2-A − C2 hair gain only between +0.0012 and +0.0013.
  - Clean → hair flip rates are 4.5–4.6 % (class 0) and 7.5–8.8 % (class 1).
  - The worst supported label × artifact group is the artifact-present melanoma group on BCN, with accuracy about 0.58–0.63 for all
    arms.
  - These are classification errors more than artifact sensitivity: clean sensitivity is already 0.62–0.63.

## Optional scope (descriptive, 95 % intervals; locked before scoring)

- **A11 and square, PAD: scored after Correction 1** (`x2_optional_pad.csv`).
  - **Why it first stopped.** The first run failed on an implementation error before any PAD optional prediction: the adapter's
    `evaluate` module shadowed P27's `evaluate`.
  - **The fix** (registration, Correction 1; requested by the author after the other scores had been seen): the adapter module is now
    loaded under an isolated name.
  - **Checks before resuming** (`frozen_checks`):
    - the 11 committed result files are unchanged;
    - the PAD core record sha1 is intact;
    - the three rebuilt arms equal their scored predictions (< 1e-12);
    - the saved predictions equal the unit arrays exactly.
  - Only this item was resumed, with no refit. `x2_optional.csv` and `x2_opt_dispositions.json` are unchanged.
  - **X2-A − C2:**
    - square +0.0049 [+0.0025, +0.0076];
    - neutral +0.0023 [+0.0005, +0.0042];
    - registered disc +0.0031 [+0.0013, +0.0056].
  - **X2-B − X2-A:** square −0.0019 [−0.0037, −0.0000]; neutral −0.0014; disc −0.0001.
  - **X2-A vs T2:** −0.011 (square) and −0.004 (neutral). X2-A is far above A4 (+0.08 to +0.15).
  - **Overlap curve.** Inside-trained, AUROC(0 %) − AUROC(100 %) is:
    - C2 +0.002, X2-A +0.002, X2-B −0.002, T2 +0.006;
    - A1 +0.42.
    The curves are as flat as BCN's.
- **A11 and square, BCN.** The arms were rebuilt from stored state, with no refit, and reproduced their scored predictions to < 1e-12.
  - X2-A − C2: square +0.0008 [+0.0002, +0.0015], neutral +0.0011.
  - X2-B − X2-A ≈ 0.
  - Across overlap levels, AUROC(0 %) − AUROC(100 %) stays within 0.002 for all three arms. That is as flat as T1–T4 and unlike A1
    (−0.40 vs C2) and A7.
- **CBDebug.**
  - X2-A − C2: +0.0009 [−0.0002, +0.0021].
  - X2-A is far below T2 / T4. The audit below explains why.
  - X2-B − X2-A: −0.0033 [−0.0043, −0.0022], and X2-B − C2: −0.0024. **This is negative transfer for location encoding.**
- **P6, seven encoder cells.** C2 parity held against the saved P6 C2 predictions.
  - X2-A − C2 is positive in all 7 cells (+0.0014 to +0.0031); the 95 % interval excludes 0 in 5.
  - X2-B − X2-A is mixed: +0.0062 on BCN ResNet-34, +0.0005 on BCN DermFM-Zero, and about 0 or negative elsewhere.
  - Clean changes are within ±0.001.
- **HAM: not run.** No lesion-disjoint HAM split has a frozen C2 choice; the P1B HAM split shares 507 lesions between training and
  test.
- **A10:** inapplicable at inference.

## CBDebug audit (author-requested diagnostic; no fit, no retuning, no new candidate)

`x2_cbd_audit.py` uses saved predictions, the P1B split builder and the trap-set tables. Output: `x2_cbd_audit.csv`.

**Data checks: no error found.**
- **Label orientation:** 1 = malignant, 0 = benign. This matches the tables in every split (train and test).
- **Positive rate:** 0.20 in training.
- **Groups:** image ids, with train / test overlap 0.
- **Alignment:** X2 rows equal P1B rows, and the training natural flags equal the table.

**What differs from T2 / T4.** T2 / T4 erase disc presence and all seven natural flags. X2-A erases presence only.

**Trap reversal.** Every natural-artifact association reverses from training to test. Mean over splits, P(art | mal) − P(art | ben),
training → test:

| artifact | training | test |
|---|---|---|
| ruler | +0.52 | −0.76 |
| dark corner | +0.35 | −0.50 |
| hair | −0.31 | +0.44 |
| gel border | +0.12 | −0.63 |
| gel bubble | −0.23 | +0.57 |
| ink | +0.14 | −0.49 |

The artifact count alone gives AUROC 0.63 in training and 0.13–0.15 at test.

**Per-arm scores** (means over the 5 splits):

| arm | clean AUROC | AUROC within artifact-count strata | Spearman ρ with artifact count |
|---|---|---|---|
| C2 | 0.452 | 0.582 | +0.095 |
| X2-A | 0.454 | 0.585 | +0.094 |
| X2-B | 0.455 | 0.587 | +0.092 |
| C0 | 0.446 | 0.586 | +0.104 |
| T1 | 0.456 | 0.586 | +0.093 |
| T3 | 0.454 | 0.582 | +0.100 |
| T2 | 0.687 | 0.719 | −0.138 |
| T4 | 0.685 | 0.715 | −0.134 |

**Conclusion.**
- The gap follows the availability of natural-artifact annotations. Every arm that erases no natural flag sits at about 0.45, including T1 /
  T3, which use triplets.
- The gap is not a label, mapping, alignment or split error.
- These are diagnostics on reused test data, not a decision.

## Negative findings and limitations

- **Location encoding:** no measurable gain over presence LEACE on the core endpoints; a loss on CBDebug.
- **X2-A effect size:** gains are statistically consistent but small (≤ 0.003 AUROC). X2-A does not reach T3 / T4 on BCN.
- **Reused data:** all evaluation data were already scored and C2 choices come from P1B. The results are hypothesis-generating.
- **Hair is transplanted,** not naturally occurring; the hair endpoint covers BCN only.
- **PAD optional A11 / square** was scored only after a post-score implementation correction. It was disclosed and limited to the stopped item.
- **CBDebug:** X2-A does not address natural-artifact shortcuts it was not given labels for.
- **The A11 descriptive table repeats the "vs C2" contrast row** for X2-A and X2-B (duplicate rows, identical values).
- **Multiclass:** B1 remains the multiclass reference; X2 is binary.

## Cost and time

- **Timeline.** Authorised about 08:10 UTC.
  - Core verdicts 09:03; optional scope 09:52.
  - Regeneration 10:03 (core) and 10:42 (optional).
  - Correction 1 at 10:15; PAD item 10:44 (regenerated 10:46).
  - X2 work ended about 10:50, 2 h 40 min, within the 6-hour cap.
- **Regeneration.** `regen` and `regen_opt` ran on the code before Correction 1. Their table-building functions are unchanged by it.
  `regen_opt_pad` ran on the amended code. All five comparisons are exact (max |Δ| 0.0, 0 text mismatches).
- **Spend:** about US$21.88 at the end of X2. The figure at each commit is in `STATUS.md`. The machine stays running under the author's
  control.
