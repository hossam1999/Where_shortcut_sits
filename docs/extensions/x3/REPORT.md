# A73 X3: final report (2026-12-20)

**Status: exploratory ("x"), on reused data.**
- One candidate. The last experiment. Closeout follows every outcome.
- No fresh-test, clinical, AUROC-superiority or multiclass claim.
- BCN hair is real donor hair, transplanted.
- CBDebug groups are image ids.

**Documents.**
- Registration: `REGISTRATION.md`, frozen at 4f47b84 before any real-data fit.
- Log: `STATUS.md`. Tables: `results/extensions/x3/`.

## Registry

| step | commit | result |
|---|---|---|
| X2-C/D archived first | 31f8950 | core regeneration 6 / 6 exact, inventory, report (optional extras cancelled by the author) |
| Preflight (no real-label fit) | 4f47b84 | ok; 14 / 14 adapter tests pass; no duplicate design found |
| Registration | 4f47b84 | one candidate, two fixed controls, k = 6, decision rules, code hashes |
| Score (once) | bf79675 | 11 / 11 units; T4 parity < 1e-9 on every view; **decision: incremental effect not established** |
| Regeneration (no fit) | closeout commit | 3 / 3 tables identical (max \|Δ\| 0.0, 0 text mismatches) |
| Private inventory | closeout commit | `x3_private_inventory.json` (34 files; names, sizes, sha256) |

## Fits

**Data.** 11 splits: PAD E5, BCN rs0–rs4 and CBDebug split1–5.

**T4 refit and parity.** On every split, the refit T4 reproduced the am. 17 private predictions to < 1e-9 on clean and both disc positions. On
BCN it also did so on A9 hair, neutral, disc and clean.

**Fit checks.**
- Balanced and X3 used T4's frozen transform, C and λ.
- The block statistics equal T4's (< 1e-10).
- Every head converged.
- The restored states reproduce the predictions to < 1e-9.

**Training prevalence over unique originals:** PAD 0.49, BCN 0.23, CBDebug 0.20.

**Tilt diagnostics** (training only):
- the mean largest view weight is 0.341–0.345, where an untilted average would give 0.333;
- the share of triplets whose largest weight exceeds 0.40 is in `x3_fits.csv`.

T4's pair penalty already keeps the three views' losses close, so the tilt has very little to act on, as the brief anticipated.

## Primary family (worst-position balanced accuracy at > 0.5; k = 6, Bonferroni 99.17 %)

| endpoint | X3 | T4 | T4-prior | balanced | X3 − T4 | X3 − T4-prior | X3 − balanced |
|---|---|---|---|---|---|---|---|
| BCN reversed disc | 0.790 | 0.768 | 0.793 | 0.790 | **+0.022** [+0.002, +0.045] | −0.003 [−0.013, +0.006] | −0.000 [−0.001, +0.000] |
| CBDebug reversed disc | 0.618 | 0.539 | 0.628 | 0.619 | **+0.079** [+0.052, +0.107] | −0.010 [−0.028, +0.007] | −0.001 [−0.004, +0.002] |

All comparisons have 10,000 / 10,000 usable draws.

**Decision: incremental effect not established.**
- **Rules 1–2 hold.** The safeguards hold (rule 1), and X3 gains ≥ 0.010 BACC over T4 on both primaries, with adjusted lower bounds above 0
  (rule 2).
- **Rule 3 fails.** On neither primary do the adjusted lower bounds vs T4-prior and balanced exceed 0.
- **The gain over T4 is a class-weighting and operating-point effect, not a tilt effect.**
  - The balanced control matches X3 to within 0.001.
  - Shifting T4's threshold to the training prevalence (T4-prior, no refit) matches or exceeds it: CBDebug −0.010 and BCN −0.003 for X3.
- X3 is not recommended. No control is promoted after the fact.

## Safeguards and secondary metrics (vs T4)

| endpoint | AUROC X3 − T4 | BACC X3 − T4 | sensitivity T4 → X3 | specificity T4 → X3 |
|---|---|---|---|---|
| PAD clean | +0.000 | +0.000 | unchanged | unchanged |
| PAD reversed disc | −0.000 | +0.000 | unchanged | unchanged |
| BCN clean | +0.000 | +0.023 | — | — |
| BCN reversed disc | +0.000 | +0.022 | 0.593 → 0.746 | 0.943 → 0.834 |
| BCN transferred hair | +0.003 | +0.023 | — | — |
| CBDebug clean | −0.002 | +0.084 | — | — |
| CBDebug reversed disc | −0.005 | +0.079 | 0.190 → 0.550 | 0.883 → 0.687 |

**Ranking.** No AUROC or BACC decline > 0.010 vs T4 on any of the seven endpoints. Ranking is unchanged within 0.005.

**PAD.** Training prevalence is about 0.49, so balanced weighting and the prior shift change nothing there: zero flips.

**Cost in false positives** (pooled over splits):
- vs T4 on BCN reversed disc, X3 adds 505–519 false positives and removes 205–213 false negatives (718–724 flips per position);
- on CBDebug it adds 430–461 false positives and removes 217–219 false negatives;
- T4-prior moves more: +563 to +707 false positives.

**Worst supported label × artifact group (n ≥ 20):**

| endpoint | T4 | X3 | T4-prior |
|---|---|---|---|
| BCN disc | 0.584 | 0.727 | 0.779 |
| BCN hair | 0.539 | 0.682 | 0.766 |
| CBDebug | 0.093 | 0.407 | 0.519 |

Both improvements come from the operating point.

**Donor-block deletion (hair).**
- X3 − T4 BACC: +0.021 to +0.025.
- X3 − balanced: +0.0002 to +0.0006.
- X3 − T4-prior: +0.0006 to +0.0029.

## Descriptive context (aligned rows; 95 %)

**T4 vs T2, checked before attributing anything to consistency:**
- **AUROC:** T4 − T2 is +0.006 on BCN disc [+0.001, +0.012], +0.011 on BCN hair [+0.006, +0.017], and +0.005 on CBDebug reversed
  [+0.001, +0.009]. It is −0.002 on CBDebug clean (n.s.).
- **BACC at 0.5:** T4 − T2 is −0.016 on CBDebug reversed [−0.025, −0.007]. It is ≈ 0 on BCN and PAD.

The pair penalty buys a small ranking gain on BCN, but not a better operating point.

**X3 vs X2-A (presence LEACE, single view)** on CBDebug reversed: AUROC +0.244, BACC +0.157. On BCN: AUROC +0.005 (n.s.), BACC +0.014.

**X3 vs T2:** BACC +0.063 on CBDebug and +0.022 on BCN. These are again operating-point effects: T4-prior shows the same.

**Untested.** X3 was not tested on other encoders or overlap levels. No T4 score was copied into an X3 row.

## Limitations

- **Reused data.** Every evaluation set had been scored before, and the trade-off between T4's sensitivity and specificity was known
  before the design.
- **Repeated splits.** Splits within each dataset reuse images, so dependence across splits is not modeled beyond the grouped bootstrap.
- **Prevalence shifts.** The decision threshold depends on prevalence, and the balanced-accuracy gains would shift with test prevalence.
- **Sensitivity / specificity.** Higher sensitivity costs specificity. Clinical operating points were not studied.

## Cost and time

- **Timeline.** X3 was authorized at about 12:00 UTC.
  - Registration frozen 12:08; score 12:08–12:51; regeneration 13:02.
  - Closeout 13:00–13:10.
  - About 1 h 10 min in total, within the 3-hour X3 cap.
- **Spend.** US$22.29 cumulative at closeout, idle time included, against the US$25 ceiling. US$2.71 of the ceiling is
  unused.
- **Idle runway.** At US$0.1865 / h, about 14.5 h until the ceiling, or about 9.1 h until the US$1 reserve.
  Idle rental keeps accruing.
- **Machine.** No shutdown was made. Machine control stays with the author.
