# A73 exploratory X2 — registration (2026-12-20 08:25 UTC; frozen before any X2 fit on real labels or any X2 score)

**Status: exploratory ("x").** These are binary shortcut-robustness experiments on evaluation data that A73 am. 17 and X1 have already
scored. They support no confirmatory, fresh-test, clinical, equivalence or universal-superiority claim. Nothing registered before X2
(hypotheses, arms, grids, splits, endpoints, results) is changed or rescored. B1 stays the separate multiclass reference.

- **Authorisation.** On 2026-12-20 the author authorised running X2 as described in `X2_AGENT.md`: CPU only, within a 6-hour cap and
  the US$25 cumulative ceiling. The brief's sha256 starts `ea137d877c06` and the adapter package (`X2_experiment.zip`) sha256 starts
  `a8a46681b7d7`. The brief and package stay private; the adapter's four Python files are committed unchanged.
- **Brief snapshot.** Planning commit d8c53e1 (X1 report).
- **Previous outcomes seen** (all X1 results, committed before X2):
  - P1B: C2 − T0 +0.22 to +0.35, and T1 − C2 ≈ 0 on PAD, BCN, HAM and CBDebug.
  - P6: T1 − C2 ≈ 0 in all 7 cells.
  - A9 (BCN hair): T3 − T1 +0.008 and T4 − T2 +0.011, with no C2 row.
  - A10, A11, P1A and B4.
  - No X2 arm (C2 with any LEACE) has been fitted or scored on real data. The preflight timed fits on synthetic data only.

## Duplicate check (`x2_preflight.json`; code search of `scripts/`)

- No earlier arm combines C2's balanced single-view rows with LEACE.
- No earlier arm uses a signed location indicator or any equivalent presence-plus-location encoding.
- T2 / T4 (am. 17 A8) apply within-class LEACE over the **triplet** rows with flags [presence, natural flags]: they differ from X2-A in
  training rows and flags.
- The A-arms (A1–A7) erase disc presence (natural flags where eligible) in position-specific BlockProbe heads.
- Nothing is reused as an X2 arm. C2 itself is refit and must reproduce its saved P1B predictions.

## Code (frozen; sha1)

| file | sha1 |
|---|---|
| `scripts/replication/extensions/x2/x2.py` (adapter, unchanged) | 73bd234d680161eb3c2f7d27ded26707e5ca96ec |
| `scripts/replication/extensions/x2/evaluate.py` (adapter, unchanged) | 18c0ad7836abfd20added72b635008b420e00a2f |
| `scripts/replication/extensions/x2/test_x2.py` (adapter tests, unchanged) | 64cd303127a40eed9e9671e768d59437c5065278 |
| `scripts/replication/extensions/x2/test_evaluate.py` (adapter tests, unchanged) | a9dbd68e09084a779b34f54683fb5a664d60e3a0 |
| `scripts/replication/extensions/x2/x2_run.py` (repository runner) | 94a073c0547082c36d212aa6f12e1deeec024cb1 |
| `scripts/replication/extensions/x2/x2_run.sh` (launcher: 4 BLAS threads, CUDA hidden) | b81b24d26d6592189e381113064e80fdecf31aff |

- **Unit tests.** All 14 adapter tests pass from the repository root (`PYTHONPATH=…/a7_a8_pad OPENBLAS_NUM_THREADS=1 python -m
  unittest discover`).
- **Read-only reuse.** The runner reuses X1 / am. 17 code without changing it: `stages.a8_raw_splits` / `a8_sets`, `x1.c_rows`, `x1.Ev`,
  `x1.metric_rows`, `x1.contrast_row`, the A9 `TagFeats` / `variant_blocks` builders, `x1.donor_cluster`, and `R.Checkpoints` / `Marker`.
- **No queue or GPU.** Importing `x1` starts no stage or queue.
- **Private storage.** Locks, markers, checkpoints and predictions live under `/workspace/data/extensions/x2/`: lock `run_x2.lock`,
  checkpoints `checkpoints/x2`, markers `markers/`. No existing lock is taken.

## Data and choices (preflight: `results/extensions/x2/x2_preflight.json`, checks_ok = True)

- **Core splits.**
  - PAD E5: 1 split, 1,513 training originals.
  - BCN E2: rs0–rs4, 9,699–9,715 originals.
- **Checks passed** on every core split:
  - P1B C2 view codes and original order;
  - frozen class-stratified view counts (per-class spread ≤ 1);
  - four PanDerm-L W blocks of 1,024 columns, float64;
  - training / test overlap 0 for both image ids and groups (PAD patients, BCN lesions);
  - test labels, groups and intervention flags equal to the saved P1B folds.
- **C value per split.** Read from `results/extensions/x1_followup/choices_p1b.json`, arm C2, status ok, and shared by all three arms:
  - PAD E5: 3;
  - BCN: rs0 1, rs1 1, rs2 30, rs3 30, rs4 1.
  - No other tuning, no outcome-selected threshold (0.5 for BACC and accuracy), no natural flags, ring, pair penalty or extra features.
- **A9 hair (BCN).**
  - Authorised by AMENDMENT_X1 Addendum A, with the donor source audit in `a9_donor_audit.json`.
  - Frozen assignment: 389 donors and 4,392 assigned recipients (coverage 1.0, 0 excluded).
  - Per split, the rows, intervention flags and donors equal the saved A9 folds.
  - Recipients without a disc keep their clean features and stay in the test population.
  - Hair and neutral-paste W features are present for every recipient.
  - Hair is never used for fitting, selection or calibration.

## Arms (one fit per arm and split, `x2.fit_split`)

| arm | LEACE training indicators (training rows only) |
|---|---|
| C2 | none |
| X2-A, `presence` | clean 0, either disc 1 |
| X2-B, `X2` | presence plus signed location (clean 0, inside +1, outside −1) |

- **LEACE map.** Pooled within-class LEACE (`core.leace_dxd`, shrinkage 0.1) on the concatenated training W blocks, before PairHead
  normalisation. The map is split back into the original widths and fed to PairHead with λ = 0. Inference receives W only.
- **Recorded per fit:**
  - support per class × view;
  - effective rank (reference whitened cross-covariance SVD cutoff 1e-10 · s_max);
  - residual pooled cross-covariance ratio;
  - convergence and iterations.
- **Required effective rank:** 1 for X2-A, 2 for X2-B.
- **Stored state.** The numeric state is stored (head W, block statistics, LEACE μ / L / R); nothing is pickled.

## Order of work and stop rules

1. Push this registration and code. `x2_run.py` refuses to fit unless this file and the code are committed, unmodified and on
   `origin/claude/festive-bohr-95evo5`, with the code hashes above.
2. **Parity** (`x2_run.py parity`, before any X2 arm is fitted):
   - C2 refit vs the saved P1B C2 reversed and clean probabilities: max |Δ| < 1e-9 on every split.
   - A9 loader: refit T1 (frozen am. 17 choice) on the X2 hair, neutral, disc and clean views vs the saved A9 T1 predictions: < 1e-9
     on every split.
3. **Score once** (`x2_run.py score`, one-time marker):
   - the three arms, once per split;
   - C2 is re-asserted == saved P1B inside every unit;
   - private predictions, then the tables.
4. **Optional scope** (`x2_run.py score_opt`), after the core; descriptive.
5. **Regeneration** of every table from the saved predictions, without fitting, with exact equality (`regen`, `regen_opt`).

**Stop rules:**
- A failed parity check, training leakage, non-finite values, convergence failure after the existing retry (`core.material_failure`),
  a rank or residual failure, or misalignment stops the affected work. It is documented without retuning or substituting another arm.
- A shared data or parity failure stops both experiments' affected comparisons. An arm-specific failure stops that arm alone; valid
  independent comparisons are kept and dependent verdicts are marked unresolved.
- The budget gate runs before every stage (`run.budget_ok`): actual spend + stage + projected remaining X2 work through reporting
  + max(US$1, 15 %) ≤ US$25. A failed gate defers the work, preserves progress and warns the author.

## Endpoints, family and statistics

- **Core endpoints.**
  - `pad_disc`: PAD reversed disc (P1B rows).
  - `bcn_disc`: BCN reversed disc (P1B rows).
  - `bcn_hair`: BCN reversed transferred A9 hair (A9 rows; neutral and clean controls).
  - Each trained head is unchanged across test views.
- **Primary measure.** Worst-position reversed AUROC: the minimum of the inside and outside split means.
- **Frozen family (k = 9).** On each of the three endpoints:
  - X2-A: presence − C2;
  - X2-B: X2 − presence;
  - X2-B: X2 − C2.
- **Bootstrap.** X1 paired grouped bootstrap (`boot.FoldBoot` via `x1.Ev`), 10,000 draws, seed 20261215. Groups are PAD patients and
  BCN lesions within split, with equal split weights. Draws are shared across arms and positions; the minimum is recomputed per arm in
  each draw before subtracting.
- **Reported per contrast:**
  - point estimates of both arms and the paired difference;
  - ordinary 95 % and Bonferroni 99.444 % intervals (exact percentile tails 2.5 / 9 and 100 − 2.5 / 9, `core.interval(k = 9)`);
  - raw p;
  - usable and undefined draws.
  - A missing family member is "unresolved"; the family is never shrunk.
- **Descriptive:**
  - clean, inside, outside and worst AUROC, BACC, sensitivity and specificity at 0.5, and clean → test shifts and flips by class
    (`x1.metric_rows`);
  - clean-to-reversed (or hair) change;
  - label × artifact group accuracy at 0.5, worst group with support ≥ 20, plus group counts and undefined cells;
  - on hair: neutral → hair change, donor-cluster bootstrap shifts and flips (`x1.donor_cluster`), and 10 donor-block deletions
    (sha1(donor) mod 10) for the three contrasts, reported separately from recipient uncertainty;
  - clean safeguard contrasts (inside clean AUROC) vs C2 on PAD and BCN.
- **Historical comparators** (descriptive paired contrasts, worst position, from saved aligned predictions):
  - C0, T0–T4 from P1B on disc;
  - A1, A3, A4, A7 and T1–T4 from A9 on hair;
  - A4 from P1A on disc, reordered by image id.
  - Training exposure differs: T-arms use triplet rows and T2 / T4 also natural flags; A-arms are position-specific with a lesion
    block.
  - No contrast is computed when predictions are missing.

## Decision rules (exploratory editorial rules, applied by `evaluate.verdicts` on unrounded values)

- **X2-A:** the adjusted lower bound of presence − C2 exceeds 0 on `bcn_hair` and on at least one disc endpoint.
- **X2-B:** the adjusted lower bounds of both X2 − presence and X2 − C2 exceed 0 on `bcn_hair` and on the same disc endpoint.
- **Shared safeguard** (each candidate separately): no clean (PAD, BCN) or core-endpoint point estimate may fall more than 0.010 below
  C2. All relevant comparisons and both clean differences are needed; otherwise the verdict is unresolved.
- **Recommendation:**
  - both qualify → X2-B;
  - one qualifies → that one;
  - neither → C2 stays the simple reference.
- No equivalence claim is made from an interval containing 0.

## Optional scope (locked before any score, in the brief's order; run after the core, each item stops on its own failure)

OPTIONAL SCOPE: a11_square, cbd, p6

1. **`a11_square`:** A11 overlap levels L0–L100 and neutral N0–N100, plus the P1A / P4 variants (square, neutral, no-change), for
   PAD and BCN.
   - The three arms are **rebuilt from their stored core state**, with no refit; they must reproduce their scored predictions to
     < 1e-12.
   - They are compared with the saved A11 and P1A arms (original controls) on identical rows.
2. **`cbd`:** CBDebug with its frozen P1B C2 choices.
   - **Corrected HAM is not available.** The P1B HAM split shares 507 lesions between training and test, and no lesion-disjoint HAM
     split has a frozen C2 choice. New tuning is not allowed, so HAM is not run.
3. **`p6`:** all seven P6 cells (`x1.p6_sets`), each split's frozen C2 settings from `choices_p6.json`, and C2 parity vs the saved P6
   C2 predictions (< 1e-9).
- A10 is inapplicable at inference by construction (X2 heads take W only).
- No new extraction and no multiclass runs.

## Cost and time

- **Rate.** US$0.1865 per hour; spend = (now − 1797341493 s) / 3600 × 0.1865.
- **Spend at registration:** US$21.4.
- **Estimates** (synthetic BCN-size fits: C2 4 s, X2-A 36 s, X2-B 35 s per split):
  - parity 0.6 h, core score 2.0 h, optional 1.5 h, regeneration 0.5 h, reporting 0.3 h — upper bounds of about 4.9 h, US$0.91.
- **Cap.** 6 hours for X2 in total, within the author's extension window.
- **Projected spend at the end:** ≤ US$22.4, with the reserve kept.
- Idle rental is counted continuously.

## Correction 1 (appended 2026-12-20 10:15 UTC, author-requested; after the core and optional scores)

**What failed.** The optional item `a11_square` stopped for PAD at 09:03 UTC with `AttributeError: module 'evaluate' has no attribute 'W'`.
- The runner had imported the adapter's `evaluate.py` under the module name `evaluate`. `p4.setup("pad")` then imported P27's module of
  the same name and received the cached adapter module instead.
- The failure came before any PAD optional prediction. BCN `a11_square`, CBDebug and all seven P6 cells were scored. Nothing else
  failed.

**Results seen before this correction:**
- the core family and verdicts (X2-A criterion met, X2-B not met);
- every descriptive core table;
- the optional BCN A11 / square, CBDebug and P6 tables.

**Fix: an implementation correction only.**
- The adapter's `evaluate.py` is loaded by file path under the module name `x2_adapter_evaluate` and is never registered as `evaluate`.
  This is the same isolation `data.p16_data` uses. The adapter files are unchanged.
- No arm, choice, view, endpoint, family, rule, tolerance or seed changes.
- `build_opt_tables` gains optional arguments whose defaults reproduce the original output.
- The new commands are `score_opt_pad` and `regen_opt_pad`.

**Before resuming** (`frozen_checks`, recorded privately in `x2_opt_pad_frozen_checks.json`):
- every committed X2 result file is unchanged since its commit;
- the PAD core checkpoint record sha1 is intact;
- the three PAD arms rebuilt from their stored numeric state reproduce their scored predictions (< 1e-12);
- the saved PAD predictions equal the unit's arrays exactly;
- `a11_square_pad` is the only stopped item.

**Resumed scope.** Only the PAD `a11_square` item, with no refit. The arms are rebuilt from the frozen core state.

**New outputs:** `x2_optional_pad.csv` and `x2_opt_dispositions_pad.json`. Every completed file is preserved unchanged, including
`x2_optional.csv` and `x2_opt_dispositions.json`.

**CBDebug audit** (author-requested diagnostic; no fit, no new arm, no retuning). `x2_cbd_audit.py` reads the saved X2 and P1B
CBDebug predictions, the P1B split builder and the trap-set tables. It reports:
- label orientation and class mapping;
- row and feature alignment and grouped splits;
- per-artifact P(artifact | malignant) − P(artifact | benign) in training vs test;
- the flag columns T2 / T4 erase;
- per-arm clean AUROC, AUROC within artifact-count strata, and Spearman correlation with the artifact count.
The output is `x2_cbd_audit.csv` (aggregates only).

**Code after Correction 1 (sha1):**

| file | sha1 |
|---|---|
| `x2_run.py` | 044db079ce67a2a102c32f82913820848a75950b |
| `x2_cbd_audit.py` | eb5a7cb64e9dc137e5bd2681d54d9730912ab29d |

The other files keep the hashes listed above.
