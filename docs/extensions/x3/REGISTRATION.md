# A73 X3: class-balanced within-original tilted triplet loss on frozen T4 (exploratory addendum, dated 2026-12-20)

Status: **exploratory ("x")**, on reused data. The author authorized it on 2026-12-20 ("I authorize X3 as described").

- Brief: `X3_AGENT.md`.
- Adapter: `X3_experiment.zip` (`x3_head.py`, `x3_eval.py`, `test_x3.py`), copied unchanged. Its 14 synthetic tests pass.
- This is one candidate and the last experiment. Every outcome leads to closeout. No X4, no substitute, no search.

## Known exposure

Every evaluation set has been scored before (am. 17 A8 / P3, X1, X2, X2-C/D).

**T4 at its fixed rule (A8 report):**
- inside-disc BCN: sensitivity 0.5928, specificity 0.9434;
- CBDebug: sensitivity 0.1901, specificity 0.8935.

**Prior outcomes:**
- X2-A criterion met;
- X2-B not met;
- X2-C failed;
- X2-D failed.

**Prior diagnostics also seen:**
- the X2-C/D CBDebug diagnostics (balanced accuracy at 0.5 for T4: 0.541);
- the CBDebug audit.

## Duplicate search

No earlier script implements a class-balanced, within-original log-mean-exp (tilted) loss. Searched for: logsumexp, tilt, log-mean-exp
and class-balanced, across all repository scripts. The logsumexp matches are softmax cross-entropy only (B4, v11, v15, v16, round 9).

## Candidate and fixed controls (frozen T4 transform, per split)

**Common to all arms:**
- PanDerm-L W blocks and every training triplet.
- The T4 within-class LEACE map on T4's own eligible columns (`vf.eligible` on the triplets, as frozen). Rare flags are treated as T4
  treats them. On CBDebug this keeps `patches` with 2 malignant originals, unlike X2-C/D.
- Each split's T4 `C` and λ (`choices_a8.json` PAD / BCN, `choices_a8_p3.json` CBDebug; status ok, C > 0, λ > 0).
- T4 block normalization, solver, convergence retry and inference.
- One ordinary whole image at inference. No test annotation or mask.

| row | definition | role |
|---|---|---|
| T4 | refit of frozen T4, verified < 1e-9 vs the am. 17 private predictions (clean, both disc positions, both A9 hair positions, neutral, A9 clean) | frozen reference |
| T4-prior | decision score p(1−π)/[p(1−π)+(1−p)π], with π the training prevalence over unique originals (equivalent to p > π); ranking metrics use the T4 scores | tests whether the threshold alone is enough |
| balanced | equal class mass, arithmetic mean of the three cross-entropies | isolates class weighting |
| **X3** | equal class mass, within-original tilted cross-entropy (tilt 1, natural log) | the only candidate |

**X3 objective:**
- Rᵢ = log((e^ℓᵢ,clean + e^ℓᵢ,inside + e^ℓᵢ,outside)/3)
- Dᵢ = ((zᵢ,clean − zᵢ,inside)² + (zᵢ,clean − zᵢ,outside)²)/2
- X3 = Σᵢ Rᵢ/(2n_yᵢ) + λ Σᵢ Dᵢ/N + ‖W‖²/(2CN)
- The intercept is unpenalized. The implementation is `x3_head.Head` (logsumexp).

**Shared rules for all arms:**
- Decision score strictly > 0.5 for every arm.
- No tuning control, threshold sweep, alternative tilt or per-dataset selection.
- Both controls are kept whatever the outcome.

**Train-only diagnostics** (they cannot trigger retuning): the mean largest view weight, and the fraction of triplets whose largest weight
exceeds 0.40.

## Data (no change)

- CBDebug split1–5 (groups = image ids, never patients).
- BCN E2 rs0–rs4 (lesion groups).
- PAD E5 (patients).
- The unchanged BCN A9 recipients, eligibility, neutral controls and donor mapping.
- Views are never counted as independent cases.
- No HAM and no multiclass.

## Endpoints and statistics (`x3_eval`, unrounded)

**Evaluation populations.**
- One `x1.Ev(folds, P)` per population (PAD, BCN, CBDebug disc and clean; BCN A9 hair), built after exact id, label, group and
  intervention alignment with X2.
- 10,000 grouped draws, seed 20261215, shared over arms and positions.
- Splits have equal weights.
- The worst position is the minimum of inside and outside, taken per arm and per draw before subtracting.
- Balanced accuracy (BACC) is computed per view before the minimum.

**Primary.**
- Worst-position binary BACC on BCN reversed disc and CBDebug reversed disc.
- X3 is compared with T4, T4-prior and balanced: family k = 6, with Bonferroni 99.1667 % and ordinary 95 % intervals.
- All six comparisons are reported.

**Safeguards (point values, not noninferiority tests).** AUROC and BACC vs T4 on seven endpoints: PAD, BCN and CBDebug clean; PAD, BCN and
CBDebug reversed; BCN transferred hair.

**Descriptive** (no decision):
- AUROC, BACC, sensitivity, specificity and accuracy;
- confusion counts, false-positive and false-negative changes and flips vs T4;
- the worst supported label × artifact group (n ≥ 20) and every unsupported cell;
- clean → test shifts, and neutral → hair changes;
- donor-block leave-one-out and donor-cluster sensitivity;
- comparisons with T2, X2-A and C2 where aligned.

X3 is untested on other encoders and overlap levels. T4 scores are never copied into a missing X3 row.

## Decision (`x3_eval.decide`; editorial; no fresh-test or clinical claim)

1. **unresolved:** a specified comparison is missing, or has < 9,900 valid draws.
2. **safeguard failed:** any of the seven endpoints shows an AUROC or BACC decline > 0.010 vs T4.
3. **insufficient improvement over T4:** X3 does not gain ≥ 0.010 BACC over T4 on both primary endpoints, with adjusted lower bounds
   > 0.
4. **incremental effect not established:** on neither primary endpoint do the adjusted lower bounds vs both T4-prior and balanced exceed
   0.
5. **control safeguard failed:** X3 trails T4-prior or balanced by > 0.010 BACC on either primary endpoint.
6. **criterion met:** none of the above. Only this supports recommending X3, and only for its balanced-accuracy objective.
   - If weighting or the prior shift accounts for the gain, this is stated plainly.
   - No control is promoted after the fact.
   - T4 stays visible.

## Integrity and stop rules

**Stops.** Leakage, corrupt inputs, T4 parity ≥ 1e-9, nonfinite values, missing views, nonconvergence after the established retry
(`core.material_failure`), restored-state parity ≥ 1e-9, or a budget / time failure. A stop is recorded as unresolved, without switching arms.

**Storage.**
- One score marker; atomic per-split checkpoints (namespace `x3`).
- Stored per split, privately: the numeric weights and normalization of T4, balanced and X3; the T4 reconstruction inputs (frozen choice
  + split / feature hashes); aligned per-image scores.
- Only verified incomplete units are resumed.

**Isolation.**
- Adapter modules are loaded by file path under unique names.
- The frozen X2 runner provides the helpers (its Correction 1 isolation).
- Paths: `/workspace/data/extensions/x3`, `results/extensions/x3`, `docs/extensions/x3`.
- No earlier registration, marker or result is changed.

## Preflight (no real-label fit)

- **Result:** `ok` True, from preflight at 12:05 UTC (`results/extensions/x3/x3_preflight.json`).
- **Choices:** every split has T4 status ok with C > 0 and λ > 0.
- **Alignment:**
  - test rows, labels, groups and intervention indicators equal X2's;
  - the saved T4 rows equal the A8 split rows;
  - view codes are {0, 1, 2};
  - train / test overlap is 0 for both ids and groups.
- **T4 eligible flags:**
  - CBDebug: presence + dark_corner, hair, gel_border, gel_bubble, ruler, ink, patches.
    - `patches` support is 2 malignant with / 356 without, and about 107 benign with. The X2-C/D rule excluded it; T4 keeps it, as frozen.
  - BCN: presence + mvig_in_roi, mvig_any, inkmark_in_roi.
  - PAD: presence.
- **Training prevalence over unique originals:** CBDebug ≈ 0.203; the other splits are in the preflight file.
- **A9:** 4,392 recipients, 389 donors and 6,050 rows, as saved.
- **Resources:**
  - 127 GB memory available, 61 GB disk free, cpu.max 6.72 cores.
  - Synthetic BCN-size fits: balanced 7 s, X3 8 s, T4-type PairHead 12.5 s (all converged).
- **Dry run.** A dry run of the table code on aliased saved T4 predictions was started and then stopped to save time. Table code is
  checked after scoring by regeneration; a table-only error would be corrected without refitting.

## Cost and time

- **Cap.** 3 additional hours total, from authorization at about 12:00 UTC to about 15:00 UTC, including integration, verification and
  on-machine reporting.
- **Rate.** US$0.1865 per hour; spend = (now − 1797341493 s)/3600 × 0.1865, idle time included.
- **Spend at registration:** US$22.12 (12:08 UTC).
- **Gate before each stage:** spend + stage + remaining stages + 0.5 h closeout + max(US$1, 15 %) ≤ US$25.
- **If infeasible:** X3 is skipped, completed work is preserved, and closeout follows.

## Code (sha1)

| file | sha1 |
|---|---|
| `x3/test_x3.py` | 5ed9c1047f44587346203ca7c230c06a57bf0a8b |
| `x3/x3_eval.py` | ab7a28b8847ff41ee6342fc190cbc0900f45f9d0 |
| `x3/x3_head.py` | f72a1a30452524e28fedd1820ec2ba0c98858094 |
| `x3/x3_run.py` | 6d4db6599e638db1bf954570a7b69a1fc37e6581 |
| `x3/x3_run.sh` | 4b2de1f66db0bf3cd1ffd3b7fee0e2b8d616258a |
| `x2/x2_run.py` (frozen helpers) | 044db079ce67a2a102c32f82913820848a75950b |

The adapter files are byte-identical to `X3_experiment.zip` (zip sha256 begins dfaba9f4c0ab4a8f; brief sha256 begins 720b9bb2d0030571).
