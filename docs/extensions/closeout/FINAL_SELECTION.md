# A73 closeout: register, published-baseline audit and final method selection (2026-12-20)

Experimentation is closed. There will be no X4, no substitute candidate and no search. This document is a retrospective selection on
reused data.

## 1. Frozen register (terminal states)

| study | design | outcome | terminal items |
|---|---|---|---|
| X1 | registered exploratory follow-up | final report `docs/extensions/x1_followup/REPORT.md` | B4 consistent-benefit rule not met |
| X2-A | presence LEACE on C2 rows | **criterion met** (+0.001 to +0.003 AUROC vs C2) | — |
| X2-B | presence + location LEACE | **criterion not met** | — |
| X2 optional | A11 / square, CBDebug, P6 | scored; PAD A11 / square after Correction 1 | HAM not run (507 overlapping lesions) |
| X2-C | + natural flags, C2 rows | **failed** (CBDebug −0.065 / −0.072 vs T2) | optional extras **cancelled by the author**; PAD P6 DINO stopped (identity 5.9e-5) |
| X2-D | + natural flags, map on all three views | **failed** (CBDebug −0.062 / −0.070 vs T2) | no extras (registered) |
| X3 | class-balanced, within-original tilted loss on T4 | **incremental effect not established** | untested on other encoders / overlap levels |

**Regeneration.** All regenerations are exact:
- X2: 5 / 5;
- X2-C/D: 6 / 6;
- X3: 3 / 3.

**Integrity checks.**
- Every earlier committed result and registration is unchanged (`git diff HEAD` on `results/`, the A8 / X1 / X2 documents and
  `PREREGISTRATION_FINAL.md` is empty).
- Private inventories: `x2_private_inventory.json`, `x2cd_private_inventory.json` and `x3_private_inventory.json` (names, sizes, sha256).
- Environment: `results/extensions/closeout/environment.json`.

**BACKUP GAP.** `/workspace` is **not** a persistent volume (`workspace_is_volume: false`).
- At risk: the private predictions, numeric states, checkpoints, markers, split ids, groups and donor assignments under
  `/workspace/data`. They exist only on this instance.
- No authorized durable copy was verified, and no private data was uploaded.
- Before any recycle, release or destruction, the owner must copy `/workspace/data/extensions/` (and `/workspace/data/final`,
  `/workspace/data/p16_cbdebug`) to authorized storage.

## 2. Published-baseline compatibility audit (CBDebug, P16)

Source: `results/extensions/closeout/baseline_audit.csv`, `_checks.csv`, `.json`.

**Three things kept separate:**
1. The **published** CBDebug AUROC: 0.580 ± 0.116.
2. The **qualified reproduction**: 0.498 ± 0.110, on P16's own 618-image tests, 5 splits × 3 seeds.
   - The ISIC LLM feedback list is unpublished. It was replaced by a fixed rule from the paper's prompt, decided before any run.
3. The **thesis location test** run in P16's environment (P16 `location.py`).

**Compatibility checks** (all pass):
- The X-series CBDebug test rows (565–570 per split) are a strict subset of P16's 618-image tests, with equal labels.
- 5–6 rows per split are absent from P16's location test.
- The location test uses the same disc renders and presence vectors (train_corr / reversed test) as the am. 17 CBDebug environment.
  Disc presence equals the X-series intervention flags on every row.
- AUROC direction is verified: the 15-run reproduction mean is recomputed exactly (0.4976).

**Paired comparison on the per-split intersection (560–565 images per split; 10,000 shared image draws; baseline = 3-seed mean).** This is
**intersection-only**: it does not replace the original benchmark, and headline values are not subtracted.

| method (training information) | clean AUROC | Δ vs reproduced CBDebug [95 %] | reversed-disc AUROC (worst) | Δ [95 %] |
|---|---|---|---|---|
| CBDebug, reproduced (BioMedCLIP concepts, PCBM, reweighting + concept Mixup, concept feedback) | 0.498 | — | 0.352 | — |
| C2 (PanDerm-L, labels only, balanced views) | 0.450 | −0.048 [−0.077, −0.020] | 0.428 | +0.075 [+0.046, +0.105] |
| X2-A (+ disc presence) | 0.452 | −0.046 [−0.075, −0.018] | 0.429 | +0.076 [+0.046, +0.106] |
| X2-C (+ natural flags) | 0.622 | +0.124 [+0.097, +0.151] | 0.603 | +0.250 [+0.223, +0.278] |
| T2 (+ natural flags, triplets) | 0.688 | +0.190 [+0.165, +0.215] | 0.676 | +0.324 [+0.298, +0.350] |
| **T4** (+ natural flags, triplets, pair penalty) | 0.686 | **+0.188 [+0.163, +0.213]** | 0.681 | **+0.328 [+0.302, +0.355]** |
| X3 (T4 + class-balanced tilted loss) | 0.684 | +0.186 [+0.160, +0.211] | 0.675 | +0.323 [+0.296, +0.350] |

**Training information differs.**
- CBDebug uses concept supervision and LLM-style feedback.
- The T-arms and X2-C use the trap sets' artifact flags at training.
- C2 and X2-A use no natural-artifact labels. They do not beat the reproduced CBDebug on its clean test.

**Which earlier method met the supervisor's reproduce-and-improve requirement?**
- On the **original, unaltered benchmark** (P16's own 618-image tests, all rows, the same seeds and splits): the earlier thesis arms
  a–d (`docs/REPLICATION_RESULTS.md`, P16 section). Arm b (DINOv2 lesion-masked + mask_cmc) reached 0.766 vs 0.498, Holm p 0.0004.
- The X-series / T-arms improve on the reproduced CBDebug only on the **intersection** (560–565 of 618 images). This is supporting
  evidence, not the benchmark.
- **Gap:** T4, the selected full method, has not been evaluated on all 618 P16 test images. The 53–58 images per split without disc
  renders were never featurized for it.

## 3. Final method selection (retrospective; `results/extensions/closeout/method_matrix.csv`)

Worst-position AUROC (balanced accuracy at > 0.5 in brackets):

| method | supervision | training views | annotations required | inference | PAD rev. | BCN rev. | BCN hair | CBDebug clean | CBDebug rev. |
|---|---|---|---|---|---|---|---|---|---|
| C2 | labels | 1 balanced view / original | none | whole image | 0.908 (0.845) | 0.875 (0.774) | 0.860 (0.767) | 0.452 (0.468) | 0.430 (0.461) |
| X2-A | + disc presence | C2 rows | disc presence | whole image | 0.911 (0.848) | 0.876 (0.776) | 0.861 (0.767) | 0.454 (0.469) | 0.431 (0.461) |
| X2-B | + location | C2 rows | disc presence + location | whole image | 0.911 (0.851) | 0.876 (0.776) | 0.861 (0.767) | 0.455 (0.470) | 0.428 (0.457) |
| X2-C | + natural flags | C2 rows | + natural flags | whole image | = X2-A (identity) | 0.874 (0.771) | 0.856 (0.763) | 0.622 (0.529) | 0.603 (0.522) |
| X2-D | + natural flags | C2 rows; map on 3 views | + natural flags | whole image | not run (identity) | 0.874 (0.770) | 0.856 (0.763) | 0.626 (0.525) | 0.605 (0.520) |
| T2 | + natural flags | triplets | + natural flags | whole image | 0.914 (0.848) | 0.875 (0.768) | 0.857 (0.760) | 0.687 (0.560) | 0.675 (0.555) |
| **T4** | + natural flags, pair penalty | triplets | + natural flags | whole image | **0.915** (0.848) | **0.881** (0.768) | **0.869** (0.763) | 0.685 (0.541) | **0.680** (0.539) |
| T4-prior | T4, threshold p > π | triplets | as T4 | whole image | 0.915 (0.848) | 0.881 (0.793) | 0.869 (0.783) | 0.685 (0.637) | 0.680 (0.628) |
| X3 | T4 + balanced tilted loss | triplets | as T4 | whole image | 0.915 (0.848) | 0.882 (0.790) | 0.872 (0.785) | 0.683 (0.625) | 0.675 (0.618) |

The intervals are in the matrix file. The paired intervals are in each study's family file.

**Selection.**
- **T4 remains the provisional full method for robustness.**
  - It has the best or tied-best ranking on every endpoint.
  - T4 − T2 AUROC is +0.006 on BCN disc [+0.001, +0.012], +0.011 on BCN hair [+0.006, +0.017] and +0.005 on CBDebug reversed
    [+0.001, +0.009]. It is ≈ 0 on PAD.
  - The consistency penalty therefore adds a small ranking gain. It does not improve the operating point: T4 − T2 balanced accuracy
    on CBDebug is −0.016.
- **C2 is the essential simple comparator.** View balance alone matches T1 (X1 P1B). X2-A adds a small, consistent gain when only disc
  labels exist.
- **Operating point.** If balanced accuracy is the objective, use T4 with its threshold at the training prevalence (T4-prior). It equals
  or beats re-weighted retraining (balanced, X3) and leaves ranking unchanged. This is a retrospective observation from a control, not a
  registered win.
- **Evidence favoring simpler arms:**
  - on PAD all arms are within 0.007 AUROC;
  - on BCN, C2 / X2-A trail T4 by only 0.005–0.009;
  - only CBDebug, with natural-artifact reversal, separates the arms strongly, and there the decisive factor is the natural-artifact
    annotation, not the triplet structure (X2-C closes about 70 % of the gap with single views).

**Negative findings kept:**
- X2-B (location) adds nothing.
- X2-C / X2-D failed the T2 target.
- X3's tilt has no effect beyond class weighting.
- B4 gives no consistent multiclass benefit.
- P6 encoders do not reproduce the T3 / T4 gains.

**Unsupported claims:**
- clinical superiority;
- generalization to unannotated artifacts;
- independent validation;
- multiclass improvement (B1 stays separate and was not improved).

## 4. Time and cost

- **Timeline.** X3 was authorized at about 12:00 UTC.
  - Registration frozen 12:08; score 12:08–12:51; regeneration 13:02.
  - Closeout 13:00–13:10.
  - About 1 h 10 min in total, within the 3-hour X3 cap.
- **Spend.** US$22.29 cumulative at closeout, idle time included, against the US$25 ceiling. US$2.71 of the ceiling is
  unused.
- **Idle runway.** At US$0.1865 / h, about 14.5 h until the ceiling, or about 9.1 h until the US$1 reserve.
  Idle rental keeps accruing.
- **Machine.** No shutdown was made. Machine control stays with the author.
