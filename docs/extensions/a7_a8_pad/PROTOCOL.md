# A73 amendment 17 — extension studies A7, PAD-B2 and A8 (registration of record)

Status: **registration of record for A73 amendment 17** (`docs/PREREGISTRATION_VF.md`, amendment 17, commit 5c8427b; the author's prompt
is in `docs/GPU_PROMPT_A7_A8_PAD.md`, commit 60539c6). This protocol is committed and pushed **before any real-data development fit** of
these studies. It does not change the official model (vF-img-PD), any existing result table or any primary verdict. Every result row of
these studies is marked **"\*"** (the author writes its wording); no row is labelled a confirmatory win, a fresh test or a clinical claim.

Reviewed source: branch `claude/festive-bohr-95evo5`, commit 60539c6a886e5e13eecc76d30da3193364192317 (the author's review snapshot was
2e609dc; the later commits up to 60539c6 are the amendment 16 code, amendment 17 and the prompt).

## 0. Order of events (these studies were motivated by seen results)

1. All of the following were seen before these studies were proposed:
   - the A73 am. 7 ablation (A0–A6) on PAD E5, BCN E2 and HAM10000;
   - the HAM rows later found to be affected by the mask mismatch;
   - the am. 12 PAD results;
   - the patient-separated PAD folds (padgroup) and the am. 15 PAD "\*" rows (vF-img-PD-LA BACC 0.681 vs 0.636 for plain argmax;
     SCC recall 0.255, MEL 0.654);
   - the location diagnostic (21:08 UTC, 17 Dec 2026).
2. The author's prompt came after these results. It discloses one finding as motivation: 163 of 164 missed SCC images were predicted
   BCC or ACK. That figure comes from an earlier exploratory analysis and is **motivation only, never a training target**.
3. Findings seen by the machine before this freeze, beyond those in the prompt:
   - am. 16 CBDebug consistency check: PASS;
   - am. 16 HAM rebuild: running, no corrected score yet when this protocol was written;
   - PAD "\*" τ choices per fold (vF-img-PD-LA τ = 0.5 in folds 0–3, 0 in fold 4);
   - the CBDebug location comparator rerun (P16 code): per-split values were printed in its log while it ran.

   No A7, B2 or A8 quantity on real data has been computed.

## 1. Known prior results (reference values, reversed-test AUROC unless stated)

| Benchmark | Position | A0 | A1 | A2 | A3 | A4 | A5 | A6 |
|---|---|---|---|---|---|---|---|---|
| PAD E5 | inside | 0.542 | 0.424 | 0.560 | 0.555 | 0.761 | 0.766 | 0.731 |
| PAD E5 | outside | 0.572 | 0.855 | 0.617 | 0.622 | 0.778 | 0.775 | 0.808 |
| BCN E2 | inside | 0.387 | 0.450 | 0.482 | 0.484 | 0.759 | 0.763 | 0.756 |
| BCN E2 | outside | 0.521 | 0.852 | 0.588 | 0.593 | 0.791 | 0.791 | 0.804 |

- **PAD clean AUROC:** A1 0.841 (inside fit) / 0.855 (outside fit); A4 0.878 / 0.888.
- **HAM:** the original rows are superseded by A73 am. 16. Only the corrected HAM rows are used here, read explicitly from
  `complete_rows/loc_ham_am16.csv`, `ablation_rows/ham_am16*.csv` and `loc_ham_am16_scores.csv.gz` / `ablation_ham_am16_scores.csv.gz`.
  The historical aggregate `ablation.csv` is never used.
- **PAD six-class, patient folds** (pooled 2,298):

  | Method | Accuracy | BACC |
  |---|---|---|
  | vF-img-PD | 0.759 | 0.636 |
  | vF-img-PD-LA (B1) | 0.752 | 0.681 |
  | PanDerm-L | 0.734 | 0.645 |
  | DermLIP ViT-B/16 | 0.743 | 0.643 |
  | DermLIP PanDerm-B | 0.721 | 0.637 |

## 2. Data, splits and trusted sources (unchanged; never repaired)

- **PAD E5.** `/workspace/data/final/loc/table_e5.csv`: 2,166 feasible images, 1,319 patients. Split train / val / test = 1,513 / 324 / 329
  (patient-disjoint, P27). Disc present: 741 / 163 (training-environment validation, `present_e5`) / 169 (reversed).
  - P27 masks: `masks224.npy` (shared U-Net) and placements `place.pkl`.
  - Bootstrap unit: patient.
- **BCN E2.** `v7l_p1` `common.load_df()`, `fold_ids`, `split_idx(df, fo, "rs<k>")`, k = 0..4 (lesion-disjoint re-splits).
  - Feasible images: `disc_table.csv` (12,131 of 12,413).
  - Presence vectors: `wtss.synthetic.presence_vector`, seed 0. Training `train_corr`, validation `train_corr`, test `test_rev`.
  - Natural flags: `C.flags`.
  - Bootstrap: lesions within split, equal split means (`boot.FoldBoot`).
- **HAM10000 (P3).** `/workspace/data/final/hamloc/table.csv` (9,789 feasible), the original DermLIP split; corrected am. 16 lesion block
  (`a3_hamloc_clean`). Bootstrap unit: lesion cluster (`e7_meta`).
  - **Never** use the native-mask cache `e6_v7.npy` for no-disc rows.
  - HAM A2 / A5 are not refitted, and no contrast that needs them is formed.
- **CBDebug E3 (P3).** P16 `images224.npz`, `masks224.npy`, `location/presence.pkl`, `disc_images.npz`, splits 1–5. The am. 11 bank
  check passed (`results/final/cbdebug_rerun/bank_check.json`) and the am. 16 consistency check passed (`results/final/cbd_am16_check.json`).
  Bootstrap: image within split (no patient claims). Repeated IDs across splits are counted and disclosed.
- **PAD six-class.** `padgroup.folds()`, fold hash beginning `9cc2d81c00ab`.
  - Asserted every run: 2,298 images; 1,373 patients; no shared patients within a fold; exactly one held-out prediction per image;
    16 byte-identical pairs (32 images, `padgroup.dup32`).
  - Class order from metadata (`padgroup.pad_classes`): NEV, BCC, ACK, SEK, SCC, MEL; support 244, 845, 730, 235, 192, 52.
  - Outer fold k: test k, validation (k+1) mod 5, train the remaining three.

The runner records the sha1 of every input table, feature file and prediction file it reads in `results/extensions/a7_a8_pad/manifest.json`.

## 3. Allowed information and forbidden inputs

- **Allowed for fitting:** training rows, their labels and their training flags (rendered disc presence; BCN natural flags as
  registered).
- **Allowed for selection:** the registered training-environment validation rows.
- **Lesion masks:** the registered lesion masks (P27 / P26 U-Net, HAM manual segmentation via `hamloc/masks224.npz`, P16) may define
  views; they are needed at inference for A1 / A6 / A7.
- **Forbidden as prediction inputs:** test labels, artifact flags, clean twins, artifact masks, location labels and outcome-based routing.
- **Forbidden for selection:** reversed-test, clean-test or oracle-position results.

## 4. A7 — masked-only features with within-class LEACE

- **Arm.** `ablate.Arm` convention `(w=False, l="masked", e=True)`: the first 2,048 columns of block 5 (PanDerm-L masked view, 8-view D4
  mean, v8 pooling). Before use, the runner asserts:
  - the column slice equals A1's selection (`Arm("A1")._sel`), with identical image IDs and block order;
  - with erasure disabled, A7 reproduces A1 exactly at identical settings (unit test plus a real-data identity check at A1's locked
    settings);
  - with no eligible flag, erasure is the identity.
- **Erasure.** Erasure = `vf.leace_map` on the masked block over the eligible training flags (`vf.eligible`), as A4. Each flag's support
  and eligibility are logged.
- **Fits and selection.** One fit per position and split (PAD: 1 split; BCN: 5; HAM: 1; CBDebug: 5). Selection:
  - α ∈ {0.5, 1}, C ∈ {0.3, 1, 3, 10, 30}, by training-environment validation AUROC;
  - ties go to the smaller α, then the smaller C;
  - single-block weight α, as A1.
- **Matched-settings arm "A7@A1".** A7 is also fitted at A1's frozen α / C per position and split, to isolate erasure.
- **References.**
  - A0: saved per-image predictions.
  - A1–A6 (PAD, BCN): **declared deterministic control refits at their locked, already-recorded settings** (`ablation_rows/{pad,bcn}.csv`
    α / C). These are needed because per-image predictions were never saved. Each refit is accepted only if it reproduces the
    published point AUROC (|Δ| ≤ 1e-6, CPU float64 vs the original GPU float64 fit). If it does not, that reference is marked
    unavailable for paired contrasts and its historical point estimate is reported separately.
  - HAM: A1 / A3 / A4 / A6 from the am. 16 saved per-image scores; A0 from its saved probes; A2 / A5 historical point values only.
- **Engineering correction (author, 2026-12-17; before any real-data fit).** The earlier acceptance rule (|ΔAUROC| ≤ 1e-6 vs the
  GPU-fitted originals) is replaced, because one tied or flipped pair moves AUROC by about 1e-5 on 329 test images. Under the old rule a
  GPU → CPU rounding difference would make A1 / A4 "unavailable" and remove both primary A7 contrasts. New rule:
  - **Same device for every fit.** A7, A7@A1 and every A1–A6 reference refit run on the CPU in float64 with CUDA hidden, including
    `ablate.Arm`'s BlockProbe (forced to the CPU; asserted).
  - **Acceptance.** A refit is accepted as the paired reference only if every |ΔAUROC| vs the published value (inside / outside ×
    reversed / clean) is ≤ 0.005. Each row reports the published value, the refit value and Δ.
  - **Otherwise unavailable.** Beyond 0.005 the reference is "unavailable", as before.
  - **Scope.** The same rule governs every place the A8 or transfer code uses A1 / A4 / A5 / A6 refits. Their only access path is the
    A7 stage's accepted CPU refits (`stages.accepted_reference_predictions`).
  - **Tests.** A fixture refit off by 1e-4 is accepted; one off by 0.01 is refused.
- **Primary contrasts.** A7 − A1 (inside) and A7 − A4 (outside), reversed AUROC, on PAD E5 and BCN E2. That is the 4-contrast family,
  with Bonferroni percentiles 100·0.025/4 and 100·(1 − 0.025/4).
- **Descriptive comparisons:**
  - A7 vs A0, A4 (inside), A1 (outside), A5, A6;
  - A7 vs A6 (ring);
  - clean scores and clean − reversed;
  - the worse position;
  - the outside − inside difference of gains over A0, and its paired difference from A1's interaction;
  - BACC, sensitivity and specificity at the registered decision threshold (argmax, i.e. 0.5);
  - paired clean → outside decision flips.
- **Engineering targets (descriptive, not gates):** inside within 0.02 of A4; outside within 0.02 of A1; clean within 0.02 of A1.
- **Timing.** A7 inference timing is measured separately from the official cost timing, and only after it.


### Engineering findings, 2026-12-18 01:50 UTC (before any real-data A7 / B2 / A8 work; no extension score, fit or dev stage has run)
Author's instructions, implemented and tested. Registrations, selection rules, budget, priorities and original jobs are unchanged.
1. **A8 validation / test environments.** `a8_sets().env` asked for disc features for every validation / test row, but extension renders (padx) exist only for training originals with no disc.
   - Fix: `core.env_blocks` loads disc features only for `rows[pres]` and writes them into the clean arrays at `pres`.
   - `pos_blocks` refuses an extension render for any non-training row.
   - No validation / test artifact twins are generated.
   - Tests: a fixture whose validation / test rows mix disc-present and disc-absent, with no features for the absent rows, checks exact alignment. Also tested: no present rows means the disc loader is never called; a misaligned presence vector raises.
2. **A8 sensitivity.**
   - Clean → position Δp, flip rate and margin shift are now reported per class on the **actually intervened** images, with `n`, `n_intervened` and `n_class_total`.
   - The full-population summary is kept as separate rows (`population` column).
   - Tested.
3. **Queue preflight.** AM12_DONE was logged although the first BCN am. 12 run failed. Completion now also requires:
   - the sentinels AM12B_DONE and EFF_BCN_FIX_DONE;
   - the success lines 'abl12 bcn2 exit 0', 'effic bcn2 exit 0', 'effic perf2 exit 0', 'effeat cost exit 0', 'a3 loc_ham_am16 (3) exit 0', 'ablate ham_am16 exit 0' and 'a3 loc_cbdebug3 exit 0';
   - non-empty validated outputs: bcn_am12.csv, pad_am12.csv, loc_ham_am16.csv, ham_am16.csv and loc_cbdebug.csv;
   - the exclusive cost timing finished (LANE_G_DONE once it has started).
   - Orchestrator scripts started as ./x.sh (detected through their launch directory) now also block.
   - Tests added.
4. **A8 per-image predictions** are saved privately: `PRIV/a8_predictions_<ds>.csv.gz` (not committed). Columns: image ID, group ID, split, arm, position, intervention indicator, label and P(class 1).
   - `core.check_aligned` asserts identical (split, image, group) order across every arm and position before any paired analysis.
   - Tested.
5. Test suite: 45 passed (CPU, CUDA hidden).

### Engineering review fixes, 2026-12-18 ~03:15 UTC (before any real-data extension work; no extension score, fit or dev stage has run; no new P1 score seen)
Author's instructions from an independent repository review. Engineering only: hypotheses, arms, grids, splits, endpoints, selection rules, budget and queue isolation are unchanged.
1. **A8 alignment (P0).** The old `check_aligned(frames)` compared frames from different BCN splits.
   - Now `core.check_aligned_by_split` groups by (dataset, split). Within each group it requires the same (image, group, label) sequence in every (arm, position, test) block, with no repeated image.
   - Used by both the A7 and the A8 scorers before any paired analysis.
   - Integration test: 5 folds with distinct image and group IDs × 5 arms through the real `_score_a8` passes; a block shuffled within one fold fails; a permuted test-ID vector fails.
2. **Material failure (P0), as operationalized here.** The registered retry (×4 iterations when the limit is hit) runs inside the head. A fit is a material failure if it is still unconverged after the retry, or has non-finite weights or objective.
   - A failed development candidate is never selected (`core.select_valid`). An arm stops for a split only if every candidate fails.
   - At scoring, the frozen fit is checked again. A failure there stops that arm (for the dataset), and its contrasts are reported "unavailable".
   - Each arm reports `n_failed_dev_candidates`, so the stricter reading of §6 ("a material failure stops that arm") can be applied by the reader.
3. **A7 per-image predictions (P0)** go to `PRIV/<study>_predictions.csv.gz`, never committed. Columns: dataset, split, image, group, label, position, intervened, arm, test, P(class 1).
4. **Interrupted-score recovery (P0).** `run.Checkpoints` stores one verified unit per (dataset, split, position, arm) under `PRIV/checkpoints/<study>/`.
   - Each unit carries the protocol hash, input-feature hash, split hash (IDs, labels, groups, presence) and frozen-configuration hash, plus a SHA-1 of its arrays.
   - On resume a unit is reused only if all of these match. A mismatch or corruption refuses the run.
   - The PAD six-class vF refits are checkpointed per fold.
   - Tested with a simulated crash after 12 of 25 units: the rerun reuses 12 and computes 13.
5. **HAM inputs.** The extension reads only the am. 16 corrected HAM rows and predictions. The canonical aggregate tables are `results/final/canonical/` (main checkout, `canon.py`).
6. **Reporting (P1).**
   - B2: per-fold and pooled metrics on the full set and on the set without the 32 byte-identical images. The metrics are weighted and macro F1; per-class support, patients, FP / FN, recall and precision; fixes and breaks vs B0; OvR AUROC / AP; log loss, Brier and top-label ECE on the original probabilities. The k = 10 family is repeated on the duplicate-excluded subset as a labelled sensitivity analysis (no retuning).
   - Location: AUROC, BACC, sensitivity and specificity with 95 % intervals; clean − reversed degradation; A8 vs A0 / A1 / A4 / A5 / A7 (only references accepted in the A7 stage); interactions and interaction differences.
   - `report` builds REPORT.md and plots from the aggregate CSVs. `resume` runs the next pending registered step in its own gated process, so completed steps are never rerun.
7. **P3.** Studies `a7_p3` / `a8_p3` cover the corrected HAM (T2) and the rebuilt CBDebug (5 splits), with A4 kept as the registered reference model. HAM A2 / A5 were not refitted under am. 16, so contrasts against them are "unavailable".
   - A8 HAM needs renders and W features for the 5,803 training originals without a disc (`a8_ham_extract`, GPU). CBDebug needs no extraction (registered disc renders cover every feasible image).
8. **P4** (`p4.py`, §7) runs on PAD E5:
   - square (equal area, centred on the disc placement) and neutral-disc renders for each position, plus one no-change render, with a pixel audit before any score;
   - frozen heads A1 / A4 / A7 / T1–T4, each asserted to reproduce its scored predictions;
   - DermLIP transfer, and artifact-label sensitivity with the am. 12 generators;
   - A7 timing, measured after the official timing.
   - Deferred, with cost and dependency in `REGISTRY.md`: P4.1 / P4.2 on BCN E2 (~3.5 h) and the masked-only DermLIP arms (~0.7 h).
9. **Registry.** `run.py registry --write` writes `results/extensions/a7_a8_pad/REGISTRY.md` / `registry.json`: every registered experiment with status, dependency, estimated hours and US$, and the exact resume command. About 16 h ≈ US$ 3.3 in total if everything runs.
10. Test suite: 64 passed (CPU, CUDA hidden, 1 thread). None of the new code has run on real data: it waits for the original queue, as before.

### Author's decision on grid failures, 2026-12-18 10:35 UTC (pushed before any development stage runs under it; no extension test score exists)
Author (verbatim in substance): keep the rule of the engineering note above for A8 **and A7** grid failures, and add one guard.
1. A grid setting that fails the material-failure check (still unconverged after the registered retry, or non-finite weights / objective) is never chosen.
2. The arm stops if no usable setting is left, **or** (guard) if more than half of its grid settings fail:
   - T0 / T1 / T2 (5 settings): more than 2;
   - T3 / T4 (15 settings): more than 7;
   - A7 (10 settings, α × C): more than 5.
   The guard is applied per arm and split (A7: per dataset, position and split). A stopped A7 is stopped at that position for the dataset; a stopped A8 arm is stopped for the dataset. Its contrasts are "unavailable".
3. The chosen setting must pass the same check again at scoring, or the arm stops then.
4. Reported for every arm and split: settings tried, settings failed (with C, λ or α, and the optimiser message), and whether the guard fired.
   Files: `<study>_grid_report.csv` at development, plus arm-status rows in the results.
5. The same rule applies to P4's own reselections (DermLIP triplets, artifact-label sensitivity).
Implementation: `core.guarded_select`, `core.material_failure` (A8 PairHead and A7 BlockProbe), `stages.select8`, `run.a7_dev`, `stages._score_a7` / `_score_a8`, `p4.py`. Tests: guard thresholds for the 5 / 15 / 10 grids, select8, the grid report, the A7 wrapper (70 passed).
Disclosure: a first `a7_dev a7` run started at 10:17 UTC, before this decision. It printed validation-only choices for PAD E5 inside / outside, then the agent stopped it at ~10:20, before it wrote anything. All development reruns from scratch under this rule. P4 scoring now also has a one-time marker (start / done, never deleted), like the other scores.

## 5. PAD — constrained class-specific decision adjustment (B0–B3)

- **Methods.** vF-img-PD (image-only, the registered patient-fold fits), PanDerm-L, DermLIP ViT-B/16 and DermLIP PanDerm-B (their code).
- **Validation probabilities.** Fold-specific, from the same training-only fits:
  - vF-img-PD: the deterministic refit at its recorded per-fold choice, as `d7.pad_star` did. Asserted |ΔP_test| < 1e-8 against the
    saved held-out predictions, then predicted on the validation fold.
  - Probes: `/workspace/data/final/padgroup/{panderm,dl,DermLIP_*}_fold{k}_valtest.csv` (am. 15 per-fold reruns; test part asserted equal
    to the saved predictions).
  - **Never** validation rows from the pooled OOF CSV.
- **B0.** Argmax.
- **B1.** Am. 15 exactly: τ ∈ {0, 0.5, 1} with training priors; maximum validation BACC subject to accuracy ≥ B0 − 0.010; ties go to the
  smaller τ. Parity check against `padgroup_la_star.csv` / `padgroup_la_star_tau.json`.
- **B2.** Notation: p = base probabilities; π = outer-training class frequencies (all six classes required); natural logs.

  ```
  base_tau[c] = -tau * log(pi[c]);   b = center(base_tau + delta)
  decision = argmax_c( log(max(p[c], 1e-12)) + b[c] )        (ties -> lowest class index)
  objective = macro_recall - rho * mean(center(delta)^2);    constraint: accuracy >= accuracy(B0, same rows) - 0.010
  ```

  - **Candidates:** τ ∈ {0, 0.5, 1} × δ ∈ {−0.25, 0, +0.25}⁶, at most 2,187 candidates, enumerated in deterministic chunks.
  - **Tie order** (objective within 1e-12): higher accuracy, then smaller ‖b‖₂, then smaller τ, then lexicographically smaller δ.
  - **ρ selection:**
    - ρ ∈ {0.01, 0.05, 0.20}, chosen by inner 3-way `StratifiedGroupKFold(shuffle=True, random_state=20261215)` on the outer
      validation rows (groups = patients);
    - for each ρ, fit on two parts (constraint there) and decide the held-out third; pool the three held-out decision vectors;
    - pick the highest pooled BACC with pooled accuracy ≥ pooled B0 − 0.010; ties go to higher accuracy, then the larger ρ;
    - if no ρ qualifies, B2 = B0.
  - **Support fallbacks:**
    - if 3 parts cannot hold every class in each fitting pair, try 2 parts (same seed);
    - if that also fails, use ρ = 0.20 on all validation rows (small-sample fallback, flagged);
    - if a class is absent from the full validation fold, B2 = B0 for that fold (disclosed).
  - **Refit:** at the chosen ρ on all outer validation rows, with the same floor.
- **B3.** The same candidates with ρ = 0, fitted on all outer validation rows (diagnostic only).
- **Freezing and logging.** All four methods × five folds × B1–B3 are frozen and pushed before any outer-test decision is evaluated.
  Priors, candidate and feasible counts, bias vectors, validation metrics and fallbacks are logged.
- **Probabilities are unchanged:** log loss, Brier and AUROC / AP are computed from the original probabilities. No calibration claim.
- **Evaluation.** Pooled 2,298 decisions and per fold. Reported quantities:
  - accuracy, BACC, weighted and macro F1;
  - per-class support, recall, precision, FP and FN; confusion matrices; fixes and breaks vs B0;
  - one-vs-rest AUROC and AP;
  - SCC → BCC / ACK errors, MEL errors;
  - absent predicted classes;
  - patients per class.

  Everything is repeated without the 32 byte-identical images (no retuning).
- **Primary family (k = 10).** Five comparisons × {accuracy, BACC}:
  - ours B2 − ours B0;
  - ours B2 − ours B1;
  - ours B2 − each competitor's B2 (3 comparisons).

  Bootstrap: patients resampled within held-out folds, pooled metrics recomputed, 10,000 draws, seed 20261215.
- **Engineering aspirations (not gates):** BACC ≥ 0.70, accuracy ≥ 0.75, SCC recall ≥ 0.35, MEL recall ≥ 0.65. A benefit shared by every
  model supports the decision strategy, not a model advantage.

## 6. A8 — paired counterfactual consistency (T0–T4)

- **Features.** Frozen PanDerm-L whole-image W blocks (L15, L18, L21, G; `pdfeat`, 8-view D4 mean); no lesion mask at inference.
- **Triplets.** (clean, inside, outside) of the same original, same label, same geometry (registered placements). Every eligible
  training original gets both positions, whatever its original disc presence. No test example is synthesized.
  - **BCN:** `pd/bcnloc_{inside,outside}.npz` cover all 12,131 feasible images; no new extraction.
  - **PAD E5:** `pd/padloc_{inside,outside}.npz` cover only the 1,073 disc-present images. The 772 training originals without a disc
    need renders (`P27.render(P27.load(n), place[n][pos])`, lossless PNG) and `pdfeat` W features: 1,544 renders, ≈ 5 GPU-min.
    This waits for the queue and the timing run to finish. If it cannot be completed, the PAD A8 primary is deferred; no
    presence-selected subset is used as a substitute.
- **Arms.** Same examples, labels and aggregate weights for T1–T4.

  | ID | Training rows | Erasure | Pair penalty |
  |---|---|---|---|
  | T0 | original correlated environment, each original once | off | off |
  | T1 | clean / inside / outside triplets | off | off |
  | T2 | triplets | within-class LEACE | off |
  | T3 = A8 | triplets | off | on |
  | T4 | triplets | within-class LEACE | on |

  - T0 (shared head): a present case's position is fixed by the parity of the first byte of sha1(image id) (even = inside).
  - T2 / T4 flags: disc presence 0 / 1 / 1, plus the BCN natural flags repeated across the triplet; eligibility `vf.eligible` on the
    triplet rows; the same fitted map is applied to every variant.
- **Head and objective.** Two-logit linear head on BlockProbe features (per-block training standardization and unit norm, block
  weights 1). Statistics are fitted on the arm's own training rows (triplet rows equally weighted). z = logit₁ − logit₀.

  ```
  L_i = mean over the original's variants of the cross-entropy;  D_i = ((z_c - z_in)^2 + (z_c - z_out)^2) / 2
  loss = mean_i( L_i + lambda * D_i ) + ||W||^2 / (2 * C * N_originals)      (unpenalized intercepts; W = both logit columns)
  ```

  - At λ = 0, T0 equals BlockProbe at C exactly. T1 equals BlockProbe on the stacked triplets at C/3, so effective C is not tripled.
  - D depends only on the margin, so a common shift of both logits is not penalized.
  - Solver: float64 L-BFGS-B on CPU (CUDA hidden), analytic gradients, ftol 1e-10, maxiter 500 (one retry ×4, as BlockProbe).
  - Logged: convergence, objective components, margin scale. A material failure stops that arm.
- **Selection.**
  - C ∈ {0.3, 1, 3, 10, 30}; λ ∈ {0.01, 0.1, 1.0} for T3 / T4.
  - Criterion: the mean of inside and outside AUROC on the two training-environment validation sets (registered val presence placed
    inside / outside).
  - Ties go to the smaller λ, then the smaller C.
  - One frozen head scores inside, outside and clean; identical clean predictions are asserted.
- **Primary family (k = 4).** T3 − T1 and T4 − T2 on min(inside, outside) reversed AUROC, PAD E5 and BCN E2. The minimum is recomputed
  per arm inside every bootstrap draw, after the fold aggregation.
- **Descriptive.**
  - Contrasts: T4 − T3, T2 − T1, T1 − T0; each position.
  - Clean scores; comparisons with A1, A4, A5, A7.
  - Sensitivity: mean |Δp|, flip rate and signed margin shift clean → position, by class, with counts.
  - If only T1 improves, the gain is attributed to augmentation.

## 7. Transfer and negative controls (P4; registered now, run only if the core studies are secured and budget allows)

1. **Unseen artifact family.** No authorized, source-disjoint, geometrically matched real transplant benchmark is cached on this
   machine, so this is a prespecified **synthetic stress test** with a novel shape: a filled axis-aligned square of the disc's area
   (side = 27·√π/2 px on the 224 grid), the same black fill, and the same placement rule and feasibility thresholds. Frozen
   disc-trained heads (A1, A4, A7, T1–T4) are applied; nothing is tuned on it. Labelled a synthetic limitation.
2. **Occlusion control.** Equal-area, same-position neutral disc (fill = `MEAN_RGB`, the pipeline's own mask fill) and a no-change
   render through the identical pipeline. Prediction shifts and AUROC are compared. Rendering failures and mask-boundary effects are
   reported before any score. A neutral shape can itself be a cue.
3. **DermLIP transfer (PAD E5).**
   - Available: native DermLIP PanDerm-B whole-image features for clean / inside / outside
     (`/workspace/data/final/loc/feat_DermLIP_PanDerm-B_*.npz`).
   - Arms: the official probe (its saved predictions), a matched whole-image probe with and without within-class LEACE, and triplet
     augmentation with and without the A8 penalty.
   - The masked-only DermLIP arms need new masked-view extraction. That is a cost item estimated in the manifest and run only if the
     budget allows; otherwise "deferred" with that dependency.
   - Am. 14 natural-classification scores are not repeated.
4. **Artifact-label sensitivity (PAD).** A7 and T4 with 10 % noisy training flags and with the am. 12 10 %-labelled training detector's
   flags, beside true flags, reusing the am. 12 flag generators (`abl12.py`).

## 8. Execution integrity

- **Runner.** `scripts/replication/extensions/a7_a8_pad/run.py` is a separate runner; it is not hooked into `/workspace/orch`.
  - The default invocation is a read-only preflight and dry run, and never scores.
  - Stages: `preflight`, `audit`, `dev` (validation-only fits and choices), `freeze` (commit + push choices, verify the remote), `score`,
    `report`.
  - Each stage refuses to run while the original queue is active, judged from its orchestrator scripts, worker processes, the
    `final.log` sentinels and the GPU process list.
- **Locks and markers.** A nonblocking exclusive lock is held at `/workspace/data/extensions/a7_a8_pad/run.lock`. Atomic score markers
  are keyed by sha1(protocol, dataset, split, arm, frozen config) under `/workspace/data/extensions/a7_a8_pad/markers/`:
  - a start record is written before evaluation;
  - a completed score or a mismatched hash is refused;
  - markers are never deleted.
- **Tests.**
  - Before every freeze, shuffling held-out labels or changing held-out features must not change development settings (synthetic
    sentinels).
  - Every listed unit and integration test lives under `tests/extensions/a7_a8_pad/` and runs on synthetic fixtures (1 thread,
    CUDA hidden).
- **Bootstrap.** 10,000 paired draws, seed 20261215, shared indices for every arm and position. Both empirical tails are counted with a
  finite-draw correction, p = (1 + #)/(B + 1); p = 0 is never printed. Usable / undefined draw counts are reported.
- **Spend.**
  - Ceiling: US$25 cumulative since P1, rate US$0.1865/h, spend = (now − 1797341493)/3600 × 0.1865.
  - A stage starts only if projected spend plus a margin of max(US$1, 15 % of the proposed remaining spend) stays under the ceiling.
  - No new rental, paid service, licence acceptance or upload.
- **Budget order.** P0 (now; code, tests, manifests) → P1 (A7 PAD / BCN, then PAD B2; B2 first if ready first) → P2 (A8 PAD / BCN) →
  P3 (A7 / A8 on corrected HAM and on CBDebug) → P4.
- **Privacy.** Per-image predictions stay in `/workspace/data/extensions/a7_a8_pad/` (private). Only de-identified aggregates,
  provenance and hashes are committed.

## 9. Failure handling

- A failed integrity assertion stops that study's stage and is reported. Independent studies continue.
- A missing reference prediction means that paired contrast is "unavailable"; it is never rebuilt from aggregates.
- No threshold search, substitute control, new model family or retry against the same test set after scoring.
