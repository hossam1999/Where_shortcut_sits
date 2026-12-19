# A7 / PAD-B2 / A8 extension STATUS (append-only, UTC)

- 2026-12-17 21:30 — Started under A73 am. 17. Isolated detached worktree /workspace/wt_ext at 60539c6 (no new branch; pushes go to claude/festive-bohr-95evo5).
  - Inventory: the original queue is active (after2.sh G2 / lanes A / B, am12.sh, g1b.sh, ham16.sh; abl12 bcn, budget_bcn outside, effeat W, cbdrerun loc). Spend US$10.43 of the US$25 cap.
  - No earlier implementation of A7 / B2 / A8 exists in the repository.
  - Order of events: these studies were proposed after the ablation, PAD and location results were seen (PROTOCOL.md §0).
- 2026-12-17 21:30 — PROTOCOL.md committed as the registration of record, before any real-data development fit.
- 2026-12-17 21:40 — Code pushed: core (B2 / A8 / A7 / bootstrap helpers / d×d LEACE), runner (preflight, guards, lock, markers, freeze-on-remote check), stages; 33 fixture tests pass (1 thread, CUDA hidden). Real-data stages are blocked by the active queue (runner preflight: ACTIVE). Engineering note: A8 T2 / T4 LEACE uses the d×d form of the same within-class LEACE map (core.leace_dxd, armv4's formula on the CPU), because the n×n Gram form of v8dev.leace is impractical at the ~22k triplet rows per BCN split. It is checked equal to v8dev.leace on fixtures.
- 2026-12-17 21:50 — **Engineering correction (author), before any real-data fit or development stage:**
  - The reference-refit acceptance rule changes from |ΔAUROC| ≤ 1e-6 (vs GPU originals) to ≤ 0.005 on every inside / outside × reversed / clean cell.
  - Every fit (A7, A7@A1, A1–A6 refits including ablate.Arm's BlockProbe) runs on the CPU in float64 with CUDA hidden; this is forced and asserted.
  - Each row reports the published value, the refit value and Δ. Beyond 0.005 the reference is unavailable.
  - The same rule applies to A8 / transfer uses of A1 / A4 / A5 / A6, via stages.accepted_reference_predictions.
  - Tests: 1e-4 accepted, 0.01 refused, boundary, missing cells, CPU guard. 37 fixture tests pass.
  - PROTOCOL.md §4 amended in place with a dated note.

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

## 2026-12-18 ~03:15 UTC — engineering review fixes (no extension fit or score has run; no new P1 score seen)
- P0: per-split alignment checks (A7 + A8); the material-failure rule in selection and again at scoring; private A7 per-image predictions; verified per-unit checkpoints with feature, split and configuration hashes (interrupted scores resume without recomputation).
- P1: full PAD B2 metrics (per fold, duplicate-excluded subset, probability metrics); location BACC / sensitivity / specificity / degradation / references / interactions; real `report` and `resume`.
- P2 / P3: `a7_p3` / `a8_p3` (corrected HAM, rebuilt CBDebug), `a8_ham_extract`. P4: `p4_extract` / `p4_score`. Registry of every experiment (`run.py registry --write`).
- Details: PROTOCOL.md §4, "Engineering review fixes". 64 tests passed. Real-data work still waits for the original queue.

## 2026-12-18 10:20 UTC — extension development started (original queue FINISHED)
- Validation-only stages, one at a time: b2_dev, a7_dev a7, a8_pad_extract, a8_dev a8. No freeze and no test score yet.
- b2_dev stopped on its own integrity check: the saved probe val/test files differ from the saved test probabilities by at most 1.7e-6 (float32 CSV storage; same argmax for every image). The tolerance went from 1e-6 to 1e-5 (engineering; not a registered quantity), and b2_dev reruns after the chain.

## 2026-12-18 10:24 UTC — author's grid-failure rule (more-than-half guard) implemented, tested and pushed before development
- The 10:17 a7_dev run (started before the decision) was stopped at ~10:20 with nothing written. Development restarts from scratch under the rule.
- P4 scoring now has its one-time marker. 70 tests passed.
- 2026-12-18 10:27 — PAD B2 development choices written (validation rows only; B1 parity with am. 15 verified for 4 methods x 5 folds). Not yet frozen.

## 2026-12-18 10:35 UTC — the two formerly deferred P4 items are now registered plan steps (author: run if affordable)
- Affordable: about US$12.9 spent of 25. Registered remainder ≈ 16 h ≈ US$3.0; these two add ≈ 3.7 h ≈ US$0.7.
- **P4.1 / P4.2 on BCN E2** (`p4_extract bcn`, `p4_score bcn`):
  - 4,392 disc-present reversed-test images (union of rs0–rs4).
  - Square, neutral-disc and no-change variants are rendered on the fly; no images are stored.
  - The shared geometry is asserted to reproduce the registered BCN disc renders exactly. A pixel audit runs before any feature.
  - Frozen A1 / A4 / A7 and T1–T4 heads; each must reproduce its scored test predictions (|Δp| < 1e-9).
- **P4.3 masked-only DermLIP arms** (`p4_dlm_extract`, `p4_dlm_score`):
  - Masked views (the PanDerm-L masked-view function) of every PAD E5 clean image and registered render, then DermLIP PanDerm-B features through locfeat.dl.
  - Probe with and without within-class LEACE, beside the official and the matched whole-image probes.
- Every P4 score now has a one-time marker (PAD, BCN, masked DermLIP). Every P4 reselection follows the author's grid-failure rule.
- Read-only smoke check on real data (no features, no scores): the shared geometry equals the registered renders for PAD (169 images) and BCN (4,392 images). 71 tests passed.
- PROTOCOL.md is left unchanged after development started: an edit would invalidate the development choices against the protocol hash.

## 2026-12-18 10:40 UTC — live status audit (author's request)
- **Original queue: FINISHED.**
  - AFTER_DONE at 07:56. The final lane was repaired and rerun (effeat cost2 / p1pd cost2 / p1pd summary2 at 10:11, effic table3 at 10:15). Exclusive cost timing finished with the GPU alone (LANE_G_DONE; COSTFIX_DONE).
  - Pushed: 8d417df / 4c4b0d6.
  - Note: from 03:14 to 10:16 the queue ran without pushing; the crash at 07:55 left the machine idle until about 10:05 (≈ US$0.40).
- **Preflight:** no blockers ("original queue: FINISHED"; GPU free; budget margin OK).
- **Machine now:** 1 extension stage running (A7 development, PAD done, BCN rs0…); GPU idle (next GPU stage: a8_pad_extract); RAM 179 / 441 GB; CPU quota 6.72 cores, BLAS 6 threads.
- **Extension progress** (`run.py resume`, every registered step in order, each gated and locked; a second pass adds the BCN P4 and masked-DermLIP steps):
  - Completed: B2 development (10:25–10:31, choices_b2.json, not yet frozen).
  - Running: A7 development (PAD E5 + BCN E2), under the author's grid-failure rule.
  - Next, in order:
    - freeze B2 / A7 → A7 score → B2 score;
    - A8 PAD extraction → A8 development → freeze → score;
    - A7 / A8 P3 (HAM, CBDebug; HAM extraction) → P4 PAD → report;
    - pass 2: P4 BCN → masked DermLIP → report.
  - Deferred: none.
- **Estimate:** ≈ 19 h of machine time left, finishing around **06:00 UTC on 2026-12-19** (A8 development on BCN is the least certain step).
- **Spend:** US$12.88 now; ≈ US$16.5 projected at the end, cap US$25 (margin max(US$1, 15 %) kept by every gate).
- Every score and the report push all aggregate result files (tables, grid reports, render audits, REPORT.md, REGISTRY.md, plots) as soon as they exist. Per-image predictions, checkpoints and features stay private under /workspace/data/extensions.
- 2026-12-18 11:09 — a7 development choices written (training-environment validation AUROC only; author's grid-failure rule incl. the more-than-half guard; a7_grid_report.csv; datasets pad, bcn). Not yet frozen.
- 2026-12-18 11:09 — FREEZE b2: choices_b2.json committed before any b2 test evaluation (sha1 be3664cdc6ad6bfbfc63ac6135ead51dbfc832c0).
- 2026-12-18 11:09 — FREEZE a7: choices_a7.json committed before any a7 test evaluation (sha1 4128f034b45e74d62e9cb09c93125a6d00a24088).

## 2026-12-18 11:15 UTC — DEVIATION (execution only; author-approved): a separate GPU lane for feature extraction
**Scores seen:** no extension score has been seen. B2 and A7 choices were frozen at about 11:05–11:10; the one-time A7 score has been running since about 11:10 and its output has not been read. **Scientific content unchanged:** hypotheses, arms, grids, selection rules, thresholds, markers, splits, endpoints and the US$25 budget. PROTOCOL.md is not edited (its hash pins the frozen choices); this note is the record.
- **What changes.** PROTOCOL §8's single exclusive lock becomes one lock per lane.
  - CPU lane (`run.lock`, as registered): development, freeze, score, report.
  - GPU lane (`run_gpu.lock`): feature extraction only — A8 PAD renders, HAM renders, P4 PAD / BCN, masked DermLIP.
  - The A7 timing (`p4_timing`) holds both locks.
  - Each lane runs as `run.py resume --go cpu|gpu`. Switch-over happens between steps only: the running A7 score was not touched; the old single-lane scheduler was stopped between steps at 11:12.
- **Author's conditions and how they are enforced:**
  1. The GPU lane never reads test labels, selects, freezes or scores.
     - It reads tables with `usecols` that exclude labels.
     - P4 BCN renders every feasible image of the disc table (12,131), and P4 PAD every E5 test image (329). These are label-free supersets of the disc-present test images; presence is applied only at CPU-lane scoring. This costs about 2.8× more BCN rendering on the GPU lane.
     - It writes only features, render audits and their sha1 hashes (`results/extensions/a7_a8_pad/gpu_lane_manifest.json`).
  2. GPU-lane jobs are capped at 2 CPU threads: OMP / MKL / OpenBLAS / numexpr = 2, `torch.set_num_threads(2)`, every DataLoader capped at 2 workers. The DermLIP subprocess is capped the same way.
  3. The A7 timing runs alone: both locks held, the GPU lane idle, no other CPU stage, 3 threads as the official cost timing.
     - Scheduled right after A8 is scored, before the GPU lane's HAM / P4 extractions (which wait for it).
     - It moved out of `p4_extract` into its own step.
  4. The GPU-busy check still refuses every GPU process except the extension's own GPU-lane process(es).
     - nvidia-smi shows host PIDs, so the lane records the host PID(s) that appear when it opens its CUDA context. The gate made sure no other GPU process ran before that.
     - They are ignored only while that lane process is alive.
  5. Every budget gate adds the other lane's running-stage remaining estimate (summed, conservative) to its own cost, with the same margin max(US$1, 15 %).
  6. A failure in one lane is recorded (`/workspace/data/extensions/a7_a8_pad/lanes/<lane>.json`) and the other lane only skips the steps that depend on it; it never stops, restarts or changes the other lane's running step.
     - The CPU lane still stops at its own failure, as before.
     - The GPU lane continues with independent extractions.
- **Registered order kept:**
  - A8 PAD renders may start now.
  - HAM and all P4 extractions start only after A8 is scored (and after the A7 timing).
  - CPU lane: P1 → P2 → P3 → P4.
- **Tests:** `tests/extensions/a7_a8_pad/test_lanes.py` covers scheduler order and waits, failure isolation, the combined budget, the GPU-process exclusion, lane locks and timing exclusivity, thread caps / CUDA visibility per lane, the DataLoader cap and the DermLIP subprocess cap. 85 tests passed.
- **Expected effect:** finish ≈ 6–7 h earlier than one lane, at no extra rental cost.
- 2026-12-18 11:16 — gpu lane: A8-PAD-extract failed (rc 1); the other lane continues
- 11:16 UTC — First lane start failed with nothing computed: GPU-lane steps inherited the CPU scheduler's hidden CUDA. A second bug: after a lock wait, a lane launched its step without re-checking whether it was done, which would have retried the A7 score (the one-time marker would have refused it). Both lane schedulers were stopped (the A7 score was untouched), both bugs fixed and tested (90 passed), the stale lane records of the failed start cleared, and the lanes restarted.
- 2026-12-18 11:28 — A8 pad extraction: 772 training originals without a disc x 2 positions rendered (P27.render on the registered source; audit of 300: source == clean copy, 0 pixels changed outside the disc) and PanDerm-L W features extracted (pdfeat code path, 8-view mean).
- 2026-12-18 12:45 — a7 scored once (marker 83e721dada27bdbf6151.done; 96 units computed, 0 reused from verified checkpoints).
- 2026-12-18 12:45 — b2 scored once (marker 7fa940f65a87d113a638.done; 5 units computed, 0 reused from verified checkpoints).
- 2026-12-18 14:55 UTC — Scheduling review (no change). Spend US$13.68.
  - A8 development is slower than its 2 h estimate: BCN settings with λ > 0 take about 3 min each, so a BCN split takes about 1.9–2 h. A8 development should end about 22:50 and A8 scoring about 00:15 on 12-19.
  - P4 BCN extraction, recomputed for 12,131 images × 5 variants, takes about 5.3 h (4.7–5.9 h). That is GPU-bound at about 0.28–0.35 s per image-variant, from the measured 10.5 ms per PanDerm pass: 8 W passes plus 16 lesion passes.
  - It may become critical by about 0–1.2 h at P4-BCN-score. Starting the HAM extraction now would save at most about 0.5 h (≤ US$0.09), and nothing if the CPU P3 steps overrun as A8 has. The current schedule is kept and no amendment is made.
  - Projected finish about 08:50 UTC on 12-19 (07:30–10:30); total spend about US$17.0 (16.8–17.3).
- 2026-12-18 15:20 UTC — A8 CPU performance: engineering only, bitwise-identical; nothing scientific changed. The running A8 development was not touched (it keeps the code it loaded); the new code is used from the next CPU-lane step (A8 freeze / score) onward.
  - Findings:
    - `fit8` recomputed the d × d LEACE map (4096²) for every (C, λ): 21 times per split, where once per split suffices (T2 and T4 share it).
    - `PairHead.fit` rebuilt the standardised training matrix (about 0.8 GB at BCN/HAM size) for every setting.
    - The gradient took two extra passes over that matrix as `x.T @ R` and `x.T @ gZ`. These are slow, column-order passes.
  - Changes:
    - A per-split cache of the LEACE map, the erased blocks and the standardised matrix; it holds one split at a time, and a different flag matrix gets its own entry.
    - The two backward products are computed as one row-order product, `(stack(R, gZ).T @ x).T`, with every addition in its original order.
  - Not changed: grids, selection, tolerances, `maxiter`, retries, thread counts. Not done because they are not bitwise-safe: warm starts across C/λ, float32, capping scipy's separate OpenBLAS pool. That pool uses about 0.9 core spinning after L-BFGS-B's threaded matrix-vector calls; its thread count can change their reductions.
  - CPU: the A8 process uses about 5.1 of 6.72 cores; 13 % of 100 ms periods are throttled.
  - Verification:
    - `tests/extensions/a7_a8_pad/test_a8_speed.py` (verbatim pre-change references):
      - the objective is bitwise equal;
      - every arm × (C, λ) fit is bitwise equal: W, n_iter, optimiser message, components, validation AUROC, test predictions;
      - `select8` choices and diagnostics are identical;
      - LEACE runs once per split;
      - the cache is isolated per split and per flag matrix.
      - Full suite: 103 passed.
    - At real dimensions (4096 features, synthetic), the products are bitwise equal at 1 and 4 threads, and the fits are equal.
    - On real PAD E5 training and validation data (test part deleted before fitting), 5 settings are bitwise equal and reproduce the running development's logged validation AUROCs exactly.
  - Effect:
    - Per fit, 1.2–2.5× faster without LEACE and up to 13× with it.
    - At BCN/HAM size about 113 → 50 min per split. Est. A8-P3 development 3.4 → 1.5 h, plus about 0.5 h less across the A8 / A8-P3 scores and the P4 label sensitivity.
    - Under the kept schedule, P4-BCN extraction becomes the critical path. Projected finish about 08:10 UTC on 12-19 (without the change about 09:20); total spend about US$16.9. Spend now US$13.75.

## 2026-12-18 17:45 UTC — Added checks (author request; execution and reporting only)
**Scores seen:**
- B2 and A7 (P1) were scored at 12:45, and their aggregate results have been read.
- No A8 score, P3 score or P4 score exists yet.
- The A8 development run (PID 196479, old code) is untouched. Nothing was interrupted, restarted, retuned or rescored.

**Scientific content unchanged.** Hypotheses, arms, grids, flags, splits, endpoints, validation, selection rules, thresholds, markers, the P4 cohort and the US$25 budget are all unchanged. None of the checks below is a stop rule, and none changes any score.

1. **P4 mask-overlap audit** (`p4.overlap_audit`; label-free; runs before any P4 score).
   - **Scope:** every applicable image of the P4 cohort — the extraction superset (PAD: the 329 E5 test images; BCN: the 12,131 feasible images).
   - **Measured:** for each registered placement, the lesion-mask overlap of the actual square footprint and the actual disc footprint (the neutral disc and the black disc share one footprint). Each is measured on the 224 mask grid and at native resolution (mask nearest-upsampled to the image), together with the registered 27×27 box fraction.
   - **Thresholds:** the registered ones — inside ≥ 0.95, outside ≤ 0.02.
   - **Also reported:**
     - the boundary share (footprint pixels within 2 px of the lesion edge);
     - footprints touching the image edge;
     - the same summary restricted to the images P4.1 / P4.2 actually score.
   - **Outputs:** aggregate file `p4_overlap_audit_<ds>.csv`. Per-image rows stay private (`p4/overlap_audit_<ds>.csv.gz`).
   - **Violations:** reported only. The cohort is preserved; no image is dropped or moved.
   - `p4_score` writes the audit before its first prediction. The audit was also run now (CPU, 1 thread, nice 19).
   - **PAD result (17:40):**
     - 0 violations in 329 × 2 positions × 2 shapes, at both resolutions. The registered box fraction also passes everywhere.
     - Inside, the square's minimum overlap is 0.986 on the 224 grid and 0.987 at native resolution; the disc's is 1.000.
     - Outside, the maximum overlap is 0.000 on the 224 grid and 0.0017 at native resolution (disc).
     - 12 outside discs touch the image edge, with no clipping (placements lie within the image by construction).
   - The BCN result follows below when its audit finishes.
2. **A8 validation reproduction** (`stages.val_repro_row`).
   - The A8 / A8-P3 scoring fit of each frozen setting also recomputes the development validation AUROC (mean of inside / outside) — the same fit, with no extra fit and no extra test use.
   - It is compared with the frozen `val_mean_auroc`, and written to `<study>_val_reproduction.csv` and STATUS.
   - A mismatch is reported, not acted on.
3. **P4-BCN extraction estimate.**
   - The budget gate and plan hours change from 1.5 h to 5.3 h (12,131 images × 5 variants at the measured 0.28–0.35 s per image-variant).
   - The combined-lane gate rule and its margin are unchanged.
   - Projected peak gate: spend ≈ US$16 + 5.3 h × 0.1865 + the other lane + margin ≈ US$18.5, below US$25.
4. **Regeneration check** (`regen.py <study>`).
   - Rebuilds a scored study's aggregate tables from its saved per-unit predictions, through a checkpoint reader that refuses any unsaved unit and never writes. No fit or selection is possible.
   - Outputs go to a scratch copy; nothing committed or private is overwritten.
   - Results are compared with the committed tables in `regeneration_check.csv`.
   - **B2 (17:33):** all three tables and the private decision file are bitwise identical (5 units reused, 0 computed).

**Tests:** 3 new tests — the val reproduction (exact on 25 synthetic settings; a tampered frozen value is flagged and predictions are unchanged), the overlap geometry on synthetic masks, and violation counting. Full suite: 106 passed.

**Machine:** no automatic stop, destroy or deletion exists in the extension, the lanes or cron (checked). The machine stays up until the author personally authorizes its destruction. `/workspace` is not a host volume, so private data survive only while the instance exists.
- 2026-12-18 17:42 — Correction: the heading above says 17:45, but that entry was written at 17:37; the PAD audit line in it refers to 17:29. Addition (report-only):
  - P4 scoring (`p4_score`, `p4_dlm_score`) now saves every statistics input privately (`p4/preds_<ds>.npz` + `.json`): folds (labels, lesion groups) and per-image predictions, with a digest of each result's points and bootstrap distributions.
  - `p4.regen_evlog` recomputes them from the saved predictions without any fit.
  - No P4 score exists yet; no score changes.
  - Test added; full suite: 107 passed.
- 2026-12-18 17:59 — P4 mask-overlap audit, BCN (label-free; no P4 score exists):
  - **Scope:** 12,131 feasible images × 2 positions × 2 shapes (disc / neutral disc share one footprint).
  - **Result:** 0 violations of inside ≥ 0.95 / outside ≤ 0.02, on the 224 grid and at native resolution. The registered box fraction passes everywhere.
  - **Inside minimum:** disc 0.982 (native 0.985); square 0.977 (native 0.982).
  - **Outside maximum:** disc 0.000 (native 0.0013); square 0.0052 (native 0.0053).
  - **Boundary share** (footprint pixels within 2 px of the lesion edge): mean ≤ 0.04 %, maximum 7.9 %.
  - **Image edge:** 740 outside discs and 14 inside discs touch the image edge, with no clipping.
  - Together with PAD (0 violations), no deviation arises. The cohort is unchanged.
  - Aggregate files: `p4_overlap_audit_{pad,bcn}.csv`.
- 2026-12-18 18:25 — Regeneration check (`regen.py`; read-only checkpoints; no fit, no selection, no marker, nothing overwritten):
  - **A7:** `a7_results.csv` and the private `a7_predictions.csv.gz` are bitwise identical (96 saved units, 0 computed; 10.5 min at 1 thread).
  - **B2:** bitwise (17:33).
  - A8, A7-P3, A8-P3 and P4 are checked after they score (P4 from its private saved statistics inputs).
  - Results: `regeneration_check.csv`.
- 2026-12-18 18:25 — Private-artefact inventory (`inventory.py`; read-only; 1 thread):
  - **Scope:** 1,450 derived artefacts under /workspace/data (102.4 GB: feature caches, masks, weights, checkpoints, predictions, split manifests / placements, markers, logs) plus 194,574 raw images (53.2 GB).
  - **Checks:** every derived file was hashed (sha1) and re-opened by a non-executing check (npz zip CRC, pickle opcode stream, csv / json / npy headers). 0 unreadable after replacing the first pass's loader, which could not import two pickled classes and refused object arrays.
  - **Committed:** 23 frozen-configuration files, 3,143 result / score files and 469 code / test files are on origin (`claude/festive-bohr-95evo5`).
  - **Not stored:** LEACE maps and standardisation statistics are recomputed inside each fit (deterministic; checked by the A8 validation reproduction and the P4 head == scored head assertions).
  - **Public:** `results/extensions/a7_a8_pad/inventory/` (summary, environment, dataset-level image listing, digest of the hash list).
  - **Private:** the per-file hash list, the re-open log, the pip freeze and the per-folder image listing.
  - **Recoverability: not achieved for private data.** /workspace is not a host volume, and no persistent off-instance storage has been authorized. Private predictions, checkpoints, features and masks therefore survive only while this instance exists. Code, frozen settings and aggregate results are recoverable from git. Nothing was uploaded; this needs the author's decision.
- 2026-12-18 18:18 — Correction: the two entries above stamped 18:25 were written at 18:17.

### 2026-12-18 21:30 UTC — Author's engineering requests (before any P4 score; A7 and B2 scores had been seen, no A8 or P4 score exists)
Nothing running was interrupted, restarted, retuned or rescored. The lane schedulers keep their loaded plan; every change below takes effect in the fresh subprocess of a later step (P4-score, P4.3-masked-score, report). No arm, grid, flag, generator, split, endpoint, validation rule, scoring order or budget ceiling changed, so this is not a deviation and no A71 line is added.
1. **P4 two phases (validation-only selection frozen before scoring).** `p4_score pad` first makes every P4.3 / P4.4 reselection (DermLIP probes with and without within-class LEACE; triplets with and without the A8 penalty; A7 and T4 for each of the 7 flag settings) from training and validation rows only. It writes `choices_p4_pad.json`, then commits, pushes and verifies it on the remote (`run.freeze`) before any P4 held-out evaluation. The masked-only arms freeze `choices_p4_dlm.json` the same way. Scoring then refits the frozen settings with the same code in the same order.
   - Each unit is a verified checkpoint (`run.Checkpoints`; protocol, input, split and frozen-config hashes). Units: per (dataset, split, position) A1 / A4 / A7 heads and per (dataset, split) T1–T4 heads for P4.1 / P4.2, each probe, triplet arm and flag setting for P4.3 / P4.4.
   - Each refit's validation value is compared with the frozen one (`p4_pad_val_reproduction.csv`, report-only).
   - Tests (`test_p4_phases.py`, synthetic): the old single-pass code (p4.py at 028c439, loaded from git) and the new path give identical rows and statistics digests for P4.1 / P4.2, P4.3 and P4.4. Held-out label shuffling and feature changes leave every P4 choice unchanged. A crash mid-score resumes from the finished units (5 reused + 16 computed; 5 reused + 1 computed) with identical rows. A different frozen config is refused.
2. **BCN DermLIP transfer: not run in this extension (decision recorded, deferred).** The agent prompt (§8.3) says "then BCN E2 if feasible", but the registration of record (PROTOCOL §7.3) restricts P4.3 to PAD E5.
   - BCN20000 is in DermLIP's pretraining sources (am. 13; 17,639 images), so BCN rows could not support a transfer claim. PAD-UFES-20 is an evaluation set only.
   - BCN E2 has no native DermLIP features or official-probe predictions (only the 1,536-d v8 pooled features, a different extractor). Running it would need about 36,700 native extractions plus about 36,700 masked views, about 50 GB of render storage (70 GB free), 10 official-probe fits, and about 4.5 h + 1.5 h ≈ US$1.1.
   - Weights are cached offline and no licence step is needed. Listed as deferred in the registry, with dependency and cost. Running it needs an author amendment.
3. **Figures (agent prompt §10 item 4)** from the aggregate CSVs only (`figures.py`, called by `report`):
   - inside / outside reversed AUROC with 95 % intervals and the clean AUROC, plus paired contrasts with ordinary and Bonferroni-adjusted intervals;
   - PAD accuracy vs balanced accuracy for B0–B3;
   - B0 / B2 confusion matrices and per-class recall / precision;
   - A8 augmentation vs consistency.
   Missing inputs give an explicit "not scored yet" panel.
4. **Registry.** It now shows each step's actual status (completed / running / pending / failed or skipped / blocked / deferred) and lists A9, A10, A11 and B4 as "not launched (subsequent extension)". Nothing launches them.
5. **Private-backup plan.** `backup_manifest.py` tiers every private file: 1 indispensable (~0.04 GB: checkpoints, markers, per-image predictions, cohort tables), 2 expensive to regenerate (~68.5 GB: features, masks), 3 re-obtainable from source (~86 GB: weights, archives, raw images), 4 scratch.
   - Public: `inventory/backup_manifest_summary.csv` and `inventory/BACKUP_PLAN.md`. The per-file list stays private.
   - Nothing was uploaded. The destination is the author's decision.
6. Test suite: 115 passed (1 thread, CUDA hidden). Spend US$14.91 at 21:29 UTC.
- 2026-12-18 23:32 — a8 development choices written (validation only; author's grid-failure rule incl. the more-than-half guard; a8_grid_report.csv). Not yet frozen.
- 2026-12-18 23:32 — FREEZE a8: choices_a8.json committed before any a8 test evaluation (sha1 352e8df7f3db61e29cd058275e57e9b1a1746703).
- 2026-12-19 00:14 — a8 scoring reproduces the frozen development validation AUROC (mean of inside / outside) for 30 / 30 selected settings exactly (max |diff| 0); per setting: results/extensions/a7_a8_pad/a8_val_reproduction.csv. Report-only; no score changed.
- 2026-12-19 00:14 — a8 scored once (marker c9e4d26a4607f17e05ff.done; 30 units computed, 0 reused from verified checkpoints).
- 2026-12-19 00:15 — A7 timing measured alone (both lanes idle): [{'views': 'masked', 'images': 96, 's_per_image': 0.422538277489366, 'threads': 3, 'alone': True}, {'views': 'masked+ring', 'images': 96, 's_per_image': 0.18544840834510978, 'threads': 3, 'alone': True}]
- 2026-12-19 00:15 — cpu lane: A7-P3-dev failed (rc 2); the other lane continues
- 2026-12-19 00:18 — CPU lane stopped at 00:15: A7-P3-dev was refused by its gate (rc 2, "GPU busy: 1 compute process not belonging to the extension's GPU lane") in the same second as the GPU lane started A8-HAM-extract, before that process had registered its CUDA PID (register_gpu_process polls up to 60 s). Nothing was fitted, selected or scored; no marker or checkpoint was written. Engineering fix: the gate now re-checks a block that is only "GPU busy" every 10 s for up to 2 min before refusing (other blocks refuse at once; test added). The CPU lane is resumed with its usual launcher (lane_cpu.sh, `run.py resume cpu --go`): completed steps are never rerun, A7-P3-dev starts from scratch. No registered element changed; A8 scores had been seen (pushed 5fa2b1a) and nothing in this fix depends on them. Earlier lane log kept as /workspace/logs/ext_lane_cpu.until_0015.log.
- 2026-12-19 00:27 — a7_p3 development choices written (training-environment validation AUROC only; author's grid-failure rule incl. the more-than-half guard; a7_p3_grid_report.csv; datasets ham, cbd). Not yet frozen.
- 2026-12-19 00:28 — FREEZE a7_p3: choices_a7_p3.json committed before any a7_p3 test evaluation (sha1 a54cc05c4d035d7b067c9d01f922935fcbb8bf2f).
- 2026-12-19 00:36 — a7_p3 scored once (marker 842a2794a6c451512d87.done; 84 units computed, 0 reused from verified checkpoints).
- 2026-12-19 01:06 — gpu lane: A8-HAM-extract failed (rc 1); the other lane continues
- 2026-12-19 01:06 — A8-P3-dev skipped: dependency failed or skipped: A8-HAM-extract
- 2026-12-19 01:07 — A8-P3-freeze skipped: dependency failed or skipped: A8-P3-dev
- 2026-12-19 01:07 — A8-P3-score skipped: dependency failed or skipped: A8-P3-freeze
- 2026-12-19 01:07 — P4-score skipped: dependency failed or skipped: A8-P3-score
- 2026-12-19 01:07 — P4-BCN-score skipped: dependency failed or skipped: P4-score
- 2026-12-19 01:08 — P4.3-masked-score skipped: dependency failed or skipped: P4-score
- 2026-12-19 01:09 — report: results/extensions/a7_a8_pad/REPORT.md and 19 plot(s) rebuilt from the aggregate results.
- 2026-12-19 01:12 — Reporting note (author's instruction; no rerun, no rescoring; p4_timing.json unchanged): the A7 timing wall times remain the result of record (masked 0.4225 s/image, masked + ring 0.1854 s/image, 96 PAD E5 images). The first (masked) run alone included the one-off PanDerm-L encoder load and first-call start-up. Loop-only measurements from the same runs, reported separately: 0.102 and 0.185 s/image. No end-to-end speed-up is claimed. Details: results/extensions/a7_a8_pad/p4_timing_note.md. P4-score, which would copy the timing into the P4 table, has not run (skipped at 01:07).
- 2026-12-19 01:15 — A8 regeneration check (regen.py a8, 00:15–00:29, 1 thread, no fitting): a8_results.csv and both private A8 prediction files were rebuilt identically from the verified checkpoints (max |Δ| 0.0; 30 units reused, 0 computed). Rows are in regeneration_check.csv, pushed with the 00:36 aggregate commit 6498c6f. That diff was checked: aggregate rows only, no private data.
- 2026-12-19 01:15 — A8-HAM-extract failure (01:06), diagnosed read-only. Nothing was changed, rerun or resumed; awaiting the author.
  - Cause: the guard `stages._extract` reported "ham: render audit: 373 changed pixels outside the disc".
  - Re-rendering the 600 audited HAM renders (300 originals × 2 positions) with the registered `P27.render` reproduces every saved file exactly (0 differing pixels).
  - All 373 pixels lie in 13 renders, each exactly 1 px outside the audit footprint.
  - The audit footprint (`disc_footprint`) computes the ellipse box as `x*W/224`; the renderer computes `x*(W/224)`. On 600 × 450 HAM images the floating-point difference occasionally moves the rasterised outline by one row or column. PAD passed the same audit (0 pixels).
  - The renders are correct; the failure is in the audit's own arithmetic.
  - Consequence: no HAM W features were extracted. A8-P3-dev, A8-P3-freeze and A8-P3-score were skipped, and so were P4-score, P4-BCN-score and P4.3-masked-score (registered order: P4-score needs A8-P3-score).
  - The CPU lane finished at 01:09 (report rc 0, commit bd761ee). The GPU lane continues with its independent extractions (P4-extract, then P4-BCN-extract and P4.3-masked-extract if the budget gate allows); nothing will score them unless the author decides otherwise.
  - No A8-P3 or P4 test score exists. This is a failure report, not a deviation: no arm, grid, flag, split, endpoint or validation was changed.
- 2026-12-19 01:16 — P4 extraction (pad, GPU lane): 329 images (label-free superset of the disc-present test images) x (square, neutral) x 2 positions + no-change, rendered on the fly (geometry == registered disc render; audit: 0 changed pixels outside the shape footprint), PanDerm-L W + lesion features (private).
- 2026-12-19 01:29 — **A8 HAM render-audit correction (author-approved 2026-12-19 ~01:15).**
  - **Original failure (records kept):** 01:06, A8-HAM-extract rc 1, "ham: render audit: 373 changed pixels outside the disc". Then, 01:06–01:08, A8-P3-dev, A8-P3-freeze, A8-P3-score, P4-score, P4-BCN-score and P4.3-masked-score were skipped as dependents. The lines above are unchanged. Private copies of the lane logs and lane-state files as they stood: /workspace/logs/ext_lane_{gpu,cpu}.until_hamfix_0130.log and the extension's lanes/history/{gpu,cpu}.until_hamfix_0130.json. The launcher overwrites the live logs on resume.
  - **Diagnosis:** `stages.disc_footprint` computed the ellipse box as `x * W / 224`, whereas the registered `P27.render` computes `sx = Wd / 224; x * sx` for all four coordinates. When an edge lands on an integer pixel boundary (600 × 450 HAM; e.g. x = 57, 84, 141, 168), the two round differently and PIL's outline moves by one row or column.
  - **Correction:** only the audit's footprint arithmetic changed, to P27.render's operations in P27.render's order (`stages.disc_footprint`). Unchanged: the renderer, images, placements, masks, hypotheses, thresholds, grids, scoring rules and existing results. The guard still requires 0 changed pixels outside the footprint (no tolerance).
  - **Regression tests** (tests/extensions/a7_a8_pad/test_render_audit.py, 31 tests):
    - 600 × 450 HAM at x = 57, 84, 141, 168 × 6 y values: footprint == render exactly;
    - the old arithmetic fails on those cases;
    - full 600 × 450 grid;
    - PAD 512 × 512 geometry: unchanged and equal to the old footprint;
    - a deliberately corrupted pixel, far from the disc or directly next to the outline, still fails;
    - the guard expression and the zero-tolerance assert are pinned.
  - Full suite: 147 passed.
  - **Verification before recovery** (all HAM training originals without a disc; counts in results/extensions/a7_a8_pad/ham_render_verification.json):
    - 5,803 originals, 11,606 renders expected and present, 0 missing;
    - 11,606 / 11,606 bitwise equal to P27.render on the registered source and placement;
    - source == lossless clean copy for 5,803 / 5,803;
    - corrected audit: 0 changed pixels outside the footprint in 0 renders;
    - the old arithmetic would flag 6,672 pixels in 208 renders.
  - **No A8-P3 or P4 test score exists**: no a8_p3 or p4 marker, choices or results file was ever written. No P1 score is affected.
  - **Recovery plan:** let the GPU lane finish (P4-BCN-extract, P4.3-masked-extract). Then resume the GPU lane first through lane_gpu.sh; its stale failure list is cleared by the normal resume. Confirm A8-HAM-extract is pending or running, then resume the CPU lane through lane_cpu.sh. Completed stages are never rerun.
- 2026-12-19 01:30 — A7-P3 regeneration check (regen.py a7_p3, 01:12–01:18, 1 thread, no fitting): a7_p3_results.csv and the private A7-P3 predictions were rebuilt identically from the verified checkpoints (max |Δ| 0.0; 84 units reused, 0 computed); rows in regeneration_check.csv.
- 2026-12-19 02:12 — **Controlled scheduling restart of the GPU lane (author-approved; scheduling only).** It moves A8-HAM-extract ahead of the remaining P4-BCN-extract variants so that A8-P3 (CPU) runs alongside the BCN extraction (GPU).
  - Not changed: every scientific setting, validation rule, safety check, the scoring order and the budget gate.
  - No lane state was edited, no lock was bypassed and no completed stage will be rerun.
  - **Stop:** at the V8FEATS_DONE boundary of p4b_square_inside (02:09:43 save, 02:09:44 stop). The scheduler (PID 181387) was stopped first, so no failure was recorded, then the extraction process and its DataLoader workers.
  - **After the stop:** no extension process remained, no GPU compute process remained, and run.lock and run_gpu.lock were both free.
  - **Kept and verified** (variant 1 of 5, p4b_square_inside):
    - W features: 12,131 × 4 × 1,024, float16, finite, keys equal to the registered name list in order.
    - Masked and ring lesion features: 12,131 × 2,048 each, finite, rows equal to the name list, columns equal to PAD's.
    - No partial or temporary file exists for the other 4 variants. p4_extract skips completed files and recomputes the other 4.
  - **Lost work:** under 1 min of the square-outside W pass.
  - **Records kept:** /workspace/logs/ext_lane_gpu.until_restart_0209.log and the extension's lanes/history/*.until_restart_0209.json.
  - **Next:** resume the GPU lane through lane_gpu.sh, whose normal resume clears its failure list. A8-HAM-extract is first in the registered order. Once it is confirmed running, resume the CPU lane through lane_cpu.sh.
- 2026-12-19 02:28 — A8 ham extraction: 5803 training originals without a disc x 2 positions rendered (P27.render on the registered source; audit of 300: source == clean copy, 0 pixels changed outside the disc) and PanDerm-L W features extracted (pdfeat code path, 8-view mean).
- 2026-12-19 03:37 — a8_p3 development choices written (validation only; author's grid-failure rule incl. the more-than-half guard; a8_p3_grid_report.csv). Not yet frozen.
- 2026-12-19 03:38 — FREEZE a8_p3: choices_a8_p3.json committed before any a8_p3 test evaluation (sha1 80aec20fc6818bc9d73b10582783bf667e5cd393).
- 2026-12-19 03:52 — a8_p3 scoring reproduces the frozen development validation AUROC (mean of inside / outside) for 30 / 30 selected settings exactly (max |diff| 0); per setting: results/extensions/a7_a8_pad/a8_p3_val_reproduction.csv. Report-only; no score changed.
- 2026-12-19 03:52 — a8_p3 scored once (marker 69857bbc57a9c45d2c65.done; 30 units computed, 0 reused from verified checkpoints).
- 2026-12-19 04:08 — FREEZE p4_pad: choices_p4_pad.json committed before any p4_pad test evaluation (sha1 eb53c996e28d55b1e2e346df5d795dcece41e806).
- 2026-12-19 04:08 — P4 mask-overlap audit (pad, before any P4 score): 329 images per position / shape; violations of the registered thresholds (inside >= 0.95, outside <= 0.02) on the 224 grid: 0, at native resolution: 0; cohort unchanged (results/extensions/a7_a8_pad/p4_overlap_audit_pad.csv).
- 2026-12-19 04:08 — cpu lane: P4-score failed (rc 1); the other lane continues

## 2026-12-19 04:35 UTC — P4-score (pad) stop: thread-count mismatch in the frozen-control refits (engineering; execution only)
**Scores seen:** B2 and A7 (P1), A7-P3, A8 and A8-P3 are scored. **No P4 score exists.** P4-score stopped inside its first checkpoint unit, before any variant prediction or P4 statistic; no P4 checkpoint unit or result file was written. The P4 validation-only choices had been frozen and pushed before (choices_p4_pad.json, 04:08).
- **Failure (04:08):** `AssertionError: ('P4 head != scored head', 'pad', 'A7', 'inside', 'E5', 7.92e-05)`. The refit frozen A7 head for PAD E5 inside did not reproduce the A7 score's saved predictions within the registered 1e-9.
- **Diagnosis (read-only refits of the frozen heads in separate processes, compared with the saved A7 predictions and checkpoints):**
  - The refit is deterministic for a fixed thread count: two refits in one process are bitwise equal.
  - The A7 score (marker 83e721dada27bdbf6151, started 2026-12-18 11:09, before the 11:15 two-lane split) ran in the single pre-lane process with 6 BLAS / OpenMP / torch threads. The CPU lane runs with 4. The fits' floating-point reductions depend on the thread count.
  - Max |refit − saved|, PAD E5 inside, by thread count:

    | threads | A7 | A1 |
    |---|---|---|
    | 1 | 8.6e-05 | 2.6e-05 |
    | 2 | 8.2e-05 | 4.2e-05 |
    | 3 | 7.0e-05 | 1.1e-16 |
    | 4 | 7.9e-05 | 3.1e-05 |
    | 5 | 5.7e-05 | 1.1e-16 |
    | 6 | 1.1e-16 | 1.1e-16 |

    At 6 threads the refit equals the saved checkpoints exactly (0.0).
  - A8 was scored in the CPU lane with 4 threads. The frozen A8 T1–T4 heads (PAD E5, both positions) refit at 4 threads reproduce the saved A8 predictions to 1.1e-16.
- **Fix (execution only):** `p4.frozen_controls` fits and applies the A1 / A4 / A7 heads inside `ref_threads(A7_SCORE_THREADS = 6)`. This sets the BLAS + OpenMP (threadpoolctl) and torch thread counts for that block only and restores them afterwards. The T-heads keep the lane's 4 threads. The thread count is recorded in the A-head checkpoint meta.
  - Not changed: arms, settings, frozen choices, data, renders, the 1e-9 checks, scoring order, P4.3 / P4.4. P4.4 keeps 4 threads, consistent with its frozen validation-only selection.
- **Verification:**
  - In a 4-thread process with the new helper, the six PAD E5 refits (A7 / A1 / A4 × inside / outside) reproduce the saved predictions to 1.1e-16.
  - New tests in `tests/extensions/a7_a8_pad/test_p4_ref_threads.py`:
    - set and restore, including on an exception;
    - the A-heads are wrapped and the T-heads are not;
    - both 1e-9 checks are unchanged;
    - a 4-thread process with `ref_threads(6)` gives an L-BFGS-B fit bitwise equal to a process started with 6 threads.
  - Full suite: 151 passed.
  - BCN check (same A7 process) in progress; it is needed only at P4-BCN-score.
- **Resume:** the CPU lane is resumed through lane_cpu.sh. Its normal resume clears the failure list, and the P4-score marker (started, not done) resumes with the same frozen inputs. The GPU lane (P4-BCN-extract) was not touched. Original failure records are kept: the lane logs, and the 04:08 lines above.
- 2026-12-19 04:32 — P4 mask-overlap audit (pad, before any P4 score): 329 images per position / shape; violations of the registered thresholds (inside >= 0.95, outside <= 0.02) on the 224 grid: 0, at native resolution: 0; cohort unchanged (results/extensions/a7_a8_pad/p4_overlap_audit_pad.csv).
- 2026-12-19 04:48 — p4_pad validation reproduction: 27 / 27 frozen validation values reproduced exactly by the scoring refits (max |diff| 0.0; results/extensions/a7_a8_pad/p4_pad_val_reproduction.csv).
- 2026-12-19 04:48 — P4 scored (*) on pad: 459 rows in results/extensions/a7_a8_pad/p4_results.csv; checkpoint units reused 0, computed 30.
- 2026-12-19 05:35 — P4 thread fix, BCN check (read-only, fix helper in a 4-thread process): the six BCN rs0 refits (A7 / A1 / A4 × inside / outside) reproduce the A7 score's saved predictions to 1.1e-16. The PAD A-head units of the resumed P4-score passed the 1e-9 check and were checkpointed.
- 2026-12-19 05:57 — P4 extraction (bcn, GPU lane): 12131 images (label-free superset of the disc-present test images) x (square, neutral) x 2 positions + no-change, rendered on the fly (geometry == registered disc render; audit: 0 changed pixels outside the shape footprint), PanDerm-L W + lesion features (private).
- 2026-12-19 05:58 — P4 mask-overlap audit (bcn, before any P4 score): 12131 images per position / shape; violations of the registered thresholds (inside >= 0.95, outside <= 0.02) on the 224 grid: 0, at native resolution: 0; cohort unchanged (results/extensions/a7_a8_pad/p4_overlap_audit_bcn.csv).
- 2026-12-19 06:07 — P4.3 masked-only DermLIP extraction: masked views of {'clean': 2166, 'inside': 1073, 'outside': 1073} PAD E5 images (clean / inside / outside), DermLIP PanDerm-B features (private).
- 2026-12-19 07:43 — P4 scored (*) on bcn: 308 rows in results/extensions/a7_a8_pad/p4_results_bcn.csv; checkpoint units reused 0, computed 15.
- 2026-12-19 07:44 — cpu lane: P4.3-masked-score failed (rc 1); the other lane continues

## 2026-12-19 08:00 UTC — P4.3-masked-score stop: missing import (engineering; nothing computed)
**Scores seen:** P4 is now scored on PAD (04:48) and BCN (e75a528), in addition to the earlier stages. **No P4.3 masked-only DermLIP choice or score exists.** The step stopped in phase 1, before its marker, before any selection fit and before any choice file or checkpoint.
- **Failure (07:44):** `ModuleNotFoundError: No module named 'probe'` in `probe_choose`, called from `p4_dlm_select`.
- **Cause:** `p4_score` imports `data` before its DermLIP selection; that import puts src/ (`probe`) on sys.path and forces CPU float64 probes through `cpu_leace()`. `p4_dlm_score` did not import it, and it runs in its own fresh process.
- **Fix:** `p4_dlm_score` calls `import data as Dt; Dt.cpu_leace()` before the selection, the same setup as `p4_score`. Nothing else changed: selection, grids, rules, features, scoring.
- **Tests:** `tests/extensions/a7_a8_pad/test_p4_dlm_imports.py`.
  - A fresh lane process without the setup reproduces the error.
  - With it, the selection runs (synthetic data).
  - The setup precedes the selection.
  - Full suite: 154 passed.
- **Resume:** through lane_cpu.sh; its normal resume clears the failure list. Failure records are kept: the lane logs, and the 07:44 lines above.
- 2026-12-19 07:52 — FREEZE p4_dlm: choices_p4_dlm.json committed before any p4_dlm test evaluation (sha1 dc6356f03d2f33c42096a9b647eda244dadfff0d).
- 2026-12-19 07:52 — p4_dlm validation reproduction: 8 / 8 frozen validation values reproduced exactly by the scoring refits (max |diff| 0.0; results/extensions/a7_a8_pad/p4_dlm_val_reproduction.csv).
- 2026-12-19 07:52 — P4.3 masked-only DermLIP scored (*): 48 rows in results/extensions/a7_a8_pad/p4_dermlip_masked.csv; checkpoint units reused 0, computed 8.
- 2026-12-19 07:54 — report: results/extensions/a7_a8_pad/REPORT.md and 24 plot(s) rebuilt from the aggregate results.
- Correction (appended, not an edit): the heading "2026-12-19 08:00 UTC — P4.3-masked-score stop" above was written at about 07:50 UTC. The fix was pushed at 07:51 (809c3e9), and the resumed lane froze the P4.3 choices at 07:52 (24f5f35) and scored at 07:52 (8b1866c).

## 2026-12-19 08:20 UTC — All registered work finished; final checks (report-only, nothing rescored)
- **Report:** at 07:54 the CPU lane printed "lane finished; report rc 0". REPORT.md, the figures and the registry were pushed in 674b4ff. Both lanes are finished with empty failure lists.
- **One-time markers:** 8 of 8 are done: b2, a7, a8, a7_p3, a8_p3, p4_pad, p4_bcn, p4_dlm. Every score ran once.
- **Registry:** every study has a terminal status.
  - completed: all 24 registered steps, from B2-dev to P4.3-masked-score;
  - deferred (cost, author amendment needed): P4.3-BCN and P4.3-BCN-masked;
  - not launched (author, 2026-12-18): A9, A10, A11, B4.
  - The `report` row reads "pending" by design: it is a repeatable step with no done-marker, not a study.
- **Regeneration (from saved predictions only, no fit):**
  - a8_p3: a8_p3_results.csv and both private prediction files are identical (max |Δ| 0.0; 30 reused, 0 computed);
  - P4 statistics: PAD 9 of 9, BCN 4 of 4 and DermLIP masked 1 of 1 saved evaluations are bitwise identical (max |Δ| 0.0).
  - Recorded in regeneration_check.csv.
- **Completed work before the recovery is unchanged:** `sha256sum -c` over the 442 files recorded at 01:30 passes. These are 430 checkpoint files, 8 marker files and 4 frozen-choice files of b2, a7, a8 and a7_p3.
- **Tier-1 inventory and checksums refreshed** (inventory.py, backup_manifest.py):
  - 1,923 derived files hashed, 0 unreadable;
  - tier-1 is 0.06 GB;
  - aggregate files only in results/extensions/a7_a8_pad/inventory/; the per-file lists stay private. Nothing was uploaded.
- **Checks not run:** none of the registered checks are outstanding. The STATUS "BCN check" of the thread fix covered split rs0 only; the actual P4-BCN-score then passed its own 1e-9 check on every split.
- **Machine:** kept running, idle, with no further experiments (author's standing order). Spend at 08:20 is US$16.9 against the US$25 ceiling. Free disk is 65 GB.
