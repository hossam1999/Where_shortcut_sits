# Multiclass extension — status (synchronised 2026-12-20, after X3 closeout `dab7726`)

All work below happened on 2026-12-20 (UTC) after the X3 closeout. Everything reuses previously extracted frozen PanDerm-L
features. **Every BCN20000 test fold used here had been scored before** (P26, E1, round 7), so all multiclass results are
exploratory, adaptive and on reused test data. None is an independent confirmation.

| # | Study (registration ID) | Registered before scoring? | State | Terminal verdict |
|---|---|---|---|---|
| 1 | T4 official benchmark, CBDebug ISIC splits (T4B-20261220-v1) | yes (brief + registration, sealed before scoring) | **complete** | T4 > reproduced CBDebug, +0.193 AUROC, adjusted 97.5 % [0.140, 0.246] |
| 2 | T4-9 on PanDerm's released nine-class BCN split (T4B-20261220-v1) | yes | **complete** | T4-9 > PanDerm probe, wF1 +0.060, adjusted [0.035, 0.085] (released split leaks lesions, see BASELINE_COMPATIBILITY) |
| 3 | T4-9 on the five lesion-disjoint re-splits (T4LS-20261220-v1) | yes (method and grid fixed; registered before fitting) | **complete**, rebuild identical | wF1 vs PanDerm +0.015, adjusted 97.5 % [−0.002, 0.029] → **not established**; vs v7L tie; BACC significantly below v7L |
| 4 | T4-9b, class-balanced T4-9 (T4B9-20261220-v1) | yes, but motivated by #3's test results (post hoc) | **complete**, rebuild identical | Released: beats PanDerm on all four metrics. Lesion-disjoint: beats PanDerm on BACC, AUROC, AP; **ties on wF1** (−0.001 [−0.020, 0.020]) |
| 5 | Decision-rule pilot on T4-9 (validation only) | yes (protocol frozen before outputs) | **complete** | **STOP** (5 of 6 screen checks failed); T4-9 retained |
| 6 | MILK10k (MILK-T4-20261220-v1 + addendum A1) | yes; A1 frozen before any T4-LP comparative output; author kept the registered design | **complete** via route Z (A1-d); route B superseded and never scored | OOF lesion macro-F1 0.5255 (C/λ selected on the same folds: optimistic); blind test 0.358 (author-reported upload) |
| 8 | **T4-9-Z** (T4Z-20261220-v1): T4-9 + PanDerm-L lesion ring-zoom blocks | yes (registered 21:2x UTC before any fit; author-requested new candidate after a solution search; adaptive) | **complete** | **PASSED**: lesion-disjoint wF1 0.6777 vs PanDerm 0.6517, +0.026 [0.013, 0.039], adj. 97.5 % > 0; released 0.8558, +0.089 [0.066, 0.113]; **current multiclass variant** |
| 7 | T4-LP local prototypes (T4LP-20261220-v1) | yes (registered 19:4x UTC before any fit; Stage 1 sealed before metrics) | **complete (Stage 1)** | **Screen FAILED** (3 of 6 conditions); closed without a BCN test evaluation; **T4-9 retained permanently** |

Not scientific work in this period: one requested external download (DDI-2) failed with HTTP 404; nothing was saved.

## Chronology (UTC, 2026-12-20)
- 13:03 X3 closeout pushed (`dab7726`).
- After 13:03: T4B registered, sealed and scored (CBDebug first, then the nine-class released BCN split); event order in `results/extensions/multiclass_final/t4b/chronology.jsonl`.
- 14:47 T4LS registered; 14:48–15:24 development; 15:24 seal; score crashed on a save-type error before anything was written
  (Correction A, logged); 15:26 rescored with the same seal; 15:46 evaluation; 16:09 rebuild identical.
- 16:08 T4B9 registered (after #3's results were seen); 16:42 restart for thread contention (Correction A, logged, validation only);
  18:59 sealed; 19:01 scored and evaluated; 19:05 rebuild identical.
- 19:09–19:18 decision pilot: kit reviewed, protocol frozen, PanDerm and v7L refitted on train → validation only, pilot run: STOP.
- 19:20–19:26 private backup archives built and verified locally.
- MILK10k: downloaded and checksummed after the author's approval (event times in `results/extensions/multiclass_final/milk10k/chronology.jsonl`); preparation (extraction, masks, disc placement, clean features) completed in the background.

## Budget
Machine US$0.1865/h, idle billing included. Ceiling raised by the author from US$25 to US$26 on 2026-12-20; US$1 reserve kept.
Spend at synchronisation ≈ US$23.6.

## Update 2026-12-20 ~20:20 UTC
- T4-LP Stage 1 (validation only, 15 fits, all converged; seal `8729bcaa…`): mean wF1 / BACC — T4-9 0.6683 / 0.4450; plain 0.6700 / 0.4460;
  presence 0.6701 / 0.4434; location (candidate) 0.6689 / 0.4398. Failed: wF1 gain ≥ 0.005 (+0.0006), BACC loss ≤ 0.005 (−0.0053),
  ahead of plain, ahead of presence. Passed: up in ≥ 3 splits, ranking losses ≤ 0.002. Results: `results/extensions/multiclass_final/t4lp/`.
- MILK10k route B fixed mechanically by A1; budget ceiling US$26 recorded in A1; registered 22:00 UTC deadline unchanged and sufficient for route B.

## Update 2026-12-20 ~22:30 UTC
- Solution search (read-only, repo + literature): earlier arms v8 / v9 / v11 / v12 already beat PanDerm on the lesion-disjoint folds
  under the project's fold bootstrap (lesion views, second encoder, LoRA); whole-image heads plateau at 0.65–0.67.
- T4-9-Z registered and run on the author's instruction (MILK paused; route B processes suspended intact): PASSED (see RESULTS §10).
- MILK10k moved to route Z (addendum A1-d; deadline extended to 03:00 UTC, A1-e); zoom features + fold fits running; no submission.
- Spending ceiling raised by the author to US$28 (US$1 reserve kept).
- Engineering: MILK route-B attempt 1 stalled on BLAS over-subscription (Correction A1-a), attempt 2 stopped for the deadline change
  (A1-b; 14 completed fits set aside unopened), attempt 3 paused for T4-9-Z.
- 2026-12-20 23:57 UTC — T4ZB-20261220-v1 (binary T4-Z for manuscript Tables 1–4; registered 22:23 before any fit; descriptive, reused test sets). 11/11 fits converged with T4's frozen C/λ; T4/probe/CBDebug read from saved predictions (T4 values reproduce the manuscript: PAD 0.9149, BCN 0.8812, CBD 0.6799, hair 0.8687). Worse-position T4-Z − T4: BCN +0.0013 [−0.0035, 0.0056], PAD −0.0068 [−0.0163, 0.0019], ISIC +0.0011 [−0.0047, 0.0061], hair +0.0022 [−0.0026, 0.0068] — no table changes materially; the multiclass zoom gain does not carry over to the binary shortcut endpoints. Process notes: tables stage appended before any fit (22:27); clean-test lookup of saved T4 fixed after the first tables attempt (fits untouched). Results: results/extensions/multiclass_final/t4zb/.
- 2026-12-21 00:05 UTC — MILK10k route Z (MILK-T4 + addendum A1, route Z per A1-d) complete. Selected C=3, λ=0.01 (5-fold lesion-grouped CV). OOF lesion macro-F1 0.5255 [95 % 0.4987, 0.5493] on 5,240 lesions; per-class F1: BCC 0.883, NV 0.793, SCCKA 0.685, VASC 0.684, DF 0.659, MEL 0.633, AKIEC 0.514, BKL 0.508, INF 0.212, BEN_OTH 0.211, MAL_OTH 0.000 (9 lesions, never predicted). Final model sealed and the 479 blind lesions predicted once; private CSV validated (479 unique lesions, 12 columns, one positive per row; sha256 82d97fc2…d5377d). **Not submitted** — the author uploads it personally. The paused route-B fallback processes were terminated after route Z completed (partial OOF files kept unopened). Aggregates: results/extensions/multiclass_final/milk10k/route_z_*.json.
- 2026-12-21 — MILK10k blind-test result, as reported by the author, who uploaded the file personally (approach "T4-Z-2"; header-fixed file `lesion_id`, predictions unchanged; sha256 806f3377…): **overall score 0.358** (format validation 1.000). This is well below the cross-validated OOF macro-F1 of 0.5255 [0.4987, 0.5493] and outside its interval. The leaderboard metric definition has not been checked against the encoding the registration assumed. The gap is reported as observed and is not explained or tuned after the fact.

## Update 2026-12-21 — overnight close-out (post hoc, exploratory; private run, aggregates committed afterwards on the author's instruction)
- Report: `docs/extensions/overnight_20261221/MORNING_REPORT.md`; aggregates: `results/extensions/overnight_20261221/`. All 49 earlier result files hash-identical before/after.
- Clean heads on the same features match T4: BCN T4-9-Z − WZ wF1 +0.0007 [−0.006, 0.007]; MILK T4-Z − WZ macro-F1 −0.0003 [−0.013, 0.012].
- Nine-class disc stress test (one cue, melanoma-correlated disc): T4-9-Z drop ≤ 0.004 wF1; clean WZ −0.031 wF1 / −0.16 SCC recall; correlated-trained WZ 0.49 worst-position wF1.
- Partial PanDerm fine-tuning on MILK10k (last block + norm; folds 0–3, fold 4 gated out by time): adapted − frozen T4-Z −0.007 [−0.019, 0.003]; not used for any submission.
- Superseded statements (historical text kept unchanged): route B and its deadlines (MILK10K_ADDENDUM_A1 22:00 / 00:00 / 03:00 UTC, "route B processes stay paused"); MILK10K_PLAN.md header "draft; not yet frozen; nothing downloaded or run"; the 22:30 update's "fold fits running; no submission".
