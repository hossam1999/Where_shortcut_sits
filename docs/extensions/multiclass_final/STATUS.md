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
| 6 | MILK10k (MILK-T4-20261220-v1) | registered; design conflict with #7's protocol pending | data downloaded and verified; masks, disc placement and clean features done | no model fitted, no submission |
| 7 | T4-LP local prototypes | package received and verified (hashes, 10/10 unit tests, solver smoke) | **not started** (budget raised to US$26; started after this synchronisation) | — |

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
