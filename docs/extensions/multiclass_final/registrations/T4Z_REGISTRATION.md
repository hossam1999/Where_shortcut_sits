# T4Z-20261220-v1 — T4-9-Z (registered before any T4-9-Z fit)

Author instruction 2026-12-20 ~21:25 UTC: register T4-9-Z as a new candidate, pause MILK10k, run it; if it passes, transfer it to
MILK10k, otherwise continue MILK10k with the current model (route B, T4-9). This is a new, adaptive candidate on reused BCN20000 test
folds: its inputs (lesion ring-zoom views) were chosen after v8 / v11 test results on the same folds were seen (solution search,
`solution_search/PROPOSALS.md`). Exploratory; no independent-confirmation claim.

## Method (only the input differs from T4-9)
- Input per image: the four T4 PanDerm-L whole-image blocks (layers 15/18/21/global, 8-view mean) **plus** the PanDerm-L ring-zoom
  view of round 7 / v7L (`v7.npy[:, 2048:]`: CLS 1024 and mean 1024 as two blocks; lesion box from the shared U-Net mask, square crop
  1.3 × box side, ≥ 1/4 image side, 8-view mean). Disc views: T4 whole-image disc renders + v7 ring-zoom disc renders (existing caches,
  12,131 feasible images). Lesion mask (box) required at inference for the zoom view.
- Within-class LEACE (disc presence + eligible natural flags, shrinkage 0.1) on all six blocks; per-block training standardisation + unit
  norm; T4-9 objective (per-original CE over views, unbalanced, centred-logit disc consistency λ, ‖W‖²/2C); L-BFGS 500 → 2,000.
- Grid λ ∈ {0.01, 0.1} × C ∈ {0.3, 3, 30}; selection by validation weighted F1; ties → smaller λ, then C; majority must converge.
- Splits: released PanDerm split and E1 rs0–rs4 (identical to T4B9). Development never requests a test image.
- Not used: DermLIP / second encoder, masked views, class balancing, logit adjustment, lesion-level aggregation.

## Evaluation (after a seal of all six states)
Score each test fold once. Comparators reused, not refit: E1 R0 (PanDerm probe), E1 R7 (v7L), sealed T4-9, T4-9b.
T4B9 evaluator: released = lesion bootstrap; lesion-disjoint = crossed re-split × lesion bootstrap; 10,000 draws, seed 20261220;
95 % and Bonferroni 97.5 % (quantiles 0.0125 / 0.9875) intervals.

## Pass rule (all must hold; decides the MILK10k route)
1. Lesion-disjoint T4-9-Z − PanDerm weighted F1: 97.5 % lower bound > 0 **and** point gain ≥ 0.025.
2. Lesion-disjoint weighted F1 above T4-9 (point).
3. Released split T4-9-Z − PanDerm weighted F1: 95 % lower bound > 0.
4. Released weighted F1 ≥ T4-9 − 0.005.
5. ≥ 9,900 valid draws for the primary contrasts.
Pass → T4-9-Z becomes the multiclass variant and is transferred to MILK10k (needs ring-zoom MILK features; separate dated amendment,
deadline / budget check reported first). Fail → T4-9 retained; MILK10k route B resumes unchanged. No further candidates either way.

## Budget
Ceiling US$26 incl. US$1 reserve; deadline 2026-12-21 00:00 UTC. Spend at registration ≈ US$23.9. Forecast ≈ 45 min (≈ US$0.14).
MILK route B remainder (≈ 25 min) stays protected; its five processes are paused (SIGSTOP), not killed.

## Hashes
2ec1616263b194e6436603e11cc0a516c64b892e9f7e937a2ddb2fb43cff57da  t4z_v1/t4z.py
2f46cdcb2c376855bc9c12cd592611ba7b40ee32d38a4f1bbe63415f1e335921  t4b9_v1/t4b9.py
7a4b8faffb7bb20234b75e9d6bcbb09acf4c9b4a426870962bbd9a40c0996022  t4_bench_kit/kit/bench.py
001d9cc0f35e59a6ed235ec9eac8de22c238717bd198281801a790b1e2730081  t4_bench_kit/kit/adapters.py
70b564391e2bfaaadf15bfe4c718ce6849967c1d13169f2a4cdcf1cc2f269b4b  data/v7l_p1/v7.npy
178925fef8b9ac1b1425dc7546c54a60f6aa0753e4621831ebe6909d2e88b2c8  data/v7l_p1/disc_inside_v7.npy
3029d59a88aa8f6396d5261efe3a9460bdc3c379c4b1dd6493a5a935da6de0c7  data/v7l_p1/disc_outside_v7.npy
9551d2fc0980e18590a40f718615af4875f1f872de6ac0bc5148d6a2cd9f2194  data/v7l_p1/feature_order.csv
7a134ce2c29c27a08537693b2952d07140a906594a64074697a6985b2655eadb  data/v7l_p1/disc_table.csv
