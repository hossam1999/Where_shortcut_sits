# T4LP-20261220-v1 — T4 with local prototypes on BCN20000 (registered before any T4-LP fit)

Written 2026-12-20 ~19:55 UTC, before any T4-LP map or head was fitted and before any comparative output. Append-only; amendments
are dated sections at the end. Exploratory, adaptive, on reused BCN20000 data: earlier aggregate test results (T4LS, T4B9, the decision
pilot) informed the proposal. The method and rules are the author-supplied package (START_HERE.md, METHOD.md, local_map.py, rule.py),
unchanged; local_map.py and rule.py are byte-identical to the package (SHA256SUMS.txt verified).

## Authority and budget
- Authorized by the author on 2026-12-20 ("Run T4-LP according to the supplied protocol once authorized and financially feasible"),
  cumulative ceiling raised to US$26 incl. US$1 reserve; MILK10k budget protected (MILK fallback cost reserved before BCN work).
- Spend at registration US$23.54 (rate US$0.1865/h, idle included; credit not readable with the container key).
  Forecasts (25 % time contingency): Stage 1 ≈ 25 min (US$0.08); Stage 2 ≈ 45 min (US$0.14); MILK either route ≈ 75 min (US$0.23).
  Pass path ≈ US$0.45, fallback ≈ US$0.31; spendable before reserve US$1.46. Runner gate: spend + forecast + max(1, 15 %) ≤ 26 and
  time ≤ 2026-12-21 00:30 UTC.
- Backups: two private local archives verified (Tier A, Tier B); the author's off-machine pull was in progress. Reported to the author.

## Data, splits, features (unchanged from T4LS)
E1 lesion-disjoint re-splits rs0–rs4 (StratifiedGroupKFold(10, shuffle, 0) by lesion; test k, val k+1), labels, training feasibility,
masks, loader order, flags and PanDerm-L W features exactly as T4LS. For each split the training features are rebuilt with the
**sealed T4LS state** (training-only LEACE, block statistics; no refit), validated by reproducing the recorded T4-9 validation wF1
(|diff| < 1e-9) before any T4-LP fit. Development never requests a test image (guard as T4LS).

## Groups and duplicates (model-blind, frozen now)
- Exact duplicates: SHA-256 of the bytes of all 12,413 BCN images (`image_sha256.npz`, sha a82bdcd2…); 47 groups of identical bytes,
  94 images, computed before any fit.
- Training group key for the local map: connected components of lesion IDs joined by exact-duplicate links within the training rows.
- Mandatory duplicate sensitivity (Stage 2 only): for each re-split, exclude every test image whose exact-duplicate component
  (lesion IDs joined by identical bytes, over all images) contains any image in that split's training or validation partition;
  whole affected components are excluded; per-fold counts reported. pHash / cosine near-duplicates (T4LS audit) are reported only.

## Stage 1 (validation screen)
Per split: local map `LP.fit_from_t4(x, pairs, n, groups)` on the feasible training triplets with the package's fixed parameters
(M = 128, K = 32, split halves 16 / 16, RBF bandwidth rule as coded); three arms plain / presence / location = `LP.extend(x, state, mode)`;
each fitted with `bench.fit` with **exactly the split's sealed (C, λ)** (rs0 (3, 0.01), rs1 (3, 0.1), rs2 (3, 0.1), rs3 (3, 0.01),
rs4 (30, 0.1); read from the sealed states), same row weights, objective and convergence policy (maxiter 500 → 2,000).
Validation predictions on unaltered validation photographs; T4-9 validation predictions from the sealed state. All 15 heads, maps and
validation predictions are hashed into `seal.json` before any metric is computed. Then `rule.screen(location, T4-9, plain, presence)`
on the (5 × 4) arrays [weighted F1, balanced accuracy, weighted OvR AUROC, weighted AP], equal split means. Pass requires all conditions
(wF1 gain ≥ 0.005 and up in ≥ 3 splits; BACC loss ≤ 0.005; each ranking loss ≤ 0.002; wF1 above both controls).
Saved descriptively: per-class recall, changed / fixed / broken decisions vs T4-9, positive-reliability prototype counts, median
reliability, fit time, clean→inside / clean→outside held-out centred logit-margin changes (validation feasible images; existing views).
**If the screen fails, T4-LP is closed; no BCN test evaluation is opened; T4-9 is retained permanently; no other arm is promoted.**

## Stage 2 (only if Stage 1 passes; code written and hashed as an amendment before use)
Location arm refit on the released partition with T4-9's released (C, λ) = (30, 0.01) and its own released-split map; dated freeze;
one-time score marker; five held-out re-split test folds (candidate, plain, presence) and the released test split (candidate).
Comparators reused, never refit: E1 R0 (PanDerm), E1 R7 (v7L), sealed T4-9 and T4-9b test predictions. T4LS crossed re-split × lesion
bootstrap, 10,000 paired draws, seed 20261220, ≥ 9,900 jointly valid primary draws. Primary: candidate − PanDerm and candidate − T4-9
weighted F1 on re-splits, Bonferroni 97.5 % (quantiles 0.0125 / 0.9875), plus 95 %. Released: lesion-clustered bootstrap, 1,123 / 1,242
overlap documented. Promotion only if `rule.decide` returns all criteria true (package text, unchanged).

## MILK10k transfer
Governed by MILK-T4-20261220-v1 and its addendum A1 (frozen before any T4-LP comparative output; both routes).

## Software
Python 3.12.16, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.0.6; CPU only; 3 BLAS threads per process.

## Hashes (paths relative to the workspace)
c82234b2e253bea5b9bb6ebf4e0efc84788ead50618434a90697a35cca649629  t4lp_v1/t4lp.py
f8a00a6681543649467d67b6cc0b002c96aec6e51d088240071c1710a78a583c  t4lp_v1/local_map.py
976b520cb7d79bf3274f18d05964781352c9f8a08c691531860693a22f0994e9  t4lp_v1/rule.py
9e71687215d5e11a4c1deca10d4bc12064001379aa119d414de111611a447517  t4_ls_v1/t4ls.py
7a4b8faffb7bb20234b75e9d6bcbb09acf4c9b4a426870962bbd9a40c0996022  t4_bench_kit/kit/bench.py
001d9cc0f35e59a6ed235ec9eac8de22c238717bd198281801a790b1e2730081  t4_bench_kit/kit/adapters.py
ade350425cf4284302e41c6f217519ba759e1fcb513f8300aa16f6d58b5edad6  data/extensions/t4_ls_v1/seal.json
a82bdcd2a5719ca0d1752dac51fb5c6da80f589e1467cc3cff880ee3ca2f0423  data/extensions/t4lp_v1/image_sha256.npz
5313a5e627ee09d92be186a85c8190c4bac424a686a96dd678630c6a43c52caa  data/extensions/t4_ls_v1/state_rs0.npz
036709da6115a5e7034cfc384d15e3db9f018499d67cec7caa53eb708e2993e1  data/extensions/t4_ls_v1/state_rs1.npz
77496f3af02c9f0824f81d1fb3034095dca368f774d95bfc948708c86cdd04b2  data/extensions/t4_ls_v1/state_rs2.npz
4464492dec456569f5ac43f7f8cbd1dd9ef5f89745c07c5cc1e2143f55721216  data/extensions/t4_ls_v1/state_rs3.npz
50a5fd9ed46b0be2f8c0669314f9f432ccc7ccd947b48d3f6986e954407d1ca3  data/extensions/t4_ls_v1/state_rs4.npz
