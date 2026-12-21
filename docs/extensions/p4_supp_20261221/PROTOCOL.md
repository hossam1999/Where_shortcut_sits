# P4-SUPP-20261221 — supplementary paired degradation analysis (POST HOC, EXPLORATORY)
Written 2026-12-21 ~10:49 UTC, after the P4 point estimates were already published (P4, OVN-20261221-v1) and before any new interval was computed.
This is post hoc exploratory work: it makes no confirmatory claim and changes no earlier result or registration.
Limits: CPU only; saved P4 predictions only (no training, inference, extraction or tuning); 20 min; USD 0.07; USD 27 cumulative usable.

## Population
- BCN20000 nine-class, lesion-disjoint re-splits rs0–rs4: the A8 disc-feasible test originals saved by P4, with 1,206 / 1,210 / 1,206 / 1,226 / 1,202 rows.
- Marked rows carry the registered disc at the A8 inside / outside placements; unmarked rows are unchanged (verified bit-identical across views).
- Classes: 0 = melanoma, 1 = SCC.
- Preflight (agg/preflight.json) reproduces the published values exactly: T4-9-Z clean 0.675765242618152, worst 0.6713864843050196; WZ clean 0.6752247248399611, worst 0.6443413368614147.
- Inputs are hash-checked against the overnight inventory.

## Models
T4-9-Z vs WZ (the matched clean classifier on identical frozen features). No other candidates.

## Endpoint
- Robust(M) = min(wF1_inside, wF1_outside); Drop(M) = wF1_clean − Robust(M).
- Main endpoint: Reduction = Drop(WZ) − Drop(T4-9-Z); positive favours T4-9-Z.
- The relative reduction (100 × Reduction / Drop(WZ)) is descriptive only.

## Uncertainty
- The original P4 implementation (eval_bcn.run): crossed re-split × lesion bootstrap, 10,000 draws, seed 20261221, equal split means, shared lesion weights, identical draws for both models and all views.
- Within each draw: weighted F1, worst position (minimum of the split-averaged inside / outside values, the original P4 order), degradation, and the difference in degradation are all recomputed.
- Paired percentile 95 % interval, usable draws, tail counts, and per-split estimates.
- The original minimum of 9,900 usable draws applies.

## Secondary (exploratory, 6 contrasts)
- Degradation-reduction contrasts for: inside wF1, outside wF1, worst BACC, worst macro-F1, worst melanoma recall, worst SCC recall.
- Ordinary 95 % and Bonferroni (6) simultaneous intervals.
- Clean differences (T4-9-Z − WZ) are reported alongside.
- Non-significance never implies equivalence.
