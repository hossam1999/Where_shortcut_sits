# T4B9-20261220-v1 — class-balanced T4-9 (T4-9b) vs the PanDerm-L probe on BCN20000 (registered before any T4-9b fit)
Exploratory follow-up, written 2026-12-20 ~16:08 UTC after T4LS-20261220-v1 results were seen (T4-9 lesion-disjoint wF1 vs PanDerm
+0.015, adjusted interval included 0; BACC +0.008 n.s.). The motivating gap (rare-class recall) was identified from those test results;
this is therefore a post-hoc, exploratory candidate. Completed results (T4B, T4LS) are unchanged.

Method: T4-9 exactly (features, LEACE with presence + eligible BCN flags, three views, consistency penalty, six (lambda, C) settings)
with ONE change: per-original cross-entropy mass multiplied by (n / (K n_c))^p, renormalised to N, p in {0, 0.5, 1}
(p = 0 is T4-9). 18 settings per split. Selection on validation only: max mean(validation weighted F1, validation balanced accuracy);
ties -> smaller p, lambda, C. Majority of fits must converge.
Splits: the released PanDerm split (train/val/test as distributed) and the five lesion-disjoint re-splits rs0-rs4 (P26 / T4LS, identical).
States sealed (sha256) before any test scoring; each test partition scored once.
Comparators (existing predictions, read-only): R0 = PanDerm-L linear probe (E1), R7 = v7L (E1), T4-9 (T4B released / T4LS rs).
Primary: T4-9b - R0 weighted F1, pointwise 95 %, separately on (a) released split, (b) lesion-disjoint (mean of rs0-rs4).
Secondary: BACC, weighted AUROC, weighted AP, per-class F1; contrasts vs R7 and T4-9 descriptive.
Uncertainty: 10,000 draws, seed 20261220; released = lesion bootstrap; lesion-disjoint = crossed re-split x lesion bootstrap (as T4LS).
Rebuild must reproduce eval.json exactly. Budget gate as T4LS (US$25 cap incl. 15 % margin, >= US$1 reserve); end 21:00 UTC.
No repo writes, pushes or uploads.
