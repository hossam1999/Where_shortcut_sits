# Baseline compatibility

## PanDerm (Yan et al., Nat Med 2025), nine-class BCN20000
- Reproduction (P26): their released PanDerm-L weights and unmodified `linear_eval.py`: wF1 0.767 vs reported 0.772; AUROC 0.956,
  BACC 0.647 inside the published intervals; AUPR 0.842 when class-frequency weighted (the paper's value 0.846; their released
  `metrics.py` macro-averages, giving 0.751). Documented in `scripts/replication/p26_panderm/README.md`.
- In this folder "PanDerm" is always the E1 R0 arm: their own `train_linear_probe` with their fixed settings on our PanDerm-L features.
  On the released split R0 reproduces 0.7669 wF1. On the lesion-disjoint re-splits R0 = 0.6517 wF1 / 0.4096 BACC / 0.9010 AUROC.
- **Released split is not lesion-disjoint:** 915 lesion IDs occur in train and test; 1,123 of 1,242 test images (90.4 %) show a
  lesion with training images. The paper's text describes a 60/20/20 "clean" split; the released CSV is 9,930 / 1,241 / 1,242.
  The paper has **no lesion-disjoint result**; every lesion-disjoint number here is our addition.
- Released-split contrasts compare against the same official-probe reproduction; the PanDerm paper's own number (0.772) is
  quoted only as a numerical reference, never as a paired comparator.

## v7L
- Two sources exist and are not mixed within one table: (a) the round-7 P26 v7L (`results/replication/panderm/round7`,
  lesion-disjoint 0.6538 / 0.5163 / 0.9104; its per-image predictions are no longer on disk), (b) the E1 R7 model
  (`results/v7l_p1/e1_scores.csv.gz`, lesion-disjoint 0.6613 / 0.5302 / 0.9108; released 0.8140). All paired comparisons in this
  folder use (b) because per-image predictions exist on identical images and folds. The decision pilot refitted (b) on
  train → validation only; C and the stored validation score were reproduced exactly in all five splits.

## Splits
- Lesion-disjoint re-splits rs0–rs4: `StratifiedGroupKFold(10, shuffle=True, random_state=0)` grouped by `lesion_id`; re-split k
  uses fold k as test, fold k+1 as validation, the rest as training (identical in P26 round 7, E1, T4LS, T4B9 and the pilot).
  Test fold k and validation fold k+1 of different re-splits overlap, so splits are not independent.
- Training eligibility for disc views (12,131 of 12,413 images feasible) and flags are those of the A8/T4 pipeline.

## CBDebug (Enouen & Galhotra, ICLR 2026)
- Qualified reproduction: AUROC 0.498 (SD 0.110 over 15 split–seed runs) vs their reported 0.580 (SD 0.116); their ISIC feedback
  list was unavailable, a substitute rule was fixed before fitting. The T4B comparison uses the full official evaluation sets
  (975 unique images) rather than the manuscript's 560–565-image intersection, hence 0.690 / +0.193 here vs 0.686 / +0.188 there.
- The two systems differ in encoder and supervision (concept feedback vs natural-artifact labels).

## MILK10k
- Not yet comparable: no model fitted. Scoring will be ISIC's hidden-label macro F1 at a 0.5 threshold per class; a displayed
  leaderboard value would be a numerical comparison only.
