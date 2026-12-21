<!-- Redacted copy of the frozen protocol (original sha256 87ff31abe74ea26fc9553fe029732e4a907f90da8ce251baba8e246fe340be3e); only the private path/environment line differs. -->
# Overnight closeout protocol — OVN-20261221-v1 (frozen before any new result)

Source brief: T4_Overnight_Closeout.md (author, 2026-12-21). Received 00:20 UTC; window ends 08:20 UTC; closeout from 07:50.
Git reference 94787b2d90d341b88b0e12b241e6345cdf6d63d8 (local worktree = remote tip). Environment: main Python 3.12 venv, V100 16 GB,
CPU quota 6.72 (cgroup 672000/100000). All work exploratory, on reused data. Private outputs only under <OVN> = [private run directory].
No push, upload, submission or external contact. Old files are read only (hashed before and after).

## Budget
Rate US$0.18651/h (platform dph_total); spend at receipt US$24.40 (platform duration x rate); ceiling US$28 incl. US$1 reserve (usable 27).
Remaining account credit NOT verifiable (container API key lacks user_read, HTTP 401). Rent is flat hourly; computation adds no charge, so
work proceeds; the 8-h window ends near US$25.9. Idle rent alone crosses US$27 at about 2026-12-21 14:15 UTC. Gate before each stage:
spend + rent to 08:20 + 25 % contingency on remaining work + US$1 <= 28.

## Common statistics
10,000 paired bootstrap draws, seed 20261221, identical draws for all arms within an analysis. Percentile 95 % intervals; Bonferroni 99 %
for the five primary contrasts (denominator 5 even if some are skipped): P1 T4-9-Z − WZ; P2a frozen T4-Z − WZ; P2b adapted T4-Z − adapted
WZ; P2b adapted T4-Z − frozen T4-Z; P4 T4-9-Z − correlated WZ. Fixed class lists; undefined class F1 = 0 (counted); < 9,900 usable draws
-> no interval claims. No equivalence claims from intervals crossing zero.
- BCN multiclass: rs0–rs4 equal split means, crossed re-split x lesion bootstrap (T4Z procedure); released split: lesion bootstrap.
- MILK: lesion = unit (two images together); pooled OOF; resample lesions within each held-out fold.

## P0 MILK integrity (no model calls)
Independent scorer: per class c, binary F1 of (q[:,c] >= 0.5) vs (y == c), 0/0 -> 0 (reported), unweighted mean over 11 classes; pooled
over 5,240 OOF lesions; also mean of fold scores. Compared with milk.macro_f1 on the saved route-Z OOF (C=3, lambda=0.01). Boundary test
values exactly 0.5. CSV: original sealed CSV vs the lesion_id copy (the only local copy of what was uploaded; identity with the upload is
not verifiable): hashes, header, 479 IDs vs MILK10k_Test_Metadata, numeric equality by ID x class, range, positives per row.
Binary saved-score checks (A11 location drop, hair crossed donor x lesion bootstrap T4 − T2, CBDebug shared-image weights) only from saved
predictions; missing linkage -> reported, not regenerated.

## P1 BCN matched attribution
Arms: W (4 whole-image blocks L15, L18, L21, G; 8-view mean) and WZ (W + ring-zoom CLS, mean), clean training originals only (all, incl.
non-feasible), weight 1 each, training-only per-block standardisation + unit norm (core.PairHead stats), no LEACE / discs / flags / class
weights / pair penalty. Head = bench.objective with lambda = 0 (pair term off; identical loss normalisation, unpenalised intercept,
L-BFGS-B, maxiter 500 then +2000 on iteration limit, ftol 1e-10). C in {0.3, 3, 30} chosen per split by validation weighted F1, ties ->
smaller C; >= 2 converged settings required; all failures recorded. Splits rs0–rs4 (primary) and released (secondary; 1,123 of 1,242 test
images share a lesion with training). States sealed (sha256) before test scoring. References read from saved files, never refitted:
T4-9-Z, T4-9, R0 (PanDerm probe), R7 (v7L) from t4z_v1/pred_*.npz; integrity check = their stored point estimates.
Primary: T4-9-Z − WZ, mean lesion-disjoint weighted F1. Secondary: WZ − W, T4-9-Z − T4-9, T4-9 − W, interaction (T4-9-Z − WZ) − (T4-9 − W),
T4-9-Z − R0, WZ − R0. Metrics: weighted F1, BACC, macro F1, weighted OvR AUROC and AP, per-class recall/F1/support.

## P2 MILK10k (5,240 labelled lesions only; the 479 blind lesions are never read)
Folds = milk.folds (StratifiedGroupKFold by lesion, seed 0). Audit: duplicates across folds (image sha256 exists), lesion/patient fields,
supplement prior ISIC IDs.
P2a (CPU): (1) route-Z OOF at C=3, lambda=0.01 recovered unchanged. (2) R0 single-view LP features do not exist for MILK -> the probe arm
is the four-block W clean control (P1 recipe, C=3), labelled "W clean control (not R0, not a published baseline)". (3) WZ clean six-block
head, C=3, image weight 1 (route-Z: each original image total weight 1). All arms: mean of the two image probability vectors per lesion,
registered one-positive encoding. Primary: frozen T4-Z − WZ; also T4-Z − W. Selection optimism disclosed (route-Z settings chosen on
these folds).
P2b (GPU): benchmark first (no accuracy); five folds if they fit in the window with P1/P2a/P3/closeout protected, else fold 0 only as a
feasibility pilot (decided from timing only). Recipe exactly as the brief: per fold re-initialise from the original PanDerm-L checkpoint;
train last transformer block + final normalisation + temporary 11-class linear head; earlier blocks frozen in eval mode; 224 PanDerm eval
preprocessing; clean whole images of both modalities; one uniformly sampled D4 transform per image per epoch; unweighted CE, equal
contribution per lesion (each image weight 1/2); 3 epochs; AdamW, encoder LR 1e-5, head LR 1e-3, weight decay 0.05 except biases and
normalisation; constant LR; grad-norm clip 1; effective batch 32 images by accumulation; V100 has no BF16 -> FP32; seed 20261221 + fold.
Final epoch sealed. Adapted features with the exact route-Z pipeline (pdfeat W definition; milk_z zoom definition; same masks, crops,
D4 views); training rows also inside / outside renders; L15/L18/L21 reused from the frozen cache only after a numerical parity check on a
sample (else recomputed). Fits on adapted features: WZ clean (C=3) and T4-Z (C=3, lambda=0.01, route-Z code path). Direct temporary-head
classifier (8 clean D4 views, probabilities averaged over views then images) = secondary reference. Comparisons on identical held-out
lesions: adapted T4-Z − adapted WZ; adapted T4-Z − frozen T4-Z (same fold); both WZ arms; change in T4-Z benefit.

## P3 BCN duplicate sensitivity (saved predictions only)
Exclusion sets fixed from identity evidence before any error is inspected: per split, every test lesion with an exact-byte duplicate in
train or val (from the existing T4Z audit); conservative set adds pHash <= 2 or cosine >= 0.99 flags. Same exclusions for every arm.
Recompute T4-9-Z vs R0, WZ, T4-9, v7L (R7); historical criterion (+0.025 and 97.5 % lower bound > 0 vs R0) reported separately.

## P5 timing / P4 stress test
P5: 96 deterministic BCN training originals (first 96 by sorted image ID among feasible training rows of rs0), 10 others for warm-up, batch
1, FP32, 8 views, three passes, alternating order; whole-image T4 vs T4-Z; cached-box vs live segmentation (if available). P4 only if
time remains and every prerequisite in the brief is met; otherwise documented skip.

## Failure policy
One logged engineering repair before scoring if it changes no scientific choice. After scoring, reporting repairs from saved predictions
only. A failed prerequisite blocks only its dependants.
