# P26 — PanDerm (Yan et al., *Nature Medicine* 2025): BCN20000 linear probe — reproduce → beat → in-ROI vignetting

Target: "A multimodal vision foundation model for clinical dermatology", Nature Medicine 2025 (arXiv 2410.15038), BCN20000
(9 classes) linear-probe row of the dermoscopic skin-cancer table: PanDerm W-F1 0.772 (0.750–0.795), AUROC 0.952 (0.944–0.960),
BACC 0.662 (0.616–0.708), AUPR 0.846 (0.825–0.867); DINOv2 0.724 / 0.927 / 0.575 / 0.787. Code github.com/SiyuanYan1/PanDerm
@ fd7a807 (/workspace/third_party/PanDerm), released PanDerm-Large weights (`panderm_ll_data6_checkpoint-499.pth`) and the
released BCN20000 split (`bcn20000.csv`). Chosen by the author (2026-12-05) as a paper with metrics on ISIC 2019 data to beat;
BCN20000 is the ISIC 2019 component that carries the natural in-ROI vignetting shortcut found by our audit
(`results/replication/isic2019_artifacts/`: vignetting touching the lesion in 8.1 % of malignant vs 2.5 % of benign BCN images).
Nothing is pushed without the author's OK.

**Status (2026-12-06, branch `claude/arm-v3`, author's OK):** reproduced (weighted-AUPR variant). **Arm v7L** (round 8;
lesion-masked ‖ ring-zoom PanDerm features, within-class LEACE) beats PanDerm on their benchmark; after fixing the lesion leak in
their split, never worse and better on 3 of 4 metrics (BACC, AUROC, AUPR), W-F1 tied. Arm v3 (round 5) is superseded: it learned
CBDebug's synthetic disc through its unmasked view. Location test: beaten with the disc outside and inside the lesion.

## Reproduction (gate: our value inside the paper's 95 % CI for each reported metric)
Their `linear_eval.py` run unmodified (only missing pip packages installed: pycm, mlxtend, torchsnooper, tensorboardX; timm 1.0.30
instead of 0.9.16 — model built and loaded without errors): test W-F1 0.767, AUROC 0.956, BACC 0.647 → inside; AUPR 0.751 →
outside. **One documented paper-vs-code variant:** the released `metrics.py` averages AUPR over the 9 classes (macro); the
paper's AUPR matches the class-frequency-weighted average, computed from their saved predictions: **0.842 → inside**.
→ **Reproduced (variant: weighted AUPR).** Also logged: the released split is 9,930 / 1,241 / 1,242 (80/10/10) while the paper
text says 60/20/20; the released CSV (the authors' artifact) is used.

## Beat on their own test — registered before any arm is run
Same images, same split, test scored once per arm; selection on their validation split only.
- **Their model:** the reproduced PanDerm-Large linear probe (their code; per-image probabilities saved).
- **Our arms** (heads: class-balanced logistic regression, C ∈ {0.001 … 10}, mask_cmc mode pooled / per_class, chosen on
  validation balanced accuracy):
  - **a** = PanDerm-Large features of lesion-masked images + mask_cmc (the competitor's own backbone);
  - **b** = DINOv2 ViT-B/14 @ 518 lesion-masked + mask_cmc;
  - **masked** = PanDerm features of lesion-masked images, no cmc; **erm** = PanDerm features of the original images with our head
    (separates the head's effect from masking / cmc).
  Lesion ROI = shared lesion U-Net; outside the ROI = mean colour. Artifact flags for mask_cmc (training images only) = the
  ISIC 2019 artifact masks (Wegley et al. 2026, CC BY-NC): vignetting touching the lesion, any vignetting, ink touching the
  lesion — each used if every class has ≥ 3 training images with and without it.
- **Comparison:** paired image bootstrap (10,000) of W-F1, BACC, AUROC (one-vs-rest, class-frequency weighted: matches the paper, 0.951 on their predictions vs macro 0.965) and weighted AUPR differences vs their
  probe; Holm over arms a and b. **Beaten** = for W-F1, BACC and AUROC the Holm-adjusted 95 % CI of (ours − theirs) lies above 0
  and no reported metric is significantly worse.
- **Thesis view (descriptive, our addition):** the same metrics on their test images with vignetting touching the lesion vs the rest.

## Finding: their released BCN20000 split is lesion-leaky (checked 2026-12-05, before any arm result)
`bcn20000.csv` splits images, not lesions: 915 `lesion_id`s occur in both train and test; **1,123 of the 1,242 test images
(90.4 %) show a lesion that also has images in train** (3.5 images per lesion on average) — contrary to the paper's "clean
version of BCN20000, which ... addresses data leakage issues". Our pipeline adds no leakage (fits on train only, selection on
val only, flags from train only, lesion U-Net trained on HAM10000 = no BCN image).

## Added robustness check (our addition, registered before running): lesion-disjoint re-splits
Same images, labels and frozen features; 5 re-splits with sklearn StratifiedGroupKFold(n_splits=10, shuffle=True,
random_state=0), groups = lesion_id: re-split k uses fold k as test, fold (k+1) mod 10 as validation, the rest as train (≈ 80/10/10,
no lesion shared). On each: their probe refitted exactly as their code (`train_linear_probe`, cost = D·C/100, train only) and our
arms (same heads / selection as above). Comparison: paired image bootstrap within each re-split, combined over the 5 re-splits
(crossed re-split × image bootstrap), Holm over arms a and b; same "beaten" rule. Reported separately from the registered
comparison on their split.
- Solver note (2026-12-05, before any arm result): sklearn's CPU lbfgs took > 30 min per arm on 9,930 × 1,024 × 9 classes; heads use `fastlr.FastLR`, the identical class-balanced multinomial objective solved with GPU L-BFGS (max |Δp| vs sklearn 2e-7 on a check problem). Grid and selection unchanged.

## Round 2 — new arms (author's request, 2026-12-05; registered before running)
Motivation from round 1 (not from test numbers of any new arm): lesion masking discards informative peri-lesional skin, and
our class-balanced head trades W-F1 / AUROC for BACC. Round-2 arms therefore keep PanDerm's own probe unchanged and add only the
artifact projection:
- **a2** = their probe (`train_linear_probe`, cost = D·C/100, train only, no class weighting) on PanDerm features of the
  ORIGINAL images after mask_cmc (artifact flags as round 1; training images only).
- **a3** = their probe on [original ‖ lesion-masked] PanDerm features (2,048-d) after mask_cmc.
mask_cmc mode (pooled / per_class) chosen on their validation split by weighted F1 (their first reported metric); test scored
once. Evaluation: their split (paired image bootstrap, 10,000) and the 5 lesion-disjoint re-splits (crossed bootstrap).
Multiplicity: Holm over ALL thesis arms tried on this paper (round 1: a, b; round 2: a2, a3). Same "beaten" rule.

## Round 3 — one frozen arm for all papers (author's request, 2026-12-05)
Goal set by the author: an arm that beats PanDerm on both their split and the lesion-disjoint re-splits, then the SAME frozen
recipe on every paper already reproduced and beaten (CBDebug, Pewton; own tests and location tests).
- **Development on validation data only** (`dev_arm.py`): design space = feature view {original, original ‖ lesion-masked} ×
  mask_cmc {off, pooled, per_class} × class-weighting power {0 (theirs), 0.5, 1 (balanced)}; C tuned on validation. Score =
  mean(W-F1, BACC, weighted AUROC) on the 6 validation sets (their split's val + val folds of the 5 lesion-disjoint re-splits).
  The recipe (view, cmc, weighting) with the best mean over the 6 sets of its best-C validation score is frozen in
  `results/replication/panderm/round3/frozen_arm.json`; C stays selected on each split's / paper's own validation set by the
  same score (as for every arm).
- **Test, once:** PanDerm their split (paired bootstrap 10,000) and lesion-disjoint (crossed bootstrap); beaten = registered rule
  on both settings. Then the frozen recipe on CBDebug and Pewton with each paper's registered comparison. Holm over all arms
  tried on PanDerm (a, b, a2, a3, round-3 arm).
- **Frozen recipe (2026-12-06, from `dev_val_grid.csv`):** view = original ‖ lesion-masked features, class weighting = balanced
  (power 1). mask_cmc off (0.712615) and pooled (0.712596) tie on validation (Δ = 2e-5); because every other paper provides
  artifact flags, the recipe keeps the mask_cmc mode ∈ {off, pooled, per_class} and C as choices made on each paper's / split's
  own validation set by the same score (as every arm in the programme). Called **arm v2** below.

### Round 3 result (test scored once, 2026-12-06; `results/replication/panderm/round3/comparison_v2.csv`)
| setting | W-F1 (ours vs theirs, diff [95 % CI]) | BACC | AUROC (weighted) | AUPR (weighted) |
|---|---|---|---|---|
| their split | 0.779 vs 0.767, +0.012 [−0.007, 0.034] | +0.125 [0.078, 0.172] | +0.007 [0.002, 0.011] | +0.022 [0.009, 0.036] |
| lesion-disjoint (5 re-splits) | 0.634 vs 0.651, **−0.017 [−0.034, −0.002]** | +0.079 [0.046, 0.115] | −0.001 [−0.006, 0.003] | +0.004 [−0.004, 0.012] |

(unadjusted CIs; Holm only widens them.) **Verdict: arm v2 does NOT beat PanDerm in either setting** under the registered rule —
W-F1 is not above 0 on their split and significantly worse on the lesion-disjoint re-splits. Not applied to other papers.

## Round 4 — fine-tuned arm (author, 2026-12-06: "our arm doesn't have to be frozen"; registered before any fine-tuning run)
A fine-tuned arm is compared only with PanDerm **fine-tuned by their own recipe**, never with their linear probe.
- **Their fine-tuning, reproduced first (gate).** Their `run_class_finetuning.py` (README recipe: PanDerm_Large_FT, lr 5e-4,
  50 epochs, warmup 10, layer decay 0.65, drop path 0.2, wd 0.05, mixup 0.8 / cutmix 1.0, weighted sampler, sin pos emb, ImageNet
  mean/std, seed 0, `--TTA` at test as in their `script/finetune_train.sh` and README ("Enable TTA during testing"); best epoch by validation accuracy, their `--monitor acc` default) on
  their released split, nb_classes 9. Port changes (no effect on the optimisation): batch 32 × `update_freq` 4 = their effective
  128 (their lr scaling uses the effective batch; 128 does not fit 16 GB); the best checkpoint is kept in RAM instead of on disk
  (a ViT-L checkpoint with optimiser is ~3.6 GB, 2.5 GB free), wandb disabled. Paper number: Extended Data Table 37, BCN20000
  PanDerm (FT) 97.65 vs (LP) 95.19 — labelled "accuracy", but the LP value equals their reported LP weighted AUROC (0.952) and
  their LP accuracy is ≈ 0.77, so it is read as weighted AUROC (interpretation disclosed). **Gate: weighted AUROC within
  ± 0.01 of 0.9765** (no CI is given; 0.01 ≈ half-width of their LP AUROC CI). Missed → the fine-tuned comparison stops.
- **Our fine-tuned arm (fixed in advance, no tuning on any test):** the identical recipe plus the thesis ROI component —
  during training each image is replaced, with probability 0.5, by its lesion-masked view (shared lesion U-Net, outside the
  ROI = mean colour, as every arm); at validation / test the logits of the original and the lesion-masked view are averaged
  (also used for their best-epoch selection, so selection stays on validation; under their TTA each view gets their TTA
  transforms independently). mask_cmc is not used (round-3 validation:
  off ≈ pooled).
- **Settings:** their split, and lesion-disjoint re-splits 0, 1, 2 (the round-1 re-splits; 3 instead of 5 for compute, ~2 h per
  ViT-L run, disclosed). Both models trained on each setting with seed 0.
- **Comparison:** paired image bootstrap (10,000) of W-F1, BACC, weighted AUROC, weighted AUPR; lesion-disjoint = crossed
  re-split × image bootstrap. Beaten = registered rule (W-F1, BACC, AUROC Holm-adjusted CI above 0, nothing significantly
  worse) in **both** settings; Holm over all arms tried on PanDerm (a, b, a2, a3, v2, fine-tuned).
- **Gate result (2026-12-06):** their fine-tuned PanDerm on their split: weighted AUROC **0.985** (paper 0.9765 ± 0.01 → inside;
  reproduced), W-F1 0.894, BACC 0.865, accuracy 0.894 (vs their linear probe W-F1 0.767).
- **Run note (2026-12-06):** the first run of our arm on their split crashed after epoch 50 at their TTA test (DataLoader
  /dev/shm exhausted by 6-channel float 1024² test tensors); the best weights lived only in RAM and were lost, so no test
  prediction exists from it. Fix (identical values): the TTA test views are passed as uint8 and divided by 255 just before their
  TTA transforms (= ToTensor). The run is repeated unchanged (same seed) after the queued re-split runs.
- **Stopped by the author (2026-12-06 ~07:45 UTC)** for time: fine-tuning dropped. Only the gate (their FT reproduced) was
  completed; no fine-tuned arm result exists and none is claimed.

## Round 5 — v2 + richer frozen features (author, 2026-12-06; registered before any round-5 run; encoder stays frozen)
Starting point: arm v2 (round 3). Added, on validation only:
1. **Feature-level TTA:** PanDerm features averaged over the 8 dihedral transforms (flips × 90° rotations) of the 224 crop, for the
   original and the lesion-masked view (option: off / D4).
2. **Pooling:** {their `forward_features` output (= v2), [CLS ‖ mean patch token] of the last block, the same averaged over the
   last 4 blocks (each block output through the final norm), all four concatenated}.
3. **Head:** class-balanced logistic regression (FastLR, as v2, C on validation) or a 1-hidden-layer MLP (512 units, dropout 0.5,
   class-balanced CE, AdamW lr 1e-3, weight decay ∈ {1e-4, 1e-2} and epoch (≤ 200, every 10) chosen on validation; seed 0).
View = original ‖ lesion-masked and mask_cmc ∈ {off, pooled, per_class} as v2, chosen per split on its own validation set.
**Recipe selection (pooling × TTA × head):** by mean(W-F1, BACC, weighted AUROC) on validation sets that are never a test set:
their split's validation and lesion-disjoint re-split 4's validation fold (fold 5). (Round 3 selected on all 6 validation sets,
4 of which are test folds of other re-splits — corrected here.) The frozen recipe is written to `round5/frozen_arm.json` before
any test scoring; then the test is scored once on their split and the 5 lesion-disjoint re-splits with the round-3 comparison
(paired / crossed bootstrap vs their probe). Reported with unadjusted CIs and Holm over all arms tried on PanDerm.
- **Amendment (2026-12-06, before any round-5 test scoring; author agreed):** partial validation results showed the MLP head
  scoring far higher on their split's validation (lesions shared with train → rewards memorisation) than on the lesion-disjoint
  validation. Recipe selection therefore changed from the mean validation score to the **worst margin over PanDerm's own probe**
  (their `train_linear_probe` refitted on train only) across W-F1, BACC and weighted AUROC on both validation sets — aligned with
  the goal (beat them in both settings) and not winnable by the leaky set alone. Per-split choices unchanged.
- **Frozen recipe (2026-12-06 12:10, from `round5/dev_val_grid.csv`, before any test scoring):** pooling = [CLS ‖ mean patch]
  averaged over the last 4 blocks, TTA = D4, head = class-balanced logistic regression (view original ‖ masked; mask_cmc and C
  per split on validation). Worst validation margin over their probe +0.013 (their val W-F1 +0.075, BACC +0.169, AUROC +0.019;
  rs4 val W-F1 +0.036, BACC +0.147, AUROC +0.013); v2-equivalent row: +0.0001. Called **arm v3**.

### Round 5 result (test scored once, 2026-12-06 12:52; `results/replication/panderm/round5/comparison_r5.csv`)
| setting | W-F1 | BACC | AUROC (weighted) | AUPR (weighted) |
|---|---|---|---|---|
| their split: v3 vs their probe | 0.820 vs 0.767, +0.053 [0.030, 0.077] | 0.806 vs 0.647, +0.159 [0.111, 0.209] | 0.967 vs 0.951, +0.016 [0.010, 0.022] | 0.895 vs 0.842, +0.053 [0.037, 0.069] |
| their split: v3 vs the paper's reported value (95 % CI) | 0.820 vs 0.772 (0.750–0.795) | 0.806 vs 0.662 (0.616–0.708) | 0.967 vs 0.952 (0.944–0.960) | 0.895 vs 0.846 (0.825–0.867) |
| lesion-disjoint (5 re-splits) | 0.655 vs 0.651, +0.004 [−0.012, 0.020] | 0.501 vs 0.409, +0.093 [0.043, 0.140] | 0.907 vs 0.901, +0.006 [0.001, 0.010] | 0.724 vs 0.701, +0.023 [0.012, 0.033] |

Bonferroni-adjusted (7 arms) CIs: their split all four > 0; lesion-disjoint W-F1 [−0.016, 0.027], BACC [0.025, 0.159], AUROC
[−0.0002, 0.0115], AUPR [0.007, 0.036]. Per re-split W-F1 diff: −0.009, +0.028, +0.003, −0.014, +0.012 (descriptive).
**Verdict:** their split — **beaten** (every metric significantly better, also above the upper end of every paper CI).
Lesion-disjoint — **not beaten under the registered rule**: no metric worse, BACC and AUPR significantly better, AUROC
significantly better unadjusted only, W-F1 tied. Not tuned further on this test.

## Round 6 — v4: fixing v3's location-test leak (author, 2026-12-06; registered before any round-6 run)
Motivation (CBDebug location test, not a PanDerm test): v3 learned the synthetic disc both outside and inside the lesion
(reversed AUROC 0.35 / 0.32), likely through its unmasked (plain) view, which mask_cmc (1–2 directions) does not clean.
Candidates (v3 features and head unchanged): view {plain‖masked, masked only} × eraser {mask_cmc as v3, within-class LEACE
(Belrose et al., NeurIPS 2023; shrinkage 0.1; erases all linear information about the artifact flags given the class)}.
**Development without any paper's test image:** (1) PanDerm validation margins over their probe (W-F1, BACC, AUROC; their val
and re-split 4's val); (2) a dev location benchmark built only from BCN images that are in their train split and in lesion-
disjoint folds 6–9 (never a test or their-val image), same disc / presence protocol as the thesis location tests
(`v4_devloc.py`). **Rule:** eligible = worst PanDerm validation margin > 0; among eligible, the highest mean dev-location
AUROC (outside, inside) is frozen (`round6/frozen_v4.json`). Then v4 is scored once on PanDerm (their split, lesion-disjoint,
location test), CBDebug and Pewton (own tests and location tests) and the other repo papers.
- **Round 6 result (dev only, no test scored):** the rule froze plain‖masked + mask_cmc (= v3): the dev location benchmark was
  too easy (every candidate 0.79–0.87 reversed AUROC; masked-only most robust, 0.87 / 0.81) and masked-only lost to their probe on
  validation (worst margin −0.006). Round 6 is closed without a test; the author dropped the dev-split approach.

## Round 7 — lesion-zoom views (author, 2026-12-06: beat them on their data, no new splits, artifact-robust; registered before any run)
The plain (unmasked full) image is excluded (it carried v3's shortcut). Views, all PanDerm-Large frozen, last-4-block
CLS+mean, D4 TTA, as v3: **masked** (full frame, outside the lesion = mean colour; = v3's masked half), **masked_zoom** (square crop
around the lesion bounding box with 15 % margin on each side, from the full-resolution image, outside the lesion = mean colour),
**ring_zoom** (the same crop, unmasked: lesion + a thin band of surrounding skin). Candidates: masked_zoom, masked‖masked_zoom,
ring_zoom, masked‖ring_zoom, masked_zoom‖ring_zoom; head = v3's (balanced LR, mask_cmc / C on validation). **Selection on
PanDerm's validation only** (their split's val and re-split 4's val, never test sets): highest worst margin over their probe on
W-F1, BACC, AUROC; frozen in `round7/frozen_v7.json`; then scored once on their split and the lesion-disjoint re-splits.
- **Frozen (2026-12-06 17:15, `round7/dev.csv`):** views = masked ‖ ring_zoom (worst validation margin +0.0099; masked alone
  −0.0065, masked_zoom alone −0.0024). Called **arm v7**.

### Round 7 result (test scored once, 2026-12-06 17:48; `results/replication/panderm/round7/comparison_v7.csv`)
| setting | W-F1 | BACC | AUROC (weighted) | AUPR (weighted) |
|---|---|---|---|---|
| their split: v7 vs their probe | 0.798 vs 0.767, +0.031 [0.008, 0.056] | 0.797 vs 0.647, +0.150 [0.093, 0.207] | 0.964 vs 0.951, +0.012 [0.006, 0.018] | 0.882 vs 0.842, +0.041 [0.024, 0.057] |
| their split: v7 vs the paper (95 % CI) | 0.798 vs 0.772 (0.750–0.795) | 0.797 vs 0.662 (0.616–0.708) | 0.964 vs 0.952 (0.944–0.960) | 0.882 vs 0.846 (0.825–0.867) |
| lesion-disjoint (5 re-splits) | 0.656 vs 0.651, +0.005 [−0.014, 0.027] | 0.511 vs 0.409, +0.102 [0.029, 0.176] | 0.911 vs 0.901, +0.010 [0.005, 0.015] | 0.735 vs 0.701, +0.034 [0.017, 0.050] |

Bonferroni-adjusted (8 arms): their split W-F1 [−0.002, 0.065] (just touches 0), BACC / AUROC / AUPR above 0; lesion-disjoint
W-F1 [−0.020, 0.035], BACC [0.015, 0.203], AUROC [0.003, 0.016], AUPR [0.012, 0.056]. **Reading:** their split — all four metrics
significantly better unadjusted and above the upper end of every paper CI (W-F1 short of the adjusted rule by 0.002);
lesion-disjoint — never worse, BACC / AUROC / AUPR significantly better even after adjustment, W-F1 tied. v7 uses no unmasked
full image (thesis-consistent); its location tests follow.
- **v7 on CBDebug (2026-12-06):** own test AUROC 0.717 vs CBDebug 0.498 (+0.220 [0.145, 0.297], Holm p 0.0005, beaten);
  **location test failed:** reversed AUROC outside 0.42, inside 0.35 (CBDebug 0.35 / 0.37; masked + mask_cmc arms a/b
  0.55–0.57 / 0.49–0.51). Ring_zoom shows a disc adjacent to the lesion unmasked, and mask_cmc (1–2 directions) does not clean
  a 4,096-d feature space.

## Round 8 — v7L = v7 features + within-class LEACE instead of mask_cmc (author, 2026-12-06)
Order set by the author to save time: (1) CBDebug own test + location test; only if the location test is passed, (2) PanDerm
validation check (worst margin over their probe > 0 on both validation sets), then (3) PanDerm test once (their split,
lesion-disjoint). Nothing else changes (features, C grid, selection score).
- **v7L on CBDebug (2026-12-06):** own test 0.715 vs 0.498 (+0.217 [0.145, 0.292], Holm p 0.0005, beaten). Location test with
  the disc flag only: 0.40 / 0.35. The location sets are Bissoto trap sets whose own artifacts are reversed at test (with no
  disc at all v7 scores 0.48 there vs 0.71 on the own test with the trap flags); with all known training artifact flags (disc +
  the 7 trap-set labels, as on the own test): reversed AUROC outside 0.616, inside 0.511 (formal comparison: `v7l_allflags_*`).

### Round 8 result — v7L on PanDerm (validation then test once, 2026-12-06 19:14; `results/replication/panderm/round7/comparison_v7l.csv`)
Validation margins over their probe: their val W-F1 +0.044, BACC +0.133, AUROC +0.015; re-split 4 val +0.009, +0.104, +0.008.
| setting | W-F1 | BACC | AUROC (weighted) | AUPR (weighted) |
|---|---|---|---|---|
| their split: v7L vs their probe | 0.814 vs 0.767, +0.048 [0.024, 0.073] | 0.804 vs 0.647, +0.157 [0.099, 0.214] | 0.967 vs 0.951, +0.016 [0.009, 0.022] | 0.892 vs 0.842, +0.050 [0.032, 0.068] |
| their split: v7L vs the paper (95 % CI) | 0.814 vs 0.772 (0.750–0.795) | 0.804 vs 0.662 (0.616–0.708) | 0.967 vs 0.952 (0.944–0.960) | 0.892 vs 0.846 (0.825–0.867) |
| lesion-disjoint (5 re-splits) | 0.654 vs 0.651, +0.003 [−0.016, 0.024] | 0.516 vs 0.409, +0.108 [0.036, 0.179] | 0.910 vs 0.901, +0.009 [0.005, 0.014] | 0.734 vs 0.701, +0.033 [0.017, 0.047] |

Bonferroni over 9 arms: their split all four CIs above 0 (W-F1 [0.014, 0.082]); lesion-disjoint BACC [0.020, 0.209], AUROC
[0.002, 0.016], AUPR [0.012, 0.054], W-F1 [−0.023, 0.032]. **Verdict:** beats PanDerm on their benchmark (registered rule met,
above every paper CI); after fixing the lesion leak, never worse and better on 3 of 4 metrics (BACC, AUROC, AUPR), W-F1 tied.
v7L uses no unmasked full image. Location test: see below (beaten in both positions).

## Location test (v7L vs their linear probe; `location.py`; results/replication/panderm/location/)
Their released split, 12,236 feasible images (9,790 / 1,218 / 1,228), malignant vs benign, disc 12 % of width, train_corr → test_rev.
Reversed-test AUROC: outside **0.892 vs 0.520 (+0.372 [0.340, 0.404])**, inside **0.854 vs 0.377 (+0.478 [0.443, 0.510])**; BACC and
W-F1 +0.19 to +0.31; all Holm p < 0.001 → **beaten in both positions**. Clean AUROC v7L 0.932 / 0.919 vs probe 0.870 / 0.854.
