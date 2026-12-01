# P6b — A56 diagnostic checklist (bias-1 gate failed; findings only, nothing tuned) — machine 4

Gate (A44): 5-seed mean **0.595** vs target 0.714 (gap -0.119; tolerance 0.05) → **failed**. Per seed: 0.606, 0.562, 0.614, 0.573, 0.619.

## 1. Port check
- PLDG tree HEAD `1dd999924e72e98b277fcbbd145e69db07993e13`; `git diff 1dd9999` vs `third_party/pldg/paths_port.patch` (changed lines): **identical**.
```
domainbed/clustering/domain_split.py   |  5 ++++-
 domainbed/networks.py                  | 17 +++++++++++++++++
 domainbed/scripts/train_latent_epvt.py | 11 ++++++-----
 3 files changed, 27 insertions(+), 6 deletions(-)
```
- Changed lines (all): paths/split/patience via environment variables in `train_latent_epvt.py`; activation checkpointing in `networks.py` (inactive: `PLDG_GRAD_CKPT=0` in every run); `tsne` import guard in `domain_split.py`. Folder names are symlinks outside the tree (`$WTSS_DATA/pldg/bias1_1/ISIC2019_train/{clean,…}` → P6's grouped folders).
- Untracked files in the tree (outputs/caches, not code): none.

## 2. Data and scoring
- Training folders vs `train_bias_1_1.csv`: 12359 images, labels (folder ben/mel = CSV label) **all match**; trap-set CSVs unchanged vs Bissoto `54b20fb`: train_bias_1_1.csv ✓, val_bias_1_1.csv ✓, test_bias_1_1.csv ✓; val 2059 / test 6181 images (= registered).
- Eval transform (`MelanomaDataset`, val/test): Resize((224, 224)), ToTensor, ImageNet normalisation — the registered one (item 5 compares it with EPVT's on fixed images).
- Checkpoint and scorer: the scored `pldg.pkl` re-validated (their loop / sequential) must equal the best logged validation ROC-AUC; the per-image test file must reproduce the scored AUROC; a re-score of the checkpoint must reproduce it.

| seed | validations | best val (epoch), log | ckpt val, their loop | ckpt val, sequential | test (scored) | test from per-image file | test re-scored | labels = CSV |
|---|---|---|---|---|---|---|---|---|
| 0 | 58 | 0.9561 (35) | 0.9561 | 0.9561 | 0.6065 | 0.6065 | 0.6065 | yes |
| 1 | 36 | 0.9523 (13) | 0.9523 | 0.9523 | 0.5624 | 0.5624 | 0.5624 | yes |
| 2 | 101 | 0.9654 (81) | 0.9654 | 0.9654 | 0.6144 | 0.6144 | 0.6144 | yes |
| 3 | 47 | 0.9577 (24) | 0.9577 | 0.9577 | 0.5730 | 0.5730 | 0.5730 | yes |
| 4 | 76 | 0.9579 (53) | 0.9580 | 0.9580 | 0.6195 | 0.6195 | 0.6195 | yes |

Per-epoch curves: `diag_curves.png` (left validation every epoch; right test — descriptive only, never used for selection — at the saved checkpoints: epoch 0, epoch 50 if reached, and the selected best epoch). A per-epoch test curve was not logged: the logging pass failed its neutrality check (STATUS 08:40 UTC), so it was not used.

- seed 0: epoch 0: 0.347, epoch 35: 0.606, epoch 50: 0.608
- seed 1: epoch 0: 0.455, epoch 13: 0.562
- seed 2: epoch 0: 0.366, epoch 50: 0.615, epoch 81: 0.614
- seed 3: epoch 0: 0.462, epoch 24: 0.573
- seed 4: epoch 0: 0.486, epoch 50: 0.602, epoch 53: 0.619

## 3. Pseudo-domains (4 clusters; K-means on layer-1 CLS features, epochs 0 and 10)

| seed | clustering | sizes (share) | largest share | > 80 %? | ARI vs Bissoto artifact domains | NMI vs domains | NMI vs class |
|---|---|---|---|---|---|---|---|
| 0 | epoch 0 | not saved (seed started before A56) | — | — | — | 0.080 | 0.120 |
| 0 | epoch 10 | not saved (seed started before A56) | — | — | — | 0.079 | 0.124 |
| 1 | epoch 0 | not saved (seed started before A56) | — | — | — | 0.080 | 0.120 |
| 1 | epoch 10 | not saved (seed started before A56) | — | — | — | 0.077 | 0.120 |
| 2 | epoch 0 | 3535 (29%), 2323 (19%), 3533 (29%), 2968 (24%) | 29% | no | 0.048 | 0.080 | 0.120 |
| 2 | epoch 10 | 3273 (26%), 1841 (15%), 4304 (35%), 2941 (24%) | 35% | no | 0.055 | 0.091 | 0.125 |
| 3 | epoch 0 | 3535 (29%), 2323 (19%), 3533 (29%), 2968 (24%) | 29% | no | 0.048 | 0.080 | 0.120 |
| 3 | epoch 10 | 3281 (27%), 1982 (16%), 4182 (34%), 2914 (24%) | 34% | no | 0.052 | 0.085 | 0.125 |
| 4 | epoch 0 | 3535 (29%), 3533 (29%), 2323 (19%), 2968 (24%) | 29% | no | 0.048 | 0.080 | 0.120 |
| 4 | epoch 10 | 3285 (27%), 4180 (34%), 1871 (15%), 3023 (24%) | 34% | no | 0.053 | 0.089 | 0.124 |

Artifact domains = P6's grouping of Bissoto's annotations (clean, dark corner, gel bubble, hair, ruler), the folders PLDG reads.
Agreement between seeds (ARI): epoch 0 seeds 2/3: 1.000; epoch 0 seeds 2/4: 1.000; epoch 0 seeds 3/4: 1.000; epoch 10 seeds 2/3: 0.922; epoch 10 seeds 2/4: 0.932; epoch 10 seeds 3/4: 0.926. The epoch-0 clustering uses layer-1 CLS features of the pretrained backbone before any training step (`domain_split.py`, no prompts), so it is the same for every seed when K-means converges to the same partition.

## 4. Seed spread
- Test AUROC per seed 0.606, 0.562, 0.614, 0.573, 0.619; mean 0.595, SD 0.026, range 0.562–0.619. Any seed ≥ 0.714: **no**; any seed within 0.05 of it: no.

## 5. Shared components (PLDG's code vs EPVT's code, as used in our reproduced EPVT runs)
- Eval transform, 8 fixed training images: max |PLDG − EPVT| = 0.00e+00.
- Training transform (same torch seed per image): max |PLDG − EPVT| = 0.00e+00; PLDG: `Compose(
    RandomHorizontalFlip(p=0.5)
    RandomVerticalFlip(p=0.5)
    RandomResizedCrop(size=(224, 224), scale=(0.75, 1.0), ratio=(0.75, 1.3333), interpola…`.
- Backbone at initialisation (ImageNet ViT-B/16, every featurizer tensor hashed): **identical** (150 tensors).
- ERM path (fresh ERM of each repository, seed 0, eval mode, the same input tensors): features max |Δ| 0.00e+00; logits max |Δ| 0.00e+00.
- Scorer: PLDG `eval_indomain` at `lib/misc.py:282`; `p6b_pldg_score.py` = `p6_epvt_score.py` with PLDG's code (diff: paths only).
- ERM / ViT / metrics source, PLDG vs EPVT: ERM class: identical; ViT featurizer: 60 differing code lines; eval_indomain: identical; compute_isic_metrics_binary: identical. The ViT lines PLDG adds are the forward-hook methods its clustering uses (`get_feature_from_input`, block/attention hooks), an unused `self.model` branch, and the port's environment-variable name; the forward path itself is compared numerically above (features and logits).

## 6. Known open points (listed without action)
- Which Bissoto split PLDG's Fig. 8 uses is not stated; split 1 is assumed (as for EPVT).
- A55 paper–code differences (ambiguous in the paper; not changed): (a) domain prompts in loader order while the mixed images are re-ordered (`algorithms.py:3510–3514, 3543–3561, 3568`); (b) surplus images mixed with themselves (`misc.py:203–206`, `algorithms.py:3558–3559`).
- Clustering at epochs 0 and 10 as released (paper: layer-1 CLS at epoch 5; A49).
- Their papers' trap-set results are figures only (digitised ±≈0.5 AUC); PLDG's value is ERM + the Fig. 8 label.


## A56 decision (machine 4, 2026-12-01 08:10 UTC, applied as registered)
- **Port or pipeline error of ours (items 1, 2, 5): none found.** Port diff = the registered patch; data, splits, labels and CSVs as
  registered; every scored checkpoint re-validates to its logged best validation ROC-AUC and re-scores to its test AUROC;
  transforms, backbone and the ERM path are numerically identical to EPVT's (max |Δ| = 0); the scorer = the authors' own trap-set
  test procedure (`gap_investigation.md`, finding 1).
- **Unambiguous paper–code difference outside A55: none.** "Clustering within each class" (procedure unspecified) and "one-time
  clustering at epoch 5" (A49; epoch unit unstated) are ambiguous; the protocol facts recovered from the authors' bytecode are code
  facts, not paper statements (A58 tests them as an exploratory run).
- **→ Stop (A56):** P6b is **"not reproduced" at bias 1** (5-seed mean 0.595 vs 0.714, gap −0.119); **no bias-0.9 run**; bias 0.9
  keeps the A50 descriptive published-value comparison; the bias-1 comparison is **second-tier (descriptive), Holm over 4**; the
  authors have been asked (`docs/EMAIL_DRAFT_YAN_PLDG.md`).
- Item 2 detail: per seed, the test AUROC of the saved checkpoints rises from 0.35–0.49 after one step (epoch 0) to 0.56–0.62 at
  the selected epoch and stays there (epoch 50: 0.60–0.62) — no seed passes through a high-test region that selection missed, as far
  as the saved checkpoints show.
- Arm a's lesion ROIs (A39): U-Net retrained with the unchanged script, held-out Dice 0.942 (P6: 0.942); ROI source table: the
  counts per source are identical to P6's (HAM 9,083 / ISIC 2018 2,593 / U-Net 8,923, 1 empty U-Net mask); the U-Net masks' mean
  area fraction is 0.3486 vs P6's 0.3455 (a retrained network; the manual masks are identical).
