# P23 — Pewton et al. (CMPB 2024), dark-corner artifacts (DCA): reproduce → beat

Paper: S. W. Pewton, B. Cassidy, C. Kendrick, M. H. Yap, *Dermoscopic dark corner artifacts removal: Friend or foe?*,
Computer Methods and Programs in Biomedicine 244 (2024) 107986 (preprint arXiv 2306.13446, read in full). Started by the main
session on 2026-12-05 as the replacement for SCORE / PruSC (failed their ERM gate), under the author's instruction to replace
any failed paper; admitted under the relaxed venue rule (solid journals) and the approximate-rebuild rule. Nothing is pushed.

## Registered before any run

**Gate (substitute for "within the paper's SD", because every result in the paper is a single run):** train the clean model
and the realistic-DCA model with 5 seeds each. REPRODUCED if, for both models, the paper's Table 5 values on the full DCA test
set (all sizes, 4,124 images) for **accuracy and AUC** (clean 0.57 / 0.61, realistic DCA 0.61 / 0.66) lie inside our 5-seed 95%
interval (mean ± t(0.975, 4) · SD). Otherwise at most one documented paper-vs-code variant, then stop as a dead end. The author
will review this substitute rule.

**Only if reproduced:** thesis arms on the same test sets (paired image bootstrap × seeds, Holm), reported overall and for the
large-DCA set separately (large DCA intrudes towards the lesion: the in-ROI angle).

## Data (approximate rebuild, rule 1)
- Split CSVs from github.com/mmu-dermatology-research/dca_artifact_removal (`Data/dataset_csv_files`): train 2,756 + 2,756,
  val 307 + 307, test small / medium / large / other (mel + oth). Image names encode the ISIC id (`ISIC2019_0034243_mel.jpg` =
  ISIC_0034243). Images: shared ISIC cache or ISIC API v2 full image → their `res_crop` (keep ratio, short side 224, centre
  crop) → JPEG q95 (`fetch.py`). Their source was Cassidy's de-duplicated 224 × 224 ISIC set built with the same `res_crop`.
- Fitzpatrick17k: 220 train/val melanoma images. The source URLs are dead (dermaamin.com 404), so all 220 come from the Kaggle
  mirror asosenge/fitzpatrick17k (per-file download by `md5hash`, matched via the flattened URL; `fetch_fitz_kaggle.py`):
  220 / 220 recovered, none missing. ISIC: 10,025 / 10,025 recovered.
- Synthetic DCA: masks = the group's released 2022 DCA masks (`Data/DCA_Masks/train/mel`, 1,657 masks);
  `dca.py` copies `augment_dca(..., blur_type='erode')` (realistic) and `augment_binary_dca` (binary); one random mask per
  train / val image, `random.seed(72)`, as in their notebook *Generate Non-Standardised DCA Dataset* (`build_sets.py`).

## Training (`train.py`; their training code is not released → paper Sec. 3.3 + Keras defaults)
InceptionResNetV2 (timm; 54.3 M parameters, as Keras), no pre-trained weights, Keras-style initialisation and BatchNorm
(momentum 0.99, eps 1e-3); input RGB / 255 (their `ImageDataGenerator(rescale=1/255)`), 224 × 224, no augmentation; SGD at the
Keras default (lr 0.01, no momentum), batch 64; categorical cross-entropy over 2 softmax outputs; ≤ 200 epochs, early stopping
patience 10 on validation accuracy, best-validation weights kept. Metrics as their `model_performance.py` (melanoma = positive;
argmax). Their per-epoch logs (`Models/balanced_dca_set/*/…csv`; paper Table 2: best epochs 29 / 15 / 30, val acc 0.82 / 0.81 /
0.81, val AUC 0.88 / 0.88 / 0.89) are the check on our training curves.

Deviations: PyTorch instead of TensorFlow 2.9; bf16 autocast; stored JPEG q95 instead of their JPEGs.
- Images that res_crop returns at 223 px are padded to 224 by duplicating the last row / column, exactly as their `isic_data._image_alter_selection` does at load time (applied once to the stored files).

## Gate result (2026-12-05, 5 seeds per model)
Faithful run (standard binary AUC): clean acc 0.550 ± 0.016 (paper 0.57, inside), clean AUC 0.684 ± 0.020 (paper 0.61,
**outside** [0.627, 0.741]), realistic acc 0.624 ± 0.049 (0.61, inside), realistic AUC 0.700 ± 0.028 (0.66, inside) → miss.
**The one allowed variant** (documented paper-vs-code discrepancy): their README reports every metric as **"Micro-Average"**,
i.e. AUC over the flattened one-hot (mel, oth) softmax outputs, not the standard binary AUC. With that definition: clean AUC
0.610 ± 0.012 (paper 0.61), realistic AUC 0.682 ± 0.043 (paper 0.66); all four checks inside the 95% intervals →
**REPRODUCED (variant: micro-averaged AUC)**. Files: `results/replication/pewton/gate{,_variant_micro_auc}.{json,md}`.
Large-DCA set (paper Table 6): clean acc 0.501 ± 0.002 (paper 0.51), TNR ≈ 0 as in the paper.

## Step 3 result — thesis arms on Pewton's own test (2026-12-05; `arms.py`, `results/replication/pewton/arms_comparison.csv`)
Against the realistic-DCA model (their method; 5 seeds), paired image bootstrap × seeds, Holm over arms b, c:

| arm | test set | AUROC ours / theirs (Δ, 95% CI low) | accuracy ours / theirs (Δ, CI low) | macro-F1 Δ (CI low) | Holm p |
|---|---|---|---|---|---|
| b DINOv2 masked + mask_cmc | all real DCA (4,124) | 0.802 / 0.700 (+0.102, 0.077) | 0.684 / 0.624 (+0.059, 0.020) | +0.063 (0.011) | ≤ 0.006 |
| b | large DCA (846) | 0.816 / 0.679 (+0.137, 0.086) | 0.725 / 0.625 (+0.100, 0.049) | +0.106 (0.052) | ≤ 0.001 |
| c U-MtE | all | 0.804 / 0.700 (+0.104, 0.079) | 0.687 / 0.624 (+0.063, 0.024) | +0.067 (0.016) | ≤ 0.005 |
| c | large | 0.822 / 0.679 (+0.143, 0.093) | 0.742 / 0.625 (+0.117, 0.067) | +0.125 (0.071) | ≤ 0.001 |

**BEATEN** by arms b and c on all three metrics, overall and on the large-DCA set. Honest reading: unmasked DINOv2 ERM also
beats their model (+0.088 AUROC overall), so most of the margin is the pretrained backbone vs their from-scratch
InceptionResNetV2; the thesis-specific part is the large-DCA set, where masking / U-MtE add +0.03 to +0.05 accuracy over ERM
(0.725 / 0.742 vs 0.695). mask_cmc (pooled) changes nothing measurable over ROI masking alone here: dark corners lie outside
the lesion, so masking already removes them. Arms a (competitor features) and d (EfficientNet-B0) were not run.
Not pushed; location test not run (needs the author's decision).

## Location test (2026-12-05; `location.py`, `results/replication/pewton/location/`)
Inside Pewton's own environment (their split and images; 10,045 images where both placements are feasible: 5,379 / 599 / 4,068):
black disc (27 px) placed outside (≤ 0.02 overlap) or inside (≥ 0.95) the lesion; train_corr (disc on 89.8 % of melanoma,
10.2 % of other) → reversed test (10.4 % / 89.4 %). Competitor = their realistic-DCA InceptionResNetV2 recipe (DCA applied on
top of the disc to every train / val image), 5 seeds per variant. Reversed-test AUROC (ours vs theirs; paired bootstrap ×
seeds; Holm over b, c):

| arm | outside | inside |
|---|---|---|
| b DINOv2 masked + mask_cmc | **0.801** vs 0.526 (+0.274, CI low 0.177, Holm p < 0.001) | **0.716** vs 0.462 (+0.254, CI low 0.162, Holm p < 0.001) |
| c U-MtE | 0.803 (+0.277, p < 0.001) | 0.370 (−0.092, Holm p 0.057) |
| ROI masking alone | 0.799 | 0.379 |
| ERM (unmasked DINOv2) | 0.544 | 0.512 |

Accuracy: b +0.189 (outside) / +0.152 (inside), both Holm p < 0.001. Clean-test AUROC: b 0.801 / 0.780 vs theirs 0.648 / 0.715.
**Reading:** with the disc outside the lesion, ROI masking alone removes the shortcut; with the disc inside, masking keeps it
and collapses (0.38), U-MtE also fails, and only mask_cmc keeps the reversed-test AUROC (0.716) — the thesis' in-ROI claim,
reproduced inside a second paper's own environment.
