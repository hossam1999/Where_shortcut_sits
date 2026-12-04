# P16 — CBDebug (Enouen & Galhotra, ICLR 2026), Post-hoc CBM on frozen BioMedCLIP, ISIC trap sets (Table 2, ISIC AUROC)

Status: LOCAL ONLY (author: nothing pushed until told).

## Setting (the paper's own)
Bissoto trap sets 1-5 (alceubissoto/debiasing-skin @ f93c865), DISC's split rule (train CSV; test CSV -> 20 % val / 80 % test,
`train_test_split(test_size=0.8, random_state=0)`): 1,822 / 154 / 618 per split; 2,594 ISIC 2018 Task 1-2 images (ISIC API v2),
BioMedCLIP (`hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, frozen) with its preprocessing; concept bank =
DISC's 53 texture concepts + the 8 ISIC concepts of Yuksekgonul et al. (BioMedCLIP text embeddings, unit norm); PCBM =
SGDClassifier(log loss, elastic net, alpha 0.02, l1_ratio 0.99, class-balanced); permutation weighting (GradientBoosting 200,
5 folds x 5 permutations); Mixup 0.75/0.25 with concept-bank images, p_aug = ((max w - w)/max)^gamma, gamma = 5 (ISIC);
5 splits x seeds 1-3 = 15 runs. Code: ported from github.com/ericenouen/cbdebug @ 3808f71 (released PCBM path).
**Substitution:** the ISIC LLM feedback (GPT-3.5, list not published) is replaced by a fixed rule from the paper's prompt,
decided before any run: not spurious = the 8 dermoscopic concepts + {blotchy, dotted, flecked, freckled, scaly, veined, bumpy};
every other texture concept spurious; only concepts used by the original model are flagged (22-32 of 28-43 used).

## Reproduction (test AUROC, mean +- SD over 15 runs)
| method | ours | paper | gap |
|---|---|---|---|
| Original (benchmark) | 0.408 +- 0.037 | 0.393 +- 0.037 | +0.015 |
| Remove | 0.446 +- 0.152 | 0.417 +- 0.169 | +0.029 |
| Retrain | 0.406 +- 0.054 | 0.377 +- 0.059 | +0.029 |
| Reweight only | 0.545 +- 0.043 | 0.526 +- 0.052 | +0.019 |
| **CBDebug** | **0.498 +- 0.110** | **0.580 +- 0.116** | **within the paper's SD** |
Benchmark row and intermediate steps reproduce within 0.03; CBDebug is reproduced within the paper's reported standard deviation
(ours 0.498 +- 0.110 over 15 runs vs paper 0.580 +- 0.116; run-to-run spreads nearly identical).

## Our arms on CBDebug's own test (selection on each split's validation only; lesion ROI = shared U-Net)
| arm | AUROC | delta vs our CBDebug [95 % CI] | Holm p | beaten | vs published 0.580 |
|---|---|---|---|---|---|
| b DINOv2 @518 lesion-masked + mask_cmc | 0.766 | +0.269 [+0.198, +0.343] | 0.0004 | yes | +0.186 |
| a mask_cmc on BioMedCLIP (lesion-masked) | 0.654 | +0.157 [+0.080, +0.235] | 0.0004 | yes | +0.074 |
| d EfficientNet-B0 lesion-masked + mask_cmc | 0.644 | +0.147 [+0.069, +0.227] | 0.0004 | yes | +0.064 |
| c U-MtE (label-free) | 0.611 | +0.114 [+0.038, +0.191] | 0.0034 | yes | +0.031 |
| ROI masking alone (descriptive) | 0.603 | +0.105 [+0.030, +0.181] | - | - | +0.023 |
| ERM DINOv2 unmasked (descriptive) | 0.460 | -0.038 [-0.115, +0.043] | - | - | -0.120 |
Crossed (split x seed) x image bootstrap, 10,000; Holm over a-d. Arms a, b, d use the trap-set artifact labels at training;
CBDebug uses concept-level expert feedback; c is label-free.
Files: results/replication/cbdebug/{cbdebug_runs.csv, cbdebug_summary.csv, cbdebug_scores.csv.gz, feedback_flags.json,
arms_heads.csv, arms_selection.csv, arms_scores.csv.gz, comparison.{csv,json}, roi_summary.json}.

## Thesis location test in CBDebug's own environment (`location.py`; results/replication/cbdebug/location/)
Black disc (diameter 0.12 x width = 27 px) placed outside (overlap <= 0.02) or inside (>= 0.95) the U-Net lesion mask
(wtss.synthetic.find_best_placements_for_mask); 2,508 / 2,594 images feasible for both (same images in both variants); presence
train_corr (90 % malignant / 10 % benign), val + test test_rev (10 / 90) (wtss.synthetic.presence_vector, seed 0); same 5 splits.
Reversed-test AUROC (mean over splits; CBDebug mean +- SD over 15 runs):
| method | outside | inside | outside - inside |
|---|---|---|---|
| ROI masking alone (DINOv2 masked + LR) | 0.577 | 0.227 | -0.350 |
| c U-MtE | 0.588 | 0.231 | -0.357 |
| d EfficientNet-B0 masked + mask_cmc | 0.605 | 0.357 | -0.248 |
| b DINOv2 masked + mask_cmc | 0.571 | 0.505 | -0.066 |
| a BioMedCLIP masked + mask_cmc | 0.547 | 0.489 | -0.058 |
| CBDebug | 0.348 +- 0.196 | 0.367 +- 0.243 | +0.019 |
| ERM (DINOv2 unmasked) | 0.277 | 0.256 | -0.021 |
Arms vs CBDebug (crossed (split x seed) x image bootstrap, Holm over a-d; comparison_location.csv): outside — all four beat
(delta +0.200 / +0.223 / +0.240 / +0.257, CIs above 0); inside — none after Holm (b +0.139, raw p 0.043, Holm 0.130;
a +0.123, Holm 0.158; c −0.135; d −0.009). Masking removes the disc only outside the lesion; mask_cmc keeps most of its
benefit inside; CBDebug is location-independent but weak and unstable.
