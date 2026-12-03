# P13 — BIIGMA-Net (MICCAI 2025), calibrated re-implementation (A68, registration A63-P13)

Paper: D. Roy et al., "Background-Invariant Independence-Guided Multi-head Attention Network for Skin Lesion Classification",
MICCAI 2025 (open-access PDF `papers.miccai.org/miccai-2025/paper/2868_paper.pdf`; page numbers below are the PDF's running
numbers). Code base: github.com/shb2908/BIIGMA-Net @ `dff308f` (`src/train.py` is a stub; the working model is in
`BIGMA_HAM_4H.ipynb`). **Rule: the paper wins; the notebook supplies only what the paper leaves open; anything neither states is a
calibration knob (A68).**

## Files
| file | what |
|---|---|
| `data.py` | HAM10000 cache (224 px, nearest), registered splits (test / training / calibration / train' / inner validation) |
| `model.py` | BIIGMA-Net and the Baseline in PyTorch; HSIC, pruning + SA map, vector sampling, WCE, L_indep |
| `train.py` | one configuration: train, (optionally) select the epoch on the inner split, score the calibration or the test set once |
| `calibrate.py` | the A68 calibration (stage A Baseline, stage B BIIGMA-Net; order and stopping rules fixed before any score) |
| `arms.py` | arms a–d, ERM, "ROI masking alone" (A39 lesion ROI = HAM10000 manual masks) |
| `../../../tests/test_p13_biigma.py` | unit tests and the toy check |

## Equations and settings → paper
| item | paper | implementation |
|---|---|---|
| backbone F: DenseNet-121, ImageNet-pretrained | p. 6, Sec. 3.1 | `DenseNetTaps` (torchvision IMAGENET1K_V1) |
| final block R = F(x), 7 × 7 × 1024 | p. 3, Sec. 2 | `DenseNetTaps.forward` → `R` (norm5 + ReLU) |
| early exits R^(l) | p. 3 / Fig. 2 (p. 5) | code base: Keras `pool3_relu`, `pool4_relu`, `relu` = ReLU in transition2 (28²×512), transition3 (14²×1024), final |
| MICA: K parallel projections P = 1×1 conv + SE | p. 3, Sec. 2.1; Fig. 1 | `Projection` (code base: ReLU, no bias, he-normal; SE ratio 16; width = 1024) |
| reshape to HW × C, HSIC with RBF kernel, centring C | Eqs. 1–2, p. 4 | `rbf_hsic` (features mean-normalised over positions = r̂) |
| L_indep = (1/K²) Σ_{i≠j} HSIC + λ‖W_heads‖², λ = 1 | Eq. 3, p. 4 | `l_indep` (L2 normalised by the number of weights, code base) |
| R_CA = concat of the K heads | Eq. 4, p. 4 | `BIIGMA.mica` |
| adapters A = 1×1 conv + max-pool; S̃ = concat | Sec. 2.2, p. 5; Fig. 2 | `BIIGMA.adapters` + `F.max_pool2d` (//4, //2, 1); width = calibration knob U4 |
| prune channels with variance below the mean | p. 5 (text: "removing low-variance channels") | `prune_and_map` (the printed inequality is read as the text says) |
| M = sigmoid(channel mean(S)), M_inv = 1 − M | Eqs. 5–6, p. 5 | `prune_and_map` |
| background set from the batch, sampled Θ, H = M⊙R + M_inv⊙Θ | p. 5–6 | `vector_sampling` (code base: random permutation of the batch's M_inv-weighted vectors) |
| H_CA = MICA(H), the same block | Eq. 7, p. 6 | `BIIGMA.forward(sample=True)` |
| L_classif = L_WCE(G(R_CA)) + L_WCE(G(H_CA)); weights = inverse class frequency | Eq. 8, p. 6 | `wce`; estimate = calibration knob U3 (training set, sklearn "balanced", or per batch as the notebook) |
| L = L_classif + L_indep | Eq. 9, p. 6 | `train.py` |
| inference: original branch only | p. 6 | `predict` uses `logits` |
| G = classification head | p. 3 | code base: GAP + linear (he-normal) |
| input 224 × 224, normalised by 1/255 | p. 6, Sec. 3.1 | `data.py` (nearest resize = Keras default), `x / 255` in the model |
| Adam, lr 1e-4, up to 100 epochs | p. 6 | `train.py` (constant lr) |
| vector sampling after 20 epochs | p. 6 | `sample = ep > 20` |
| K = 3 heads, σ = 1.0 ("Best Configuration", ISIC 18) | Table 2, p. 7 | `BIIGMA(heads=3)`, `--sigma 1.0` |
| Baseline = "the backbone without enhancements" | p. 7 | `Baseline` (DenseNet-121 + G, L_WCE) |
| data: ISIC-18 = HAM10000, 7 classes, 80:20 train-test | p. 6 | `data.py` (stratified, image level, seed 0; rebuilt by rule) |
| metrics: macro F1, accuracy, recall, precision | p. 6; Tables 1–2 | `train.macro_scores` |
| targets: macro-F1 0.8220 / accuracy 0.8833 (Best), 0.7256 / 0.8431 (Baseline) | Table 2, p. 7 | A63-P13 |

## Not used from the notebook (the paper wins)
4 heads; batch size 2; the map-distance and KL loss terms; loss factors 0.5; average-pool adapters without a 1×1 conv; the SA map
without channel pruning; validating (and choosing the best model) on the test generator.

## Calibration knobs (unstated in the paper; A68)
U1 batch size {32, 16, 8}; U2 epoch selection {last of 100, best inner-validation macro-F1}; U3 class-weight estimate {training
set, per batch}; U4 adapter width {256, 1024}. Log: `results/replication/biigma/calibration_log.csv`; frozen choice:
`calibration_frozen.json` and STATUS.
