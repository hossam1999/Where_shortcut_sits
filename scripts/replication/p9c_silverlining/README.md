# P9c — SilverLining (WACV 2026), calibrated paper-version re-implementation (A69, A63-P9c + addenda)

Label everywhere: **calibrated paper-version re-implementation**. Paper: Unnikrishnan, Brudno, McIntosh, *SilverLining: Data-First
Mitigation of Spatial and Spectral Shortcuts Without Introducing New Confounders*, WACV 2026, pp. 1294–1303 (CVF open access) +
3-page supplement. Released code (used only for details the paper leaves open): github.com/theidentity/SilverLining_WACV2026 @
`785feb6`.

## Files
| file | content |
|---|---|
| `data.py` | benchmark rendering = their `dataloaders/pnu_dataset.py` (unit-tested pixel-identical); calibration split (seed 0, 15 %) |
| `model.py` | `PaperDebiaser` (Eqs. 1–5), `CodeDebiaser` (released block, C3 = code), `Classifier` (the code's ResNet-18) |
| `clean.py` | Eq. 6 + 13 (`class_union`), spatial correction, Eq. 14 (`spectral_clean`), Supp. B.3 references, the code's image writing |
| `train.py` | the code's training loop (AdamW, plateau, AMP, best clean-val AUROC) and the pipeline per setting |
| `calibrate.py` | registered greedy calibration order (≤ 20 configurations, seed 0) → `results/replication/silverlining_p9c/calibration_log.csv` |
| `freeze.py` | closest configuration per setting → `frozen.json` (before any test score) |
| `final.py` | frozen configuration, seeds 10–12, scored once on test_counter; futility; `gate.{json,md}` |
| `compare.py` | committed arm scores vs P9c (crossed bootstrap, Holm) → `comparison{,_pi}.{csv,md}` |
| `tests/test_p9c_silverlining.py` | unit tests + toy check |

## Paper → code map
| paper (page / equation / table) | statement | here |
|---|---|---|
| p. 3, Eq. 1 | patches p_i, h_i = φ(p_i), φ = ResNet-18 | `model.patchify`, `FeatureExtractor` (code's 3×3 stride-1 stem, random init) |
| Supp. Table 4 | image 224, patch 14 → N = 256 | `train.PATCH = 14` |
| p. 3, Eqs. 2–4 | a = (hW^Q)(hW^K)^T/√d_k, α_s = softmax(a), o = α_s(hW^V) | `model.Attention` (C3 = paper); `CodeDebiaser` (C3 = code, addendum 1) |
| p. 3, Eq. 5 | z = (1/N) Σ o_i → linear → CE with the class label | `PaperDebiaser.forward`; loss on shortcut images (code) in `train.fit(debiaser=True)` |
| p. 3, Eq. 6 | P_k^y = TopK(class-mean α_s, k) | `clean.class_union` (D_y = C1); per-patch score = mean over queries (code `get_top_k`) |
| Supp. Table 4 / B.1 | K spatial 1/128 → k 2; K spectral 1/256 → k 1 | `train.K_SPATIAL`, `K_SPECTRAL`, k = int(K·N) |
| p. 4, Eq. 13 + text | P_union = ∪_y P_k^y, masked uniformly on all images regardless of class (A52) | `clean.spatial_clean` (fill 0 = code) |
| p. 4, Eqs. 7–9 | 2-D FFT, magnitude, h_f = log M | `clean.log_mag` (fftshift as code; floor 1e-8) |
| p. 4, Eqs. 10–12 | attention on spectral patches | same debiaser class on `log_mag` input (`kind="spectral"`) |
| p. 4, Eq. 14; Supp. B.1, B.3 | x' = βx + (1−β)x_r on P_union; β = 0.95; reference from the unbiased training samples, different class | `clean.spectral_clean` (magnitude, own phase, real part = code), `clean.pick_refs` (C2 for val/test) |
| (order not stated) | Both = spectral then spatial | `train.VARIANT["pnu_both"]` (code's `slvr_spectral_then_spatial`) |
| Supp. A | 20 epochs | classifier 20 epochs; debiaser length = C5 {15 (code), 3 (Supp. Table 3 short phase)} |
| not stated → code | AdamW 1e-3, ReduceLROnPlateau p5 ×0.1, batch 64, early stop 15, AMP, best clean-val AUROC | `train.fit`; debiaser checkpoint = C4 {best, last, lowest} |
| not stated → code | corrected images written via batch min–max → uint8 → ImageNet normalisation | `clean.write_as_code`, `data.normalize` |
| Table 1 | counter-shortcut AUC .93 / .97 / .94 (Spatial / Spectral / Both, own setting); ERM .02 / .70 / .02 | `calibrate.TARGET`, `ERM_PUB`; metric = AUROC on the counter-shortcut half |

## Calibration knobs (A63-P9c, addendum 1, author's addendum 2)
C1 D_y ∈ {all, shortcut}; C2 val/test reference ∈ {A52, one-rule}; C3 block ∈ {paper, code}; C4 debiaser checkpoint ∈ {best,
last, lowest clean-val AUROC}; C5 debiaser epochs ∈ {15, 3}. Order fixed in the addendum (greedy, ≤ 20, seed 0).

## Run
```
P9C_SLVR_CODE=/workspace/ext/silverlining python -m pytest -q tests/test_p9c_silverlining.py
python scripts/replication/p9c_silverlining/calibrate.py
python scripts/replication/p9c_silverlining/freeze.py      # record in STATUS before any test score
python scripts/replication/p9c_silverlining/final.py
python scripts/replication/p9c_silverlining/compare.py
```
