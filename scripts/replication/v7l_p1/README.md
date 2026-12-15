# v7L method paper, phase P1 — runner (A71; `docs/PREREGISTRATION_V7L_P1.md`)

Every step below maps to a section of the registration. Nothing here changes an arm, grid, flag rule, split or endpoint; the frozen
modules (`arm_v3/armv3.py`, `armv4.py`, `armv7.py`, `armv7l.py`, `p26_panderm/lesion_split.py`) are imported, not copied. Data and
features live under `/workspace/data` (never in the repository). Results: `results/v7l_p1/`; running log and deviations:
`results/v7l_p1/STATUS.md`.

| file | registration | what it does |
|---|---|---|
| `common.py` | Fixed elements; Arms | data (`bcn20000.csv`), ISIC 2019 flags (missing = 0), `lesion_split.py` folds (`StratifiedGroupKFold(10, shuffle, 0)`, groups = `lesion_id`; re-split k: test k, val k+1), the ≥ 3 eligibility rule (`armv4.fit`), arms R0–R7: R0 = PanDerm's `train_linear_probe` (fixed cost D·C/100, train only); R1 = balanced head on the LP feature; R2 / R3 / R4 = balanced head on masked / ring_zoom / both halves of the v7 features; R5 = `armv7.fit` (mask_cmc, mode on validation); R6 = `eraser.fit`; R7 = `armv7l.fit` |
| `eraser.py` | New code: global LEACE | R6: `armv4.leace` with global instead of per-class centring, shrinkage 0.1; head identical to `armv4.fit(eraser='leace')` |
| `boot.py` | Statistics | lesion-level paired bootstrap within fixed folds: lesions resampled with replacement within each test fold, every image of a sampled lesion kept (implemented as per-image lesion counts), per-fold metric on the resample, averaged equally over folds; 10,000 replicates, seed 20261215; same draws for every arm. Metrics on the GPU equal scikit-learn's on the explicit resample (tested) |
| `feats.py` | Encoder; E1 / E2 features | LP feature (their `forward_features`, whole image) and v7 features (masked ‖ ring_zoom, last-4 CLS+mean, D4) once for all 12,413 images; `masks224` with P26's `arms.masks`; E2 disc placements (P26 `location.py` rule) and disc features |
| `e0.py` | E0 | manifest, lesion overlaps, class / flag counts, eligibility, feature hashes, evaluator table (their `metrics.py` macro vs weighted) on P26's saved probe predictions and on R0 refitted here (R0's one released-split score) |
| `e1.py` | E1 | R0–R7 on the five re-splits (natural validation), R0 / R5 / R7 on the released split (beside); N1 = R7 − R0, N2 = R7 − R5 on W-F1 (97.5 %); secondary contrasts |
| `e2.py` | E2 | location test on the same folds (binary); presence train_corr / validation train_corr (primary) or 0.5 / 0.5 (sensitivity) / test test_rev + clean; R0, R2, R4, R5 and R7 under disc only and disc + flags; L1 = R7(df) − R0, L2 = R7(df) − R5(df) on inside reversed AUROC (97.5 %) |
| `e3.py` | E3 | P16 trap splits, R4 / R5 / R7, flags none vs seven trap flags (original task) and disc only vs disc + seven flags (location variants; training-environment validation primary, P16's reversed validation beside); P16's crossed split × image bootstrap |
| `e4.py` | E4 | vignetting strata of the E1 test images; R7 − R0 error rate with lesion-level intervals; interaction estimated |
| `tests/test_v7l_p1.py` | New code: unit tests | global vs within-class LEACE differ on a toy and each removes its own covariance; R6 head = armv4 head except the eraser; bootstrap keeps lesions together and equals scikit-learn on an explicit resample; fold ids never share a lesion |

Order: `feats.py lp` → (U-Net retrain, STATUS deviation) → `feats.py masks` → `feats.py v7` → `e0.py` (stop on failure) → `e1.py` →
`feats.py disc` → `e2.py` → P16 `arms.py masks`, `location.py build` → `e3.py feats`, `e3.py run` → `e4.py`. Part 2 (E5–E9) only after
E0–E4 are pushed.

Engineering-only choices (no effect on what is estimated): images prepared in DataLoader workers and larger encoder batches (fp32, as
P26); v7 features stored as float16 and LP features as float32, as P26's feature files; GPU metrics for the bootstrap.
