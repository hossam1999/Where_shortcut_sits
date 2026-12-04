# P9c — SilverLining, calibrated paper-version re-implementation: gate distance (A63-P9c)

Counter-shortcut-half AUROC of test_counter (312 images), frozen configuration, seeds 10–12, each scored once. Gate distance |3-seed mean − published| vs 0.05 (also 0.03).

| setting | frozen cfg (block, D_y, ref, db select, db epochs) | calibration (reached?) | seeds | mean ± SD | clean half | published | gap | 0.05 | 0.03 |
|---|---|---|---|---|---|---|---|---|---|
| pnu_spatial | code, all, -, best, 15 | 0.131 (no) | 0.0 | 0.000 | 0.919 | 0.93 | -0.930 | fail | fail | failed by futility after 1 seed (A59)
| pnu_spectral | code, all, a52, best, 15 | 0.771 (no) | 0.5712 | 0.571 | 0.915 | 0.97 | -0.399 | fail | fail | failed by futility after 1 seed (A59)
| pnu_both | code, all, a52, best, 15 | uncalibrated | — | — | — | 0.94 | — | — | — | not run (final runs stopped by the author before any test score)
