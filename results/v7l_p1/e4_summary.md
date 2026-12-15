# E4 — natural vignetting strata (descriptive, from E1 predictions; pooled over the five lesion-disjoint test folds)

| stratum | images | lesions | error R0 | error R7 | R7 − R0 [95 % lesion-level] | mean recall R0 / R7 (classes ≥ 10) | interaction vs none [95 %] |
|---|---|---|---|---|---|---|---|
| vig_touching_lesion | 345 | 139 | 0.2464 | 0.2667 | +0.0203 [-0.0343, +0.0759] | 0.5034 / 0.5252 | -0.0062 [-0.0655, +0.0530] |
| vig_elsewhere | 3449 | 1496 | 0.3682 | 0.3700 | +0.0017 [-0.0174, +0.0204] | 0.3988 / 0.5154 | -0.0248 [-0.0530, +0.0030] |
| none | 2413 | 1022 | 0.3034 | 0.3299 | +0.0265 [+0.0039, +0.0499] | 0.4158 / 0.5428 | — |
| missing | 0 | 0 | | | | | |

Class prevalence per stratum: `n_class_*` columns of `e4_strata.csv`; per-class recall: `e4_recall.csv`. The interaction is estimated, not tested; sparse strata are read from counts and intervals only.
