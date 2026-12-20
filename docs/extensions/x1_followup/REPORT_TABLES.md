# X1 — generated tables (from committed aggregates; 2026-12-20 07:25 UTC)

All rows exploratory (x). Adjusted CI = the family's Bonferroni interval.
## P1A — A3 / A4 attribution (worst-position reversed square AUROC)

| dataset | contrast | family | Δ | adjusted CI |
|---|---|---|---|---|
| pad | A4 - A3 | primary (k = 2: PAD, BCN) | +0.123 | [+0.092, +0.156] |
| pad | A4 - A4-noL | secondary (k = 3 per dataset) | +0.128 | [+0.096, +0.163] |
| pad | A3 - A1 | secondary (k = 3 per dataset) | +0.062 | [+0.005, +0.122] |
| pad | A7 - A3 | secondary (k = 3 per dataset) | +0.117 | [+0.057, +0.179] |
| bcn | A4 - A3 | primary (k = 2: PAD, BCN) | +0.191 | [+0.165, +0.222] |
| bcn | A4 - A4-noL | secondary (k = 3 per dataset) | +0.156 | [+0.132, +0.182] |
| bcn | A3 - A1 | secondary (k = 3 per dataset) | -0.001 | [-0.021, +0.019] |
| bcn | A7 - A3 | secondary (k = 3 per dataset) | +0.138 | [+0.108, +0.174] |

## P1B — triplet mechanism (C1 = T0, C3 = T1, C4 = T2, C5 = T3, C6 = T4)

| dataset | contrast | family | Δ | adjusted CI |
|---|---|---|---|---|
| pad | C2 - C1 | primary (k = 5 per dataset) | +0.339 | [+0.274, +0.405] |
| pad | C3 - C2 | primary (k = 5 per dataset) | +0.005 | [-0.000, +0.012] |
| pad | C3 - C0 | primary (k = 5 per dataset) | +0.017 | [+0.005, +0.031] |
| pad | C5 - C3 | primary (k = 5 per dataset) | +0.001 | [-0.001, +0.003] |
| pad | C6 - C4 | primary (k = 5 per dataset) | +0.001 | [-0.000, +0.003] |
| pad | (C5 - C3 worst reversed) - (C5 - C3 clean) | joint (k = 2 per dataset) | +0.000 | [-0.001, +0.002] |
| pad | (C6 - C4 worst reversed) - (C6 - C4 clean) | joint (k = 2 per dataset) | +0.001 | [-0.001, +0.002] |
| bcn | C2 - C1 | primary (k = 5 per dataset) | +0.349 | [+0.308, +0.397] |
| bcn | C3 - C2 | primary (k = 5 per dataset) | -0.001 | [-0.004, +0.003] |
| bcn | C3 - C0 | primary (k = 5 per dataset) | +0.010 | [+0.001, +0.018] |
| bcn | C5 - C3 | primary (k = 5 per dataset) | +0.009 | [+0.003, +0.016] |
| bcn | C6 - C4 | primary (k = 5 per dataset) | +0.006 | [-0.000, +0.013] |
| bcn | (C5 - C3 worst reversed) - (C5 - C3 clean) | joint (k = 2 per dataset) | +0.001 | [-0.000, +0.003] |
| bcn | (C6 - C4 worst reversed) - (C6 - C4 clean) | joint (k = 2 per dataset) | -0.001 | [-0.002, +0.000] |
| ham | C2 - C1 | primary (k = 5 per dataset) | +0.223 | [+0.192, +0.257] |
| ham | C3 - C2 | primary (k = 5 per dataset) | +0.001 | [-0.003, +0.005] |
| ham | C3 - C0 | primary (k = 5 per dataset) | -0.008 | [-0.012, -0.004] |
| ham | C5 - C3 | primary (k = 5 per dataset) | +0.004 | [-0.000, +0.008] |
| ham | C6 - C4 | primary (k = 5 per dataset) | +0.004 | [-0.000, +0.007] |
| ham | (C5 - C3 worst reversed) - (C5 - C3 clean) | joint (k = 2 per dataset) | +0.001 | [-0.001, +0.003] |
| ham | (C6 - C4 worst reversed) - (C6 - C4 clean) | joint (k = 2 per dataset) | +0.001 | [-0.001, +0.003] |
| cbd | C2 - C1 | primary (k = 5 per dataset) | +0.311 | [+0.283, +0.339] |
| cbd | C3 - C2 | primary (k = 5 per dataset) | -0.003 | [-0.010, +0.005] |
| cbd | C3 - C0 | primary (k = 5 per dataset) | +0.095 | [+0.084, +0.106] |
| cbd | C5 - C3 | primary (k = 5 per dataset) | +0.010 | [+0.005, +0.015] |
| cbd | C6 - C4 | primary (k = 5 per dataset) | +0.005 | [+0.000, +0.010] |
| cbd | (C5 - C3 worst reversed) - (C5 - C3 clean) | joint (k = 2 per dataset) | +0.013 | [+0.010, +0.015] |
| cbd | (C6 - C4 worst reversed) - (C6 - C4 clean) | joint (k = 2 per dataset) | +0.007 | [+0.005, +0.008] |

## A10 — imperfect inference masks (worst-position reversed AUROC, perturbed − original mask)

| dataset | contrast | Δ | adjusted CI |
|---|---|---|---|
| pad | A1|ero5 - A1|orig | -0.008 | [-0.024, +0.006] |
| pad | A1|ero10 - A1|orig | -0.013 | [-0.039, +0.013] |
| pad | A1|dil5 - A1|orig | +0.006 | [-0.007, +0.019] |
| pad | A1|dil10 - A1|orig | +0.017 | [-0.003, +0.040] |
| pad | A3|ero5 - A3|orig | -0.002 | [-0.007, +0.003] |
| pad | A3|ero10 - A3|orig | -0.001 | [-0.008, +0.005] |
| pad | A3|dil5 - A3|orig | +0.001 | [-0.004, +0.006] |
| pad | A3|dil10 - A3|orig | +0.001 | [-0.006, +0.009] |
| pad | A4|ero5 - A4|orig | -0.000 | [-0.004, +0.004] |
| pad | A4|ero10 - A4|orig | +0.000 | [-0.005, +0.005] |
| pad | A4|dil5 - A4|orig | -0.001 | [-0.005, +0.003] |
| pad | A4|dil10 - A4|orig | +0.000 | [-0.006, +0.006] |
| pad | A7|ero5 - A7|orig | -0.007 | [-0.026, +0.010] |
| pad | A7|ero10 - A7|orig | -0.015 | [-0.045, +0.013] |
| pad | A7|dil5 - A7|orig | -0.001 | [-0.020, +0.017] |
| pad | A7|dil10 - A7|orig | +0.004 | [-0.026, +0.035] |
| bcn | A1|ero5 - A1|orig | +0.001 | [-0.007, +0.008] |
| bcn | A1|ero10 - A1|orig | -0.007 | [-0.021, +0.007] |
| bcn | A1|dil5 - A1|orig | -0.016 | [-0.026, -0.007] |
| bcn | A1|dil10 - A1|orig | -0.030 | [-0.048, -0.013] |
| bcn | A3|ero5 - A3|orig | -0.004 | [-0.005, -0.002] |
| bcn | A3|ero10 - A3|orig | -0.008 | [-0.011, -0.005] |
| bcn | A3|dil5 - A3|orig | -0.000 | [-0.002, +0.001] |
| bcn | A3|dil10 - A3|orig | -0.001 | [-0.006, +0.003] |
| bcn | A4|ero5 - A4|orig | +0.002 | [-0.001, +0.004] |
| bcn | A4|ero10 - A4|orig | +0.002 | [-0.002, +0.007] |
| bcn | A4|dil5 - A4|orig | -0.002 | [-0.005, +0.000] |
| bcn | A4|dil10 - A4|orig | -0.003 | [-0.008, +0.001] |
| bcn | A7|ero5 - A7|orig | +0.001 | [-0.006, +0.007] |
| bcn | A7|ero10 - A7|orig | -0.002 | [-0.016, +0.011] |
| bcn | A7|dil5 - A7|orig | -0.007 | [-0.015, +0.001] |
| bcn | A7|dil10 - A7|orig | -0.007 | [-0.021, +0.008] |

## A9 — real dermoscopic hair, BCN (worst-position AUROC with transferred hair; k = 8 as frozen)

| contrast | a | b | Δ | adjusted CI |
|---|---|---|---|---|
| A3 - A1 | 0.746 | 0.835 | -0.089 | [-0.114, -0.066] |
| A4 - A1 | 0.821 | 0.835 | -0.014 | [-0.034, +0.006] |
| A7 - A1 | 0.844 | 0.835 | +0.010 | [-0.009, +0.030] |
| T2 - T1 | 0.857 | 0.859 | -0.002 | [-0.008, +0.004] |
| T3 - T1 | 0.867 | 0.859 | +0.008 | [+0.001, +0.015] |
| T4 - T2 | 0.869 | 0.857 | +0.011 | [+0.003, +0.020] |
| T4 - A4 | 0.869 | 0.821 | +0.048 | [+0.033, +0.066] |

## A11 — intermediate overlap (AUROC(0 %) − AUROC(100 %), inside-trained heads)

| dataset | contrast | Δ | adjusted CI |
|---|---|---|---|
| pad | [AUROC(0) - AUROC(1)] A4 - A1 (inside-trained / shared heads) | -0.388 | [-0.456, -0.320] |
| pad | [AUROC(0) - AUROC(1)] A7 - A1 (inside-trained / shared heads) | -0.291 | [-0.345, -0.239] |
| pad | [AUROC(0) - AUROC(1)] T3 - T1 (inside-trained / shared heads) | -0.001 | [-0.003, +0.001] |
| pad | [AUROC(0) - AUROC(1)] T4 - T2 (inside-trained / shared heads) | -0.001 | [-0.003, +0.001] |
| bcn | [AUROC(0) - AUROC(1)] A4 - A1 (inside-trained / shared heads) | -0.384 | [-0.425, -0.349] |
| bcn | [AUROC(0) - AUROC(1)] A7 - A1 (inside-trained / shared heads) | -0.317 | [-0.352, -0.287] |
| bcn | [AUROC(0) - AUROC(1)] T3 - T1 (inside-trained / shared heads) | -0.001 | [-0.002, +0.001] |
| bcn | [AUROC(0) - AUROC(1)] T4 - T2 (inside-trained / shared heads) | +0.001 | [-0.001, +0.003] |

## P6 — cross-encoder (worst-position reversed AUROC)

| dataset | encoder | contrast | Δ | adjusted CI |
|---|---|---|---|---|
| pad | dino | T1 - T0 | +0.385 | [+0.292, +0.482] |
| pad | dino | T1 - C2 | +0.003 | [-0.009, +0.016] |
| pad | dino | T3 - T1 | +0.002 | [-0.001, +0.006] |
| pad | dino | T4 - T2 | +0.001 | [-0.002, +0.004] |
| pad | r34 | T1 - T0 | +0.571 | [+0.483, +0.662] |
| pad | r34 | T1 - C2 | +0.011 | [-0.013, +0.038] |
| pad | r34 | T3 - T1 | +0.006 | [-0.012, +0.024] |
| pad | r34 | T4 - T2 | +0.010 | [-0.007, +0.028] |
| pad | dfz | T1 - T0 | +0.240 | [+0.163, +0.320] |
| pad | dfz | T1 - C2 | +0.002 | [-0.005, +0.008] |
| pad | dfz | T3 - T1 | -0.005 | [-0.024, +0.014] |
| pad | dfz | T4 - T2 | -0.004 | [-0.023, +0.013] |
| bcn | dl | T1 - T0 | +0.357 | [+0.314, +0.411] |
| bcn | dl | T1 - C2 | -0.000 | [-0.003, +0.003] |
| bcn | dl | T3 - T1 | +0.004 | [-0.001, +0.011] |
| bcn | dl | T4 - T2 | +0.003 | [-0.005, +0.010] |
| bcn | dfz | T1 - T0 | +0.122 | [+0.092, +0.159] |
| bcn | dfz | T1 - C2 | +0.001 | [-0.000, +0.003] |
| bcn | dfz | T3 - T1 | +0.001 | [-0.001, +0.002] |
| bcn | dfz | T4 - T2 | -0.001 | [-0.003, +0.001] |
| bcn | dino | T1 - T0 | +0.411 | [+0.363, +0.467] |
| bcn | dino | T1 - C2 | -0.000 | [-0.005, +0.003] |
| bcn | dino | T3 - T1 | +0.003 | [-0.003, +0.010] |
| bcn | dino | T4 - T2 | +0.004 | [-0.003, +0.011] |
| bcn | r34 | T1 - T0 | +0.442 | [+0.390, +0.498] |
| bcn | r34 | T1 - C2 | +0.006 | [-0.001, +0.013] |
| bcn | r34 | T3 - T1 | +0.003 | [-0.002, +0.009] |
| bcn | r34 | T4 - T2 | +0.003 | [-0.004, +0.009] |

## B4 — primary (B4(τ) − CE(τ) BACC, pp)

| cohort | Δ pp | 97.5 % CI | 95 % CI |
|---|---|---|---|
| pad | +0.47 | [+0.04, +1.44] | [+0.04, +1.30] |
| ham | -0.34 | [-0.98, +0.00] | [-0.88, +0.00] |

## Regeneration from saved predictions

| study | table | same shape | max |Δ| | text mismatches | checked (UTC) |
|---|---|---|---|---|---|
| p1a | p1a_attribution.csv | True | 0.0 | 0 | 2026-12-20 01:16 |
| p1b | p1b_mechanism.csv | True | 0.0 | 0 | 2026-12-20 01:16 |
| a10 | a10_masks.csv | True | 0.0 | 0 | 2026-12-20 01:16 |
| a9 | a9_real_artifact.csv | True | 0.0 | 0 | 2026-12-20 01:16 |
| a11 | a11_overlap.csv | True | 0.0 | 0 | 2026-12-20 01:16 |
| p6 | p6_cross_encoder_full.csv | True | 0.0 | 0 | 2026-12-20 07:25 |
