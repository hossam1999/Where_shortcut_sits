# P11-v7L — v7L vs DCSM on the CheXpert drain benchmark (A70)

v7L = [lung-template-masked frame ‖ ring zoom around the template box] through DCSM's frozen MedImageInsight, D4-averaged, within-class LEACE of Drain (training images), class-balanced logistic regression; C = 0.001 (A21 grid, validation fairness 0.828, grid edge: lowest). One deterministic fit, paired with each of DCSM's 10 committed final runs (not re-run). Crossed run × image bootstrap 95 % CIs (10,000). Test sets: 50 + 50 images.

| method | aligned AUROC [CI] | **misaligned AUROC** [CI] | fairness score [CI] |
|---|---|---|---|
| v7L (MedImageInsight) | 0.746 [0.593, 0.875] | **0.858 [0.737, 0.951]** | 0.798 [0.692, 0.882] |
| DCSM (10 committed runs) | 0.772 [0.626, 0.901] | **0.885 [0.778, 0.963]** | 0.824 [0.724, 0.905] |

| Δ (v7L − DCSM) | misaligned (primary) | aligned | fairness |
|---|---|---|---|
| paired [95 % CI] | **-0.027 [-0.080, +0.019]** (p 0.2580) | -0.027 [-0.115, +0.051] | -0.027 [-0.081, +0.024] |

**A70 verdict: not beaten** — CI of Δ misaligned not above 0; fairness 0.798 < DCSM 0.824.

Reference (Holm over A62's arms a, b, d + v7L): v7L p_Holm 0.2580, Holm-adjusted CI [-0.080, +0.019] → not beaten.

Disclosure (A70): A70 was decided after DCSM's reproduced result (A62) and the registered arms' scores on the same test sets were known; v7L's recipe was fixed on PanDerm validation data (skin) and had never seen this benchmark. 50-image test sets.
