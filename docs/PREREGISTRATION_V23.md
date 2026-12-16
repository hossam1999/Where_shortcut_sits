# v23 — mask-free image + clinical metadata (registration)

Registered 2026-12-16 under the author's instruction to keep searching for a better solution. v23 is v19 without the lesion-mask
block L. At inference it needs only the photograph and the clinical record: no lesion segmentation, and on HAM no manual mask. That
removes v19's main practical caveat.

## 0. Disclosure

- **Adaptive.** v23 was designed after the v8–v19 test results were seen, including v19's 6 / 6. Developed on non-test rows only
  (`results/v17/dev_log_full.csv`, specs `V17noL*`).
- **Not like for like.** As with v19, the comparison is image + metadata vs the papers' image-only linear probes.

## 1. Motivation (development evidence)

DermFM-Zero tokens pooled inside the lesion mask carry the same information as the whole-image multi-layer features. Lesion-only:
1,471–1,489 / 1,837; v17: 1,483–1,489. This suggests L adds little once multi-layer DermFM-Zero features are used.

| Development | PAD grouped CV / 1,837 | PAD E7-like CV | PAD val / 344 | HAM val / 500 |
|---|---|---|---|---|
| v19 (with L) | 1,568 | 1,579 | 297 | 469 |
| **v23 (no L)** | **1,567** | **1,581** | **298** | 461 (C 30) |

## 2. Method (frozen)

- **Blocks:** DermFM-Zero blocks 15 / 18 / 21 + G, each averaged over 8 dihedral views (v17 features), plus the v19 metadata block M
  (same fields and encoding).
- **Head:** BlockProbe with block weights all 1, training-only per-block standardisation and unit norm.
- **Settings:** PAD C 1 (best grouped development CV); HAM C 30 (best HAM val over C ∈ {3, 10, 30}).
- **Fitting:** E7 training rows only.

## 3. Scoring and decision

Same as v19: the author's v14 rule (Open on HAM and PAD, Holm-2; both DermLIP probes on HAM and PAD, Holm-4; all 6 required).
Unseen-patient PAD is reported. Paper predictions are those saved by the v16 run. The marker `results/v23/scored/all.started` is
written first.
