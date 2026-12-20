# T4 benchmark addendum: report (T4B-20261220-v1; private, outside Git)

- **Status:** exploratory addendum on reused evidence.
- **Selection:** T4 was chosen retrospectively.
- **Prior scoring:** 2,836 of the 3,090 CBDebug test appearances were scored before. All 1,242 BCN test images were scored before by the
  P26 probe and v7L.

## Priority 1: CBDebug on the original ISIC tests

The test covers 5 splits × 618 images, 975 unique images in all. There is no disc, mask, flag or filter at test time.

| method (training information) | mean AUROC | Δ vs reproduction | 95 % | Bonferroni 97.5 % | valid draws |
|---|---|---|---|---|---|
| **T4** (PanDerm-L W blocks; triplets with synthetic disc; LEACE on presence + natural flags; pair penalty) | **0.6903** | **+0.1927** | [+0.1467, +0.2390] | [+0.1395, +0.2457] | 10,000 / 10,000 |
| CBDebug, reproduced (BioMedCLIP concepts + feedback replaced by a fixed rule; 3 seeds) | 0.4976 | — | — | — | — |
| CBDebug, published (ICLR 2026, Table 2) | 0.580 ± 0.116 (SD, not a CI) | no paired test | — | — | — |

**Per split (T4 / reproduction):**

| split | T4 | reproduction | Δ |
|---|---|---|---|
| 1 | 0.684 | 0.406 | +0.278 |
| 2 | 0.692 | 0.541 | +0.151 |
| 3 | 0.677 | 0.561 | +0.115 |
| 4 | 0.708 | 0.488 | +0.220 |
| 5 | 0.691 | 0.493 | +0.198 |

Leave-one-split-out Δ: +0.171 to +0.212.

**Verdict:**
- (a) Full coverage and compatibility: **yes**.
- (b) Above the published 0.580: **yes**.
- (c) Adjusted lower bound above 0: **yes**.
- **Exploratory benchmark target met.**

## Priority 2: BCN20000 nine-class, released split (1,242 test images, 1,013 lesions)

| method | weighted F1 | Δ vs P26 probe | 95 % | Bonferroni 97.5 % | valid draws |
|---|---|---|---|---|---|
| **T4-9** (nine-logit softmax; triplets; LEACE on presence + mvig_any; pair penalty; C 30, λ 0.01) | **0.8268** | **+0.0600** | [+0.0383, +0.0819] | [+0.0351, +0.0852] | 10,000 / 10,000 |
| P26 PanDerm linear probe (reproduced) | 0.7669 | — | — | — | — |
| PanDerm published | 0.772 | no paired test | — | — | — |
| v7L (thesis baseline, historical) | 0.814 | not paired here | — | — | — |

**Secondary metrics (descriptive; 9,991 valid draws, 9 undefined):**

| metric | T4-9 | probe | Δ | 95 % |
|---|---|---|---|---|
| balanced accuracy | 0.752 | 0.647 | +0.106 | [+0.045, +0.162] |
| weighted OvR AUROC | 0.969 | 0.951 | +0.018 | [+0.012, +0.023] |
| weighted AP | 0.897 | 0.842 | +0.056 | [+0.040, +0.070] |

**Verdict:**
- (a) Full coverage and compatibility: **yes**. All 1,242 images, nine labels, released partition.
- (b) Above the published 0.772: **yes**.
- (c) Adjusted lower bound above 0: **yes**.
- **Exploratory benchmark target met.**
- 0.827 is numerically above v7L's 0.814, but that difference is not a paired test.

**Disclosures:**
- **Lesion overlap:** 1,123 of 1,242 test images have their lesion represented in training (the released partition). No new-patient or
  new-lesion claim follows.
- **P26 weighting caveat:** weighted, not macro, precision–recall averaging.

**Development:**
- 6 / 6 fits converged.
- Validation weighted F1: C 0.3 / 3 / 30 = 0.715 / 0.792 / 0.829 at λ 0.01, and 0.711 / 0.795 / 0.828 at λ 0.1.
- C = 30 lies at the edge of the fixed grid; the grid was not extended.
- **Erasure columns:** presence plus mvig_any.
  - mvig_in_roi was ineligible: vascular lesion has 0 originals with it.
  - inkmark_in_roi was ineligible: solar lentigo has 0.
- **Feasibility:** 9,710 of 9,930 training originals are feasible.
  - Singletons by class: [76, 0, 109, 20, 6, 3, 4, 0, 2]. Their imbalance may leave a cue.
- **Sealed state sha256:** e028b1d4…74ce.

## Integrity

- **Tests:** the kit passes 11 / 11 with 0 skips.
- **Inputs:** input hashes are frozen before any fit.
- **Earlier private inventories:** re-verified, with 0 mismatches.
- **CBDebug parity:** below 1e-9 on all old clean rows.
- **Reference checks:**
  - P16 reference 0.49758537: matched.
  - P26 reference metrics: matched.
- **Rebuilds:** cbd_rebuild and bcn_rebuild match exactly.
- **One-time scoring:** marker files `cbd.started`, `bcn_dev.started` and `bcn_score.started` block re-scoring.
- **Manifest:** private manifest written (31 files). Nothing was committed, pushed or uploaded.

## Also logged

- **Owner-requested DDI-2 download (14:27 UTC):** HTTP 404; nothing was saved. This is not part of either benchmark.
- **Backup gap:** `/workspace` is not a persistent volume. No off-instance copy exists.
