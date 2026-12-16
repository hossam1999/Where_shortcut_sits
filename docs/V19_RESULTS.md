# v19 results — image + clinical metadata beats the published image-only probes

16 December 2026. Registration: `docs/PREREGISTRATION_V19.md` (4440031). Frozen: `results/v19/frozen.json` (8045051). Scored once:
aa489bf. Every number below comes from the saved one-time predictions (`results/v19/scores.csv.gz`, `results/v16/scores.csv.gz`,
`results/v17/scores.csv.gz`).

## Summary

v19 meets the author's success rule (v16 Amendment 3: succeed where v14 failed while keeping its successes) on **all 6 required
cells**. It is the first version to beat DermFM-Zero-Open on PAD-UFES-20.

**Scope of the claim.** v19 uses clinical metadata recorded with each image:
- PAD-UFES-20: 21 fields, including lesion history, size, age and body region;
- HAM10000: age, sex and body site.

The published probes it is compared with use the image alone. The result is therefore **"image + metadata beats the image-only linear
probes"**, not an image-only win. The best image-only versions, v17 and v18, met 5 / 6 cells and failed PAD vs Open (v18: 379 vs 370 /
461, Holm p 0.23).

## 1. Method

| Part | What it is |
|---|---|
| Image features | DermFM-Zero-Open (frozen, official transform). Mean patch token after blocks 15, 18, 21 and the official pooled feature G, each averaged over 8 rotations / flips of the 224 crop. |
| Lesion block L | v13's E7 lesion-mask block (7,168-d; PanDerm + DermLIP masked views). |
| Metadata block M | PAD: 21 PAD-UFES fields, excluding `diagnostic` and `biopsed`; 90 one-hot / numeric columns. HAM: age, sex, localization; 20 columns. |
| Head | One multinomial logistic regression on the blocks, with training-only per-block standardisation and unit norm (v13 BlockProbe). PAD α 0.5, C 1; HAM α 1, C 10. |
| Training data | E7 training rows only. Settings come from non-test development. |

Scientific basis:
- intermediate-layer probing (Head2Toe, Evci et al. 2022);
- orientation-invariant feature averaging;
- the established value of PAD-UFES clinical metadata for diagnosis (Pacheco & Krohling 2020; MetaBlock 2021).

## 2. Required cells (author's rule: Holm-2 vs Open, Holm-4 vs DermLIP)

Paired cluster bootstrap: 10,000 draws, seed 20261215; lesion clusters for HAM, patient clusters for PAD. "< 1e-4" means no
bootstrap draw was ≤ 0 (resolution 1 / 10,000).

| Cell | v19 | Probe | Fixed / broken | Δ (95 % CI) | Holm p | Verdict |
|---|---|---|---|---|---|---|
| HAM vs DermFM-Zero-Open | 1,406 / 1,503 (93.55 %) | 1,346 (89.55 %) | 85 / 25 | +4.0 pt (+2.6 to +5.4) | < 1e-4 | beaten |
| **PAD vs DermFM-Zero-Open** | **405 / 461 (87.85 %)** | **370 (80.26 %)** | **45 / 10** | **+7.6 pt (+4.6 to +10.8)** | **< 1e-4** | **beaten** |
| HAM vs DermLIP ViT-B/16 | 93.55 % | 85.10 % | 162 / 35 | +8.5 pt (+6.6 to +10.3) | < 1e-4 | beaten |
| HAM vs DermLIP PanDerm-B | 93.55 % | 88.36 % | 113 / 35 | +5.2 pt (+3.6 to +6.8) | < 1e-4 | beaten |
| PAD vs DermLIP ViT-B/16 | 87.85 % | 76.14 % | 68 / 14 | +11.7 pt (+8.2 to +15.3) | < 1e-4 | beaten |
| PAD vs DermLIP PanDerm-B | 87.85 % | 73.97 % | 85 / 21 | +13.9 pt (+9.9 to +17.9) | < 1e-4 | beaten |

## 3. Unseen patients (reported, not required)

PAD, 5 patient-disjoint folds over all 2,298 images (the v16 run's folds). v19 was refitted in each fold on that fold's training rows.
The probes are the v16 run's official refits on the same folds.

| v19 | Open | DermLIP ViT | DermLIP PanDerm |
|---|---|---|---|
| 1,953 / 2,298 (84.99 %) | 1,775 (77.24 %): +7.7 pt, 240 / 62, p < 1e-4 | 1,707 (74.28 %): +10.7 pt | 1,657 (72.11 %): +12.9 pt |

The PAD-UFES E7 test shares 201 / 404 patients with training. The unseen-patient result shows that v19's gain does not depend on that
overlap.

## 4. Secondary metrics (saved predictions; `results/v19/context.csv`)

| Protocol | Arm | Accuracy | Balanced accuracy | Macro-F1 | Brier |
|---|---|---|---|---|---|
| PAD T3 | v19 | 0.879 | 0.831 | 0.853 | 0.183 |
| PAD T3 | v17 (image only) | 0.816 | 0.776 | 0.781 | 0.263 |
| PAD T3 | Open | 0.803 | 0.747 | 0.765 | 0.286 |
| HAM T2 | v19 | 0.936 | 0.908 | 0.910 | 0.101 |
| HAM T2 | Open | 0.896 | 0.804 | 0.819 | 0.151 |

PAD per-class recall, v19 vs Open:

| NEV | BCC | ACK | SEK | SCC | MEL |
|---|---|---|---|---|---|
| 0.81 vs 0.68 | 0.94 vs 0.90 | 0.94 vs 0.82 | 0.83 vs 0.74 | 0.47 vs 0.47 | 1.00 vs 0.88 |

SCC remains the hardest class and is not improved.

## 5. Where the gain comes from (development, non-test rows; `results/v17/dev_log_full.csv`)

| Development (PAD, 1,837 non-test images) | Grouped CV | E7-like CV | E7 val / 344 |
|---|---|---|---|
| Metadata only | 1,351–1,359 | 1,379–1,384 | 251–253 |
| G+L (v13 base) | 1,463 | 1,475 | 275 |
| v17 (image only) | 1,489 | 1,483 | 282 |
| v19 (v17 + metadata) | 1,568 | 1,579 | 297 |

- Metadata alone is weak (about 74–75 %), and so is the image model alone. Combined, they add about 4–5 points over the image model.
- On test, v19 vs v17 is +29 PAD images (405 vs 376) and +6 HAM images; HAM's metadata is sparse.
- No new test fit was made for attribution.

## 6. Disclosure

- **Adaptive.** v19 was designed after the v8–v18 test outcomes were seen. In this programme the E7 PAD test set has been used by
  v8, v9, v10, v11, v13, v14, v16, v17, v18 and v19. No within-version correction removes that history.
- **Pre-scoring protections:**
  - development used non-test rows only;
  - the settings were fixed in development;
  - registration and freeze preceded the single score;
  - the comparison-class change was put to the author before any test use.
- **Not like for like.** v19 uses metadata the official probes do not. It also uses lesion masks (manual HAM masks, U-Net PAD masks)
  through L, as v13 did.
- **References.** The paper-probe predictions are this project's reproductions with the authors' code: Open matches Table 7 exactly;
  the DermLIP probes are within 0.005 of the published numbers.
- **Scope.** This is a bounded benchmark result on two datasets. An external cohort is needed for independent replication.

## Addendum — v23, mask-free image + metadata (registered, frozen and scored once after this write-up)

v23 is v19 without the lesion-mask block L. It uses DermFM-Zero multi-layer view-averaged features plus the same metadata block, with
PAD C 1 and HAM C 30 (`docs/PREREGISTRATION_V23.md`; frozen cce1220). At inference it needs **only the photograph and the clinical
record**: no segmentation, and no manual HAM masks.

| Cell | v23 | Probe | Fixed / broken | Δ (95 % CI) | Holm p |
|---|---|---|---|---|---|
| PAD vs DermFM-Zero-Open | 407 / 461 (88.29 %) | 370 (80.26 %) | 46 / 9 | +8.0 pt (+5.0 to +11.2) | < 1e-4 |
| HAM vs DermFM-Zero-Open | 1,389 / 1,503 (92.42 %) | 1,346 (89.55 %) | 77 / 34 | +2.9 pt (+1.5 to +4.3) | < 1e-4 |
| PAD vs DermLIP ViT / PanDerm | 88.29 % | 76.14 % / 73.97 % | — | +12.2 / +14.3 pt | < 1e-4 |
| HAM vs DermLIP ViT / PanDerm | 92.42 % | 85.10 % / 88.36 % | — | +7.3 / +4.1 pt | < 1e-4 |
| Unseen-patient PAD vs Open (reported) | 1,954 / 2,298 (85.03 %) | 1,775 (77.24 %) | 243 / 64 | +7.8 pt | < 1e-4 |

v23 meets the rule (6 / 6) with a simpler input set than v19. Compared with v19, it is 2 images higher on PAD and 17 lower on HAM:
the HAM mask block helps a little on HAM.

## Image-only search after v19 (development only; `results/v20/STATUS.md`)

The following were all tried on non-test rows:
- lesion-pooled DermFM-Zero tokens;
- 448-px input;
- partial fine-tuning;
- PanDerm-Large;
- a hierarchical ACK / BCC / SCC specialist;
- ensembles.

All plateau at about 81–82 % PAD accuracy. 322 / 348 errors are shared across very different representations. They concentrate in
SCC (70 % wrong, mostly called BCC / ACK) and on biopsied lesions (25 % vs 7 % error). An image-only win over Open on PAD at
n = 461 was not achieved: the best image-only result was v18, 379 vs 370, p 0.23.
