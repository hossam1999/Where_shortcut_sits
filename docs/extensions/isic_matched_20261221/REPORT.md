# ISIC matched-baseline extension (POST HOC, EXPLORATORY) — T4 vs published methods on identical images
Saved predictions only, CPU only. Protocol frozen before any contrast (sha 62e65fd4…).
These ISIC trap sets have already informed development decisions, so everything below is exploratory.

## 1. Integrity audit (agg/preflight.json)
- **Inputs**
  - T4: T4B-20261220-v1 private predictions; one deterministic run per split.
  - PCBM family and CBDebug: P16, seeds 1–3.
  - DISC / ERM: P8, rule "their", one run each.
  - All files hashed.
- **Full ISIC test sets:** five trap-set splits, each with 618 test images and 975 unique images overall.
  - T4 ids equal the CBDebug-pipeline test CSVs exactly (same order).
  - No test image is in that split's train or validation CSV.
  - Labels are identical across all sources, and each image has a consistent label across splits.
  - The three CBDebug seeds in the T4 file equal the P16 scores.
  - Score orientation: higher = malignant for every method, with no flipping.
- **Published aggregates reproduced to 6 decimals:** Original 0.407547, Remove 0.445646, Retrain 0.405962, Reweight 0.544771, CBDebug 0.497585, T4 0.690283.
- **DISC partition** rebuilt with P8's split():
  - the ordered validation and test indices of the CBDebug pipeline match DISC's rule exactly;
  - DISC's and ERM's saved rows equal DISC's 618-image test partition in every set;
  - P8 full-set means reproduce DISC 0.4895, ERM 0.5075.
  - **The P8 published-value gate FAILED (published DISC 0.551, ERM 0.364) and remains failed.**
- **Common intersection:** exactly 464 images per set (90–96 positives); no duplicates; labels agree.
  - No retained image is in either pipeline's train or validation partition.
  - Structural note: in every set, the 154 test images unique to DISC are CBDebug's validation images, and the 154 test images unique to CBDebug are DISC's validation images.

## 2. Full ISIC matched comparison (equal-weight mean of 5 splits; three-seed methods: per-seed AUROC averaged within split)
| Method | split 1 | 2 | 3 | 4 | 5 | Mean AUROC | T4 − method [95 %] | Bonferroni-10 CI | Holm p | Leave-one-split-out Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| **T4** | 0.684 | 0.692 | 0.676 | 0.708 | 0.691 | **0.690** | — | — | — | — |
| Original PCBM (Yuksekgonul et al., our BioMedCLIP impl.) | 0.441 | 0.418 | 0.414 | 0.399 | 0.366 | 0.408 | +0.283 [0.238, 0.327] | [0.220, 0.347] | 0.001 | 0.272–0.293 |
| Concept removal | 0.402 | 0.504 | 0.560 | 0.436 | 0.326 | 0.446 | +0.245 [0.196, 0.295] | [0.175, 0.315] | 0.001 | 0.214–0.277 |
| Removal + retrain | 0.365 | 0.418 | 0.370 | 0.458 | 0.419 | 0.406 | +0.284 [0.238, 0.332] | [0.220, 0.353] | 0.001 | 0.276–0.293 |
| Removal + reweight | 0.521 | 0.544 | 0.540 | 0.577 | 0.542 | 0.545 | +0.146 [0.097, 0.196] | [0.076, 0.218] | 0.001 | 0.141–0.149 |
| CBDebug (Enouen & Galhotra) | 0.406 | 0.541 | 0.561 | 0.488 | 0.493 | 0.498 | +0.193 [0.147, 0.240] | [0.127, 0.261] | 0.001 | 0.171–0.212 |

## 3. DISC–CBDebug common test intersection (464 images per set)
| Method | 1 | 2 | 3 | 4 | 5 | Mean AUROC | T4 − method [95 %] | Bonferroni-10 CI | Holm p |
|---|---|---|---|---|---|---|---|---|---|
| **T4** | 0.687 | 0.690 | 0.676 | 0.734 | 0.702 | **0.698** | — | — | — |
| DISC (P8 reproduction, gate failed) | 0.439 | 0.478 | 0.494 | 0.523 | 0.477 | 0.482 | +0.215 [0.170, 0.260] | [0.151, 0.280] | 0.001 |
| ERM (DISC baseline) | 0.503 | 0.509 | 0.502 | 0.522 | 0.475 | 0.502 | +0.195 [0.159, 0.232] | [0.143, 0.249] | 0.001 |
| CBDebug | 0.401 | 0.544 | 0.547 | 0.480 | 0.478 | 0.490 | +0.208 [0.158, 0.258] | [0.136, 0.279] | 0.001 |
| Original PCBM | 0.429 | 0.419 | 0.384 | 0.413 | 0.361 | 0.401 | +0.297 [0.248, 0.346] | [0.228, 0.367] | 0.001 |
| Removal + reweight | 0.519 | 0.553 | 0.513 | 0.576 | 0.537 | 0.539 | +0.158 [0.107, 0.211] | [0.085, 0.234] | 0.001 |

## 4. Statistics
- 20,000 paired bootstrap draws (T4B's bench.weights, seed 20261221): one multinomial weight per unique image id, shared across splits, seeds, methods and both tables.
- AUROC is recomputed with exact ties in every draw.
- All 20,000 draws were valid for every contrast (0 undefined), and the lower tail count was 0 for every contrast.
- Family of 10 contrasts: Bonferroni two-sided percentile intervals and Holm p-values.
- p-values sit at the bootstrap resolution floor: raw 1.0e-4, Holm 1.0e-3.
- Every leave-one-split-out Δ is ≥ +0.14, and every per-split Δ is positive (smallest +0.115, CBDebug split 3).
- The **registered T4B result is preserved unchanged and separate**: T4 − CBDebug Δ 0.1927, 95 % [0.1467, 0.2390], 10,000 draws, family 2. The 20,000-draw recomputation here agrees: [0.1467, 0.2398].

## 5. Interpretation
- **Published reference values** (not reproduced here): DISC 0.551 (paper), ERM 0.364 (paper), CPT 0.649 (paper, trap set 5 only).
- Our DISC reproduction did not reach the published DISC value, so the intersection comparison shows **no superiority over DISC's published 0.551**. It compares T4 with our reproduction of DISC's released code only.
- **Our implementations:** the PCBM family uses our BioMedCLIP implementation of Yuksekgonul et al. CBDebug, DISC and ERM are our runs of the released code. Their absolute values (0.40–0.55) sit near or below chance on these reversed-correlation trap sets.
- **Direct paired comparisons:** on identical test images, T4's mean AUROC is higher than every comparator. The smallest gap is against removal + reweight: +0.146 on the full sets, +0.158 on the intersection. Every Bonferroni-adjusted interval excludes 0.
- **Exploratory status:** these are post hoc analyses of datasets that informed earlier development. They support the manuscript as matched comparisons, not as confirmatory or external evidence.

## 6. CPT / CGR feasibility (Priority 4; read-only review of public GitHub, nothing downloaded beyond 5 source text files to scratch)
- **No code in the CPT repo:** github.com/VietHoang1512/CPT holds only a README pointing to "the unformatted private codebase" CGR. Neither repo has a release, a checkpoint, a prediction file or a licence (no licence = no reuse grant).
- **CGR's `ISICDataset` (dataset/datasets.py):**
  - hard-codes `GROUP = 5` (comment: "following DISC isic.sh"), with `id_val=True`, `train_test_split(range(len(test5)), test_size=0.8, random_state=0)`;
  - test = `iloc[idx_test]` (618), validation = `iloc[idx_val]` (154), train = the full train5 CSV, confounder 'hair'.
- **Split match:** CGR's test set **is exactly our split-5 test set** (CBDebug pipeline: same function, same seed, same row assignment). Unlike DISC's loader, CGR labels the partitions correctly. CPT's published 0.649 therefore refers to **trap set 5 only**, not a 5-set mean.
- **Reproduction cost:** a faithful five-split reproduction needs:
  - an ImageNet-21k ViT-B/16 download;
  - EPO prompt tuning for 50 epochs, batch 16, per set and seed;
  - one final run at a single seed (1215) after a grid in isic.sh.
  - Estimate on this V100: 10–20 min per run, so about 1.5–5 GPU-h for 5 sets × 1–3 seeds, or about US$0.30–0.95. Plus grid tuning if the CGR hyperparameters are not taken as fixed.
- **Verdict:** a five-split reproduction does not fit the remaining budget (about US$0.25 usable). It would also need new downloads and a licence decision. Feasibility only; nothing trained or downloaded.

## Limitations
- Post hoc and exploratory, on reused datasets.
- One deterministic T4 run per split versus three seeds for the concept models, and one run for DISC / ERM.
- Intervals condition on the fixed trap sets and fitted models.
- The DISC reproduction failed its published-value gate.
- The intersection drops each pipeline's 154 test images that are the other pipeline's validation images.
