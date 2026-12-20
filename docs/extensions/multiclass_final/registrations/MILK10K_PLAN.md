# MILK10k with T4-9: plan (draft; private; not yet frozen; nothing downloaded or run)

- **Drafted:** 2026-12-20, about 15:00 UTC, at Hossam's request ("Plan it").
- **Account:** Hossam has an ISIC account. Hossam uploads; the agent never logs in or submits.

## Goal

One leaderboard entry on the MILK10k benchmark (ISIC Challenge, "open"):
- **Metric:** macro F1 / Dice over 11 classes, with each class binarized at ≥ 0.5.
- **Test:** 479 lesions with hidden labels.
- **Submission:** a CSV with columns lesion, AKIEC, BCC, BEN_OTH, BKL, DF, INF, MAL_OTH, MEL, NV, SCCKA, VASC.

## Steps (each gated: spend + forecast + max(1, 15 %) ≤ 25)

0. **Approvals (Hossam).**
   - Download the training input, metadata, supplement and ground truth (about 317 MB) and the test input and metadata (about 30 MB) to
     `<WORKSPACE>/data/external/milk10k`.
   - Confirm that CC-BY-NC research use on this rented host is acceptable.
1. **Inventory, read-only.**
   - Counts: 5,240 training lesions and 10,480 images; 479 test lesions and 958 images.
   - Pairing: exactly one clinical and one dermoscopic image per lesion.
   - Class counts, metadata columns, and the MONET concept columns.
   - Exact and pHash near-duplicates across training and test. Any found are reported only; test rows are never dropped.
   - Known HAM10000 overlap: disclosed, not used.
2. **Masks, placement, renders.**
   - Masks: the shared lesion U-Net (`unet_resnet34_384.pt`), applied to both modalities. PAD clinical images already used it (P27).
   - Disc placement: the P26 / P27 rule (D224 = 27 px, `find_best_placements_for_mask`, feasibility as registered).
   - Renders: P27.render, training images only, with the existing render audit.
3. **Features.** PanDerm-L W blocks through the existing pdfeat code path (8-view mean):
   - clean: all 11,438 images;
   - inside and outside renders: feasible training images only.
4. **Register and freeze** (before any fit). Design below; no alternatives.
5. **Development.** Six settings × 5 lesion-grouped folds; CPU, two workers.
6. **Final fit.** Refit on all training lesions with the selected setting, then seal its sha256.
7. **Predict.** Score the 479 test lesions once and write the CSV. Validate it: 479 rows, 11 columns, values in [0, 1].
8. **Hossam uploads** the CSV. The returned score is recorded exactly as reported.

## Design to register (T4-9 → T4-11, unchanged method)

- **Unit of training:** the image.
  - Each image is an "original": a clean / inside / outside triplet if feasible, otherwise a clean singleton.
  - Modality is not an input.
- **Unit of prediction:** the lesion, as the mean of its two images' softmax probabilities.
- **Head:** adapters.develop-style T4 head with 11 logits.
  - Within-class LEACE.
  - Per-block standardization and unit norms; L2 penalty; consistency penalty (as in bench.objective).
  - Grid C ∈ {0.3, 3, 30} × λ ∈ {0.01, 0.1}.
- **Erasure flags** (existing eligibility rule; every class needs ≥ 3 with and ≥ 3 without):
  - synthetic disc presence;
  - MONET artifact concepts only (hair; gel / water drop; skin markings / pen ink), each binarized at ≥ 0.5.
  - Clinical concepts are never erased: ulceration, erythema, vessels, pigmentation.
- **Validation:** 5-fold StratifiedGroupKFold on training lesions (shuffle, random state 0). Both images of a lesion share a fold.
  - Selection: mean fold macro F1 under the official ≥ 0.5 rule with the registered encoding.
  - Ties go to the smaller λ, then the smaller C.
- **Submission encoding (fixed in advance):** q = p, except that the argmax class gets max(p_max, 0.5) and every other class gets
  min(p_c, 0.499). This guarantees exactly one positive per lesion and keeps the ranking within each class.
- **Not used:** metadata (age, sex, site, skin tone), test-time tuning, ensembles, threshold search, external data beyond frozen
  PanDerm-L.
- **Reported alongside:**
  - cross-validated macro F1 with a lesion bootstrap 95 % interval (10,000 draws);
  - per-class F1;
  - the single leaderboard value. The leaderboard gives no interval.

## Estimate

| step | time |
|---|---|
| Engineering and tests | 1.0 h |
| Download and inventory | 0.2 h |
| Masks, placement and renders | 0.5 h |
| Features (about 32k images on the V100) | 0.7–1.0 h |
| Development (5 folds × 6 settings, two workers) | 0.7–1.0 h |
| Final fit, prediction, CSV | 0.3 h |
| Report | 0.3 h |
| **Total** | **3.7–4.6 h, about US$0.70–0.85** |

- If it starts right after Priority 1 (spend about US$22.85), the expected finish is about US$23.6–23.7. The US$1 reserve stays intact.
- Waiting time between steps also costs US$0.19 / h.

## Caveats

- PanDerm pretraining may include ISIC / HAM images.
- About 985 MILK10k lesions match HAM10000.
- The leaderboard value is a single number; there is no paired comparison with other entries.
- A frozen linear head, image-only, is expected to score below the top entries (0.716). The aim is a placed number, not a win.
- Submission limits, external-data rules and the deadline were not found on the pages read.
