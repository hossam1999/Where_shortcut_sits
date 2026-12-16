# v15 — DermFM-Zero-Open full frame (F) + lesion crop (Z) on top of G+L, with a peripheral-blur pairing penalty (registration)

Registered 2026-12-16 (UTC time in the commit; A72 amendment 12). It follows the author's brief "V15 | Give DermFM-Zero-Open the
full frame and a lesion crop" and its prototype `V15_Prototype.zip` (sha256 `f23a9315…1733`; `v15.py` `11c3a70c…48cb`,
`test_v15.py` `0ee8f295…ec0`). The prototype is copied unchanged as `scripts/replication/v15/v15core.py`. The author's standing
instruction is to keep trying. v14 is the current winner under the thesis rule.

## 0. Disclosure

- **Adaptive.** v15 was designed after these test results were seen:
  - v13: every arm, including G+L tuned at HAM 1,386 / PAD 379;
  - v14 (thesis rule met; primary vs Open not met);
  - the Open reference;
  - v8 to v11.
- Not seen: any v10 or v12 test score.
- Any test result is adaptive benchmark evidence. A confirmatory claim needs an untouched cohort.
- **PAD patient-disjoint check:** held by the author until other attempts are exhausted. The development folds in §4 use only PAD's
  original training rows and do not consume that assessment.

## 1. Blocks (no new encoder, no metadata, no reference bank, no prediction averaging; v13 R and v14 retrieval removed)

| Block | Construction | Dim |
|---|---|---:|
| G | v13 official Open centre crop (cached; re-encoded on 64 training images: max \|Δ\| = 0) | 1,024 |
| L | v13 E7 local block (PanDerm-L and DermLIP PanDerm-B, masked + ring) | 7,168 |
| F | Open pre-head on the complete image, long edge 400 | 1,024 |
| Z | Open pre-head on an unmasked lesion-centred square crop (side 1.5 × the longer bbox side, shifted inside the frame), long edge 224 | 1,024 |

- **Geometry** (`v15core.make_views`): the short side is rounded to the nearest multiple of 16, with no centre crop. PAD 400 × 400 stays
  400 × 400 (625 tokens); HAM 600 × 450 becomes 400 × 304.
- **Invalid masks:** empty, full or fallback masks give a whole-image Z and no perturbation.
- **Masks:** PAD uses v13's E7 U-Net masks; HAM uses its manual masks. Both are extra resources compared with Open.
- **Training pairs (training rows only):** the ROI plus a halo of r = max(1, 0.02 × the shorter side) is preserved, and the
  surroundings are blurred with σ = r/2, blended over a further r. Fb and Zb use identical geometry. There is no re-segmentation and
  no test perturbation.
- **Pinned encoder and loader:** the same encoder, weights (sha256 83f498e3…) and loader as v13.
- **Extractor checks** (`v15feat.py`):
  - Expected token counts per grid, finite values, and repeatability (max |Δ| 7e-7 in the smoke test).
  - Only pooled vectors are cached.
  - Diagnostics: realised crops, edge-touching lesions, lesion area retained by the G centre crop, the identical-pair fraction, and
    the perturbation size.

## 2. Probe

- **Normalisation:** v11 BlockProbe. Each clean training block is standardised (population SD, floor 1e-6), and the same statistics
  are applied to the paired blocks. Each block is then L2-normalised per image.
- **Features:** x = [G, L, γF/√2, γZ/√2]. The paired row xb replaces F and Z with Fb and Zb.
- **Objective:** Σ CE + ‖W‖²/(2C) + (1/(2K)) Σ ‖H[(xb − x)W]‖². H centres across classes. Unweighted softmax with an unpenalised
  intercept.
  - This is BlockProbe's paired term with strength 1 and one pair, checked to be the same formula.
  - L-BFGS-B, float64, on the GPU.
- **Search:** L weight 1 (G+L's frozen value); γ ∈ {0.5, 1.0}, C ∈ {1, 10} per task.
  - Rank by validation accuracy, then lower NLL, then smaller γ, then smaller C.
  - Every candidate row is kept, and only clean features are used for inference.

## 3. Development pilot (no test inference) and stop rule (thresholds fixed now; not changed after viewing the pilot)

1. **PAD validation (344).** The base is the exact frozen v13 G+L (α 1, C 1); its count must verify as 275 / 344.
   - Pass needs the selected v15 at **≥ 279 / 344** correct and macro-F1 no more than 0.01 below the base.
2. **PAD training-only 3-fold check** (only after step 1 passes).
   - `StratifiedGroupKFold(3, shuffle=True, random_state=15)` over PAD's original training rows, grouped by verified patient.
   - On each fold, refit selected v15, G+L (α 1, C 1) and v15 without the penalty, with fresh statistics.
   - Pass needs pooled out-of-fold accuracy of v15 > G+L and a positive difference in ≥ 2 of the 3 folds. Unpenalised accuracy and
     log loss are reported.
3. **HAM validation (500)** (only after the PAD steps pass). The base is the frozen v13 G+L (α 1, C 10); its count must verify as
   467 / 500.
   - Pass needs ≥ 465 / 500 and macro-F1 within 0.01 of the base, or better.
4. **If any screen fails:** the development failure is recorded, nothing is test-scored, and no control replaces the primary.

## 4. If the pilot passes (registered now; a frozen file is pushed before any test pass)

- **Primary.** v15 vs the reproduced DermFM-Zero-Open probe on HAM (1,503) and PAD (461).
  - Holm over 2; a positive accuracy difference and Holm p < 0.05 are required on both.
  - Paired bootstrap: 10,000 shared draws, seed 20261215, HAM lesion and PAD patient clusters.
- **Thesis rule (own family):** v15 vs both DermLIP probes on both datasets, Holm over 4.
- **Attribution (own family, Holm over 4):** v15 vs G+L tuned, and v15 vs the matched clean-only model (same γ, C, no penalty), on
  each dataset.
- **Descriptive controls:**
  - a separately validation-tuned clean-only model;
  - G+L+F and G+L+Z;
  - G+L + F224 (complete frame at long edge 224) + Z without the penalty.
- **Not run (scope):** the generic whole-image blur control.
- **Reported:** CIs, discordant counts, raw and corrected p, per-class recall, macro-F1, calibration and cost.
- **Location / PAD grouped assessment / overlap sensitivity:** only after success and under the author's conditions.

## 5. Budget

PAD extraction takes about 8 minutes of GPU time; HAM about 4× that. The pilot is 4 fits per task plus 9 fits for the PAD folds.
The cumulative cap is US$20 (about US$5.3 spent at registration).
