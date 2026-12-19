# X1-P6 cross-encoder generalisation — feasibility, cached-feature inventory, runtime and cost (2026-12-19 09:25 UTC, before any P6 extraction, fit or score)

Author request of 2026-12-19, about 09:20 UTC. Exploratory ("x"). Running X1 stages are not interrupted, and no frozen registration is
changed. The design will be frozen as AMENDMENT_X1 Addendum B before any P6 extraction or fit.

## Audit: what exists

- **Triplet / A8 evaluations already done** (not repeated):
  - PanDerm-L W blocks: T0–T4 on PAD, BCN, HAM and CBDebug (am. 17 A8 / A8-P3);
  - DermLIP PanDerm-B: triplet ± A8 penalty on PAD only (am. 17 P4.3, `p4_results.csv`);
  - P4.3-BCN (DermLIP on BCN): registered but deferred (render storage / cost).
- **Cached features of other encoders for the location renders:** none usable for triplets.
  - `p27_padufes/{lp,v7l}.npy` and `loc_{lp,v7l}_{inside,outside}.npy` are PanDerm features (linear-probe CLS and masked ‖ ring), for the
    1,073 disc-present images only.
  - The DermLIP PanDerm-B PAD extension renders (`padx/feat_DermLIP_PanDerm-B_*`) are DermLIP. Every new encoder needs extraction.
- **Encoder weights on this machine** (no download needed):

  | requested | available here | family | use |
  |---|---|---|---|
  | DINOv2 ViT-B/14 | **ViT-L/14 only** (`torch_hub/checkpoints/dinov2_vitl14_pretrain.pth`) | self-supervised natural-image ViT | ViT-L/14 in place of B/14 (same family; B/14 would need a download) |
  | ConvNeXt | **not cached** | CNN | ResNet-34 ImageNet (`smp-hub/resnet34.imagenet`) as the local CNN family; ConvNeXt would need a download |
  | DermFM-Zero-Open | `redlessone/DermFM-Zero` (open_clip weights in the HF cache) | dermatology vision-language | as requested |
  | DermLIP PanDerm-B on BCN | `redlessone/DermLIP_PanDerm-base-w-PubMed-256` | dermatology vision-language | as requested (the deferred P4.3-BCN cell, now exploratory) |

## Design (to be frozen in Addendum B)

- **Features.** Each frozen encoder gives a global embedding: the 8-view D4 mean, as `pdfeat`. Views:
  - clean, registered inside disc and registered outside disc, for every image of the PAD E5 cohort (BCN: the 12,131 feasible images);
  - lesion-masked views of the same three (for the masking arms).
  Renders are on the fly, P27 / LOC geometry, checked bitwise against the registered renders. Placements, cohorts, splits, presence
  vectors, groups and validation sets are the am. 17 ones.
- **Arms.**
  - C0 (clean only), T0, C2 (balanced single view), T1, T2, T3, T4: the A8 PairHead, a single feature block, the same grids,
    selection rule, per-original weights, C/3 convention and threshold 0.5.
  - Masking (masked-view probe) and masking + within-class LEACE (as A1 / A7 on one block; grid C, as registered for A7).
  - Heads are trained independently per encoder; the same development selection across encoders.
- **Report.**
  - clean, inside, outside and worst reversed AUROC; BACC, sensitivity, specificity; shifts and flips;
  - T1 − T0, T1 − C2, T3 − T1, T4 − T2 (worst position);
  - encoder × method interactions: the contrast difference between encoders, with shared draws within a dataset;
  - paired grouped bootstrap, 10,000 draws, seed 20261215, PAD patients / BCN lesions within split.
  - One summary table and one figure.

## Runtime and cost

| item | GPU | CPU |
|---|---|---|
| PAD, per encoder (≈ 5.5k renders × (global + masked) × 8 views) | 10–15 min | ≈ 10 min (≈ 60 fits, 1 split) |
| PAD, three encoders (DINOv2-L, DermFM-Zero, ResNet-34) | ≈ 40 min | ≈ 30 min |
| BCN, one encoder (DermLIP PanDerm-B, global only; triplets need 3 × 12,131 renders) | ≈ 45 min | ≈ 1.5 h (5 splits) |
| BCN, a second encoder (DINOv2-L), if affordable | ≈ 1 h | ≈ 1.5 h |

- **Timing.** The GPU queue is A10 (running, until about 12:40) → A9 (≈ 1.3 h) → A11 (≈ 2 h) → P6, so P6 on the GPU starts about 16:00.
  CPU fitting overlaps with the GPU work.
- **Added cost.** P6 adds about 2.5–3.5 h of wall time beyond the X1 plan, ≈ US$0.5–0.7.
- **Cumulative.** Spend at 09:20 is US$17.12. Projected X1 incl. P6 is ≈ US$20.6–21.4, plus the US$1 reserve → ≤ US$22.4 against the US$25
  ceiling. Every stage re-checks the gate.
- **Default without further instruction:** local weights only (DINOv2 ViT-L/14, DermFM-Zero, ResNet-34, DermLIP PanDerm-B), PAD for the
  three new encoders, then BCN for DermLIP PanDerm-B, then BCN for DINOv2-L if the gate allows.
  - DINOv2 ViT-B/14 and ConvNeXt weights need a download, which needs the author's explicit permission.

## Correction (appended 2026-12-19 ~09:45 UTC, before any P6 extraction, fit or score)

The inventory above was incomplete. Usable cached features do exist:
- DermFM-Zero for BCN clean (12,413) and both registered disc renders (12,131 each) (`final/a3/dfz_bcn*.npz`);
- DermFM-Zero PAD clean (`v17/pad.npz`). Its pixel source is DermFM-Zero's own PAD release, so it is not reused; PAD is re-extracted
  from the registered PNGs;
- DermLIP v8 features for BCN clean (whole / masked) and 7,257 of the disc renders;
- DINOv2-L for BCN clean (whole / masked).

What this changes:
- BCN DermLIP and DermFM-Zero need little or no extraction.
- DINOv2-L BCN needs the disc renders: about 48,500 image-views at about 0.17 s each, ≈ 2.3 h of GPU time.
- The frozen design is AMENDMENT_X1 Addendum B.
- Revised cost: P6 ≈ 4.5 h of wall time overlapping the X1 queue, ≈ US$0.8–1.0. Projected X1 total incl. P6 and B4 (≤ 2 h) is
  ≈ US$21–22.5 plus the US$1 reserve, ≤ US$25.
