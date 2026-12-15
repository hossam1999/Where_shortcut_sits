# Pre-registration: v8 — a new method built to beat PanDerm's probe and DermLIP, developed on validation only

Registered 2026-12-15, author's decision, **before any HAM10000 (E6) or DermLIP-split (E7) score of any of our arms exists**
(checked on the branch at commit `aecc108`: no `e6_*` / `e7_*` result). Amendment **A72** in `docs/PREREGISTRATION_REPLICATION.md`
points here. P1 (A71) continues unchanged for E2, E5, E8, E9; the E6 / E7 runs of our arms are **held** until v8 is frozen, then
scored together with v8 (the competitors' gate runs may proceed).

## Goal

A method that beats, on held-out data never used for any design choice:
1. PanDerm's linear probe on HAM10000 (target W-F1 0.8252, *Nature Medicine* 2025, Suppl. Data Table 3), and
2. DermLIP's linear probes (ICCV 2025, Derm1M Table 3: HAM 0.852 / 0.881, PAD 0.761 / 0.740 accuracy) on their splits.

What P1 has shown (development knowledge, used openly): two lesion views help (R4 − R1 +0.039 W-F1); the class-balanced head costs
W-F1 (R1 − R0 −0.030); erasure is neutral on natural data; within-class beats global erasure.

## Development (BCN20000 only; validation folds only)

Data: the five lesion-disjoint BCN20000 re-splits of P1 (`lesion_split.py`). **Only the training and validation folds are used to
choose anything; the BCN test folds are not read during development.** Each configuration is fitted on each re-split's training
fold and scored on its validation fold; the selection score is the mean validation **W-F1** over the five re-splits (PanDerm's
headline metric). Ties within 0.002: the simpler configuration (fewer encoders, linear head, fewer views).

Search space (at most 60 configurations; every one logged with its validation scores in `results/v8/dev_log.csv`):
- **Views (PanDerm-Large, v7 pooling):** two views [masked ‖ ring_zoom] (v7); + whole image (three views); + a wider zoom
  (margin 50 %).
- **Encoders:** PanDerm-Large alone; PanDerm-Large ⊕ DermLIP PanDerm-B image encoder (same views); ⊕ DINOv2-L/14 (same views).
- **Head:** logistic regression, unweighted or with logit adjustment τ ∈ {0, 0.5, 1} (Menon et al., ICLR 2021) applied after
  fitting; C from `armv3.CS`; or a one-hidden-layer MLP (width 512, dropout 0.2, early stopping on the validation fold).
- **Eraser:** none or within-class LEACE on the eligible flags (as v7L).

The chosen configuration is frozen as **v8** (code + `results/v8/frozen.json` with its commit hash) and pushed **before** any
confirmation score.

**v8-aug (robustness variant, fixed now, not selected):** v8 plus label-free overlay augmentation: one extra training copy of
every training image with one procedural overlay from the U-MtE overlay library (lines, blobs, ruler, text; **never a disc**)
pasted inside the lesion at a random position, independent of the label; features of the copies are added to the head's training
set with the original label. Reported on the location tests (E2-style BCN folds, E3 CBDebug, E5 PAD) beside v8.

## Confirmation (each test set scored once, after v8 is frozen)

| Test | Comparator (refitted with its own code) | Primary metric | Verdict rule |
|---|---|---|---|
| T1 HAM10000, PanDerm's released split (`HAM_clean.csv`) | PanDerm-Large linear probe (E6 gate run) | W-F1 | **beaten** if the 95 % interval of v8 − probe lies above 0 (lesion-level bootstrap, 10,000) **and** the gate passed |
| T2 HAM10000, DermLIP's split (DermFM-Zero LP `meta.csv`) | DermLIP ViT-B16 and PanDerm-B probes (E7 gate runs) | accuracy | beaten per model if Holm-adjusted interval above 0 and that gate passed |
| T3 PAD-UFES-20, DermLIP's split | the same two DermLIP probes | accuracy | as T2 |
| T4 HAM10000, five lesion-disjoint re-splits (E6) | PanDerm probe refitted | W-F1 | reported (lesion-level intervals), no verdict |
| T5 BCN20000 lesion-disjoint test folds | R0 (E1) | W-F1 | reported only: these test folds were already scored for other arms in E1 |

Holm over all "beaten" tests in T1–T3. Each is also run for R0, R5 and R7 (E6 / E7 as registered in A71), scored at the same time.
A comparison whose gate failed is descriptive. Locations tests for v8 and v8-aug as in E2 / E3 / E5, descriptive.

## Budget and conduct

The P1 machine; cap for P1 + v8 together **US$20**. No change after a confirmation score exists; deviations are dated lines in
A72 stating whether any confirmation score had been seen.
