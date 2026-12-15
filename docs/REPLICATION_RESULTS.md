# Replication results: audit of fourteen published mitigation papers (P1–P11, P16, P23, P26), calibrated re-implementations (P6c, P9c), phase 5, and the final arm (v7L, P27)

Status: **final** (2026-12-15). Every number traces to a file under `results/replication/`. Rules:
`docs/PREREGISTRATION_REPLICATION.md` (amendments A1–A70) and `docs/PREREGISTRATION_PHASE5.md`. Phase-0 checks, deviations and
engineering notes: `docs/REPLICATION_STATUS.md`. Screens of candidate papers: `docs/CANDIDATE_SCREEN.md`. The manuscript
(`manuscript_bmc/`) reports these results; where a claim there carries an asterisk, the author's statement governs.

## Final summary (2026-12-15)

**Tiers.** **Tier 1** = the paper's best method was reproduced (gate passed), so "beaten / not beaten" verdicts apply
(higher mean, 95 % CI of the paired difference above 0, Holm-adjusted p < 0.05, plus any secondary condition registered for that
paper). **Tier 2** = not reproduced: descriptive comparisons against **our run of their official code** (or our calibrated
re-implementation) under identical conditions; no claim against the published number. **Confirmatory** = our test design, their
methods run by us under one pre-registered rule (phase 5) or a dataset unseen during development (P27).
**Tolerance:** widened from 0.03 to 0.05 for every paper on 2026-11-20, **after the first gate results were known** (A38);
unrounded gaps at both tolerances: `results/replication/GATES_TOLERANCE.md`.
**Asterisk (\*)** = a claim that needs the author's accompanying statement in the manuscript (a metric variant, a
post-hoc choice, or an adaptively developed arm); this file does not replace that statement.

**Counts.** Reproduced: 6 (EPVT, RR-ClArC 2024, DCSM; CBDebug\*, Pewton et al.\*, PanDerm\*). Preliminary: 1 (Viviano et al.,
one seed). Not reproduced: 7 (RR-ClArC 2025, ISNet, Saab et al., R2R, DISC, PLDG, SilverLining; PLDG and SilverLining also as
calibrated re-implementations from their papers).

| paper (artifact) | reproduced? (gap; tolerance 0.05) | tier | our registered variants vs their method | final arm (v7L) | verdict / reading |
|---|---|---|---|---|---|
| P1 Viviano, ICLR 2021 (hospital / view; tube in the location test) | gate passed on kept runs; 1 seed (A14) | preliminary + formal location test | arm b: cardiomegaly +0.040, RSNA +0.059; location: arms a / b gain inside +0.195 / +0.204 (CIs reach −0.006) | — | no verdict on the original tests; location: masking's effect supported, gain not significant |
| P2 Pahde, ML 2025 (inserted microscope) | **no** (0.524 vs 0.76) | 2 | arm a′ 0.667 vs 0.524 | — | descriptive |
| P3 Bassi, Nat. Commun. 2024 (class marks) | **no** (0.223 / 0.260 vs 0.773) | 2 | marks moved inside the lungs: ISNet relies on them (0.998 / 0.167 / 0.000) | — | descriptive |
| P4 Saab, MLHC 2022 (ISIC 2018 trap sets) | **no** (Seg-ERM 0.647 vs 0.727) | 2 | arm b 0.670 vs 0.647 (+0.023, n.s.) | — | descriptive: no significant difference |
| P5 R2R, MICCAI 2023 | **no** (released checkpoints) | — | not compared | — | — |
| **P6 Yan, MICCAI 2023 (EPVT; ISIC 2019 trap sets)** | **yes** (bias 1 gap 0.0497; bias 0.9 0.017) | **1** | **arm b +0.086 (bias 1) / +0.031 (bias 0.9)**, Holm p 0.0008 | 0.780 / 0.818 vs 0.696 / 0.775\*; location 0.725 / 0.577 vs 0.422 / 0.367\* | **beaten** (variants); final arm beaten\* |
| P6b Yan, IEEE TMI 2025 (PLDG; same trap sets) | **no** (0.595 ± 0.026 vs 0.714; A56 checklist clean); A58 recovered protocol stopped after 2 of 5 seeds (A61; 0.571) | 2 | a 0.755, b 0.782, c 0.625, d 0.718 vs 0.595 (Holm over 4) | — | descriptive |
| P6c PLDG, calibrated re-implementation from the paper (A69) | **no** (0.593 vs 0.714) | 2 (formal vs P6c) | all four arms beat P6c | — | beaten\* (the calibrated version, not the published number) |
| P7 Dreyer, AAAI 2024 (RR-ClArC; invisible whole-image trigger) | **yes** (ResNet-18 0.713 vs 0.712; EffNet-B0 0.728 vs 0.756; VGG-16 0.531 vs 0.570) | 1 | arm a 0.709 vs 0.713 (ResNet-18) | loses (0.649 / 0.373 vs 0.713) | **not beaten** (the artifact has no location) |
| P8 Wu, ICML 2023 (DISC; ISIC 2018 trap sets) | **no** (DISC 0.489 vs 0.551; shared-cache bug, A37) | 2 | arm b 0.736 vs 0.489 | — | descriptive: all four arms above |
| P9 Unnikrishnan, WACV 2026 (SilverLining; PneumoniaMNIST letters / brightness) | **no** (best 3-seed means 0.276 / 0.706 / 0.001 vs 0.93 / 0.97 / 0.94; three configurations) | 2 | every arm above SilverLining's best configuration in every setting (e.g. U-MtE 0.990 / 0.979 / 0.986) | — | descriptive; location: masking 0.990 → 0.511 with the letters on the lungs |
| P9c SilverLining, calibrated re-implementation (A69) | **no** (not reached in any setting) | 2 | — | — | descriptive |
| **P11 Kina & Petersen, MICCAI 2026 MLMI (DCSM; CheXpert chest drain inside the lungs)** | **yes** (misaligned 0.885 vs 0.890) | **1** | best arm a 0.837 (−0.048 [−0.112, +0.013]); b 0.581, d 0.423 | 0.858 (−0.027 [−0.080, +0.019]; fairness 0.798 vs 0.824; A70) | **not beaten** (variants or final arm); lung masking 0.301 < ERM 0.387 |
| P16 Enouen & Galhotra, ICLR 2026 (CBDebug; ISIC trap sets) | yes\* (0.498 ± 0.110 vs 0.580 ± 0.116; within the paper's SD) | 1 | all four arms beat it on its own test | 0.715 vs 0.498\*; location 0.616\* / 0.511\* vs 0.348 / 0.367 | beaten\*; location inside not significant after Holm (0.145) |
| P23 Pewton, CMPB 2024 (dark corners; ISIC + Fitzpatrick17k) | yes\* (micro-AUC variant; 5 seeds vs single published runs) | 1 | DINOv2 variant and U-MtE beat it | AUROC 0.807 vs 0.700\*; location 0.777 / 0.693 vs 0.526 / 0.462\* | beaten\* |
| P26 Yan, Nat. Med. 2025 (PanDerm; BCN20000 9-class probe) | yes\* (W-F1 0.767, AUROC 0.956, BACC 0.647 inside the CIs; AUPR only with weighted averaging, 0.842 vs 0.846; their code gives 0.751) | 1 | variants: not beaten | W-F1 0.814 vs 0.767\*; lesion-disjoint split: 3 of 4 metrics better, W-F1 not significant; location 0.892 / 0.854 vs 0.520 / 0.377\* | final arm beaten\*; **released split leaks lesions (90.4 % of test images)** |
| P27 PAD-UFES-20 (PanDerm probe; dataset unseen in development) | — | confirmatory\* | — | W-F1 0.710 vs 0.683, AUROC 0.900 vs 0.900: no significant difference; location 0.832 / 0.828 vs 0.567 / 0.546\* | own test: no significant difference; location: beaten\* |
| **Phase 5 (thyroid TN3K calipers; Trap A inside the ROI)** | — | **confirmatory** | **DINOv2 + mask_cmc 0.716, arm d 0.690 vs ISNet 0.561, RR-ClArC 0.467** | DINOv2 adaptation 0.600 vs ISNet 0.561 (n.s.) | **beaten: 4 / 4 registered comparisons** |

**Caveats that travel with these labels.** P6's bias-1 pass is inside 0.05 by less than the ±0.005 digitisation uncertainty
and would not pass 0.03; P6 had no registered clean condition (arm b 0.02–0.04 AUROC below EPVT on `test_bias_0_1`). P8: the
published numbers may carry DISC's shared-cache bug (A37); P6: the released EPVT mixup pairing differs from the paper (A36).
P11: 50-image test sets per group, so only large differences can be significant. v7L was developed adaptively on PanDerm,
CBDebug and earlier test results (9 arms over 8 rounds; Bonferroni over 9); Pewton, EPVT, PAD-UFES-20 and DCSM are
out-of-sample for it. With the competitors' own (weaker) encoders, v7L's inside-the-lesion robustness held only for BioMedCLIP
(`docs/V7L_ENCODER_FOLLOWUP.md`). Several heads chose a C at the edge of their registered grid (reported per section).
Screens P12–P12e (A63–A67) found no further eligible target; P12c (pattern-CAV) was withdrawn before any number.

## Arm v7L summary (branch `claude/arm-v3`, 2026-12-10)
v7L = frozen encoder, [lesion-masked full frame ‖ ring zoom around the lesion box], last-4-block CLS + mean patch token, 8-way
flip/rotation averaging, within-class LEACE erasure of the training artifact flags, class-balanced logistic regression (C on
validation). Recipe frozen on PanDerm validation data (`scripts/replication/arm_v3/armv7l.py`; tests `tests/test_arm_v7l.py`).
Location test = the thesis disc (12 % of width) outside / inside the lesion, correlated in training, reversed at test.

**Main arm (PanDerm-Large encoder) vs each paper's method** — per-paper sections below give CIs and files:
| paper | own test | location: disc outside | location: disc inside |
|---|---|---|---|
| P26 PanDerm (BCN20000) | their split: all 4 metrics better (W-F1 0.814 vs 0.767), above every paper CI; lesion-disjoint: BACC / AUROC / AUPR better, W-F1 no significant difference | 0.892 vs 0.520, beaten | 0.854 vs 0.377, beaten |
| P16 CBDebug | 0.715 vs 0.498, beaten | 0.616 vs 0.348, beaten | 0.511 vs 0.367 (raw p 0.036, Holm 0.145) |
| P23 Pewton | AUROC 0.807 vs 0.700, accuracy and macro-F1 also, all and large DCA, beaten | 0.777 vs 0.526, beaten | 0.693 vs 0.462, beaten |
| P6 EPVT | bias 1 0.780 vs 0.696, bias 0.9 0.818 vs 0.775, beaten | 0.725 vs 0.422, beaten | 0.577 vs 0.367, beaten |
| P27 PAD-UFES-20 (confirmatory, registered before download) | no significant difference (W-F1 0.710 vs 0.683, AUROC 0.900 vs 0.900), no metric worse | 0.832 vs 0.567, beaten | 0.828 vs 0.546, beaten |

**Comparator-encoder follow-up** (`docs/V7L_ENCODER_FOLLOWUP.md`; v7L on each competitor's own frozen encoder): own tests beaten for
CBDebug (BioMedCLIP 0.721 vs 0.498), Pewton (InceptionResNetV2 0.756 vs 0.700) and EPVT (ViT-B/16 0.756 / 0.815 vs 0.697 / 0.779);
disc outside beaten for all three; **disc inside beaten only with BioMedCLIP on CBDebug (0.554 vs 0.367, Holm 0.048)** — Pewton
0.437 vs 0.462 and EPVT 0.443 vs 0.367 are not. Phase 5 TN3K (thyroid, non-skin): DINOv2 adaptation inside 0.600 vs ISNet 0.561,
outside 0.751 vs 0.673, neither significant after Holm. P7 RR-ClArC (invisible whole-image trigger, not localised): v7L loses on
attacked accuracy (ResNet-18 0.649, PanDerm 0.373 vs 0.713).

**Reading.** With the PanDerm encoder v7L beats every skin competitor on its own test except PAD-UFES-20 (no significant difference) and resists the disc
outside the lesion everywhere and inside the lesion on 4 of 5 skin benchmarks. The inside-the-lesion robustness depends on the encoder:
with the competitors' weaker encoders it holds only for BioMedCLIP. It does not help against a whole-image trigger (P7), which no ROI
method targets.

## How to read this report

| comparison | role | why |
|---|---|---|
| P2 head-to-head on its own biased test | **primary** | localized artifact (inserted "microscope" vignette) |
| P3 head-to-head on its own o.o.d. test | **primary** | localized artifact (corner marks) |
| P3 location test (marks moved inside the lungs, phase 4) | **primary; the strongest location result** | ISNet's own design assumes the mark lies outside the lungs |
| P1 location test (tube inside vs outside the lungs + heart ROI, phase 4) | **primary for P1** | it addresses the thesis question (where the shortcut sits) |
| P1 head-to-head on its original tests | **secondary**: *global shortcut (hospital / AP-PA view), not a localized artifact* | the signal is spread over the whole image, inside and outside the mask at once, so "inside vs outside the ROI" does not apply |

"Preliminary" tables (one seed of P1) carry no verdict. With one training seed (P2, P3, phase 4) the bootstrap resamples test
images only, so training-seed variance is not included and "beaten" means "beaten for this training run" (A3).

## P1 — Viviano et al., ICLR 2021 (secondary head-to-head; primary location test)

### Finding: P1's RSNA "Masked" test input depends on the label

In P1's RSNA pneumonia task, "Masked" multiplies each image by its pneumonia bounding boxes. Negatives have no box.

- **Code** (P1 at `32f7b7d`, TorchXRayVision 0.0.18 as pinned by P1):
  - `torchxrayvision/datasets.py`, `RSNA_Pneumonia_Dataset.get_mask_dict` (lines 492–515): every mask starts as
    `np.zeros([size, size])`, and only the boxes are set to 1.
  - `activmask/datasets/xray.py`, `JointXRayRSNADataset.__getitem__`: `seg = sample["pathology_masks"][0]` (line 650),
    then `img *= seg` when `mask_all` is set (lines 669–671).
  - The Masked config sets `mask_all` on the test split. Because of a YAML duplicate key it is set on the test split *only*;
    see `REPLICATION_STATUS.md`.
- **Statistic** (seed 1234 test split): 200 of the 676 test negatives were inspected, and **every one becomes the same
  constant image (pixel SD 0, value 0.0)**. Positives keep only their box contents (3,396 of 50,176 pixels on average).
  By the code above this holds for every negative.
- **Figure:** `figures/replication/p1_rsna_masked_test_masks.png` shows the masks applied (4 negatives: all zeros;
  4 positives: box masks). No X-ray pixels are committed; the masked X-ray examples stay under `$WTSS_DATA`.
- **Consequence** (A11): their RSNA Masked score (paper 0.56 ± 0.16) is reported as **label-dependent at test time** and is
  not a head-to-head target. The RSNA target is ActDiff (0.68 ± 0.05). Our arm a on RSNA uses label-free PSPNet lung ROIs.
  Cardiomegaly (circle mask, label-free) is unaffected.

### Reproduction (their code; 3 seeds: 1234, 3232, 3221)
*pending (gate after seed 1234; A8)*

### Head-to-head on P1's original tests (secondary: global shortcut (hospital / AP-PA view), not a localized artifact)
**Preliminary, 1 seed (1234), no verdict (A14).** Paired image-only bootstrap; training-seed variance not included. Full tables:
`results/replication/viviano/preliminary_xray_1234.md`, `preliminary_rsna_1234.md`; per-image test scores in
`results/replication/viviano/scores/`.

| task (target) | target AUROC | Standard | arm a | arm b | arm c (U-MtE) |
|---|---|---|---|---|---|
| cardiomegaly (Masked, A5) | 0.829 (paper 0.77 ± 0.09) | 0.627 (paper 0.70) | 0.866, Δ +0.037 [+0.031, +0.043] | 0.869, Δ +0.040 [+0.026, +0.054] | 0.593, Δ −0.236 [−0.256, −0.216] |
| RSNA pneumonia (ActDiff, A11) | 0.708 (paper 0.68 ± 0.05) | 0.186 (paper 0.20) | 0.610, Δ −0.099 [−0.132, −0.065] | 0.767, Δ +0.059 [+0.021, +0.098] | 0.378, Δ −0.330 [−0.375, −0.285] |

Notes:
- **Arm a on RSNA** (`a_mask_cmc_their_net`) is the registered arm a: mask_cmc on the ActDiff network's features of
  PSPNet-lung-masked images (A11 ROI, A12 network). Verified: the ActDiff network's final layer reproduces the saved logits of
  the feature pass to 5e-7, the Masked network's does not (1.7). The table's *diagnostic* row (`arma_lungs`) is the ActDiff
  network's own logits on those lung-masked images (0.689): lung masking alone barely changes ActDiff; it is not a method.
- **RSNA Masked** (0.759 in their definition, 0.840 as logit-difference AUROC) is label-dependent at test time (A11). The two
  definitions disagree because every negative gets the identical score, and ties are handled differently.
- **Clean (within-site / within-view) AUROC:** RSNA ActDiff 0.471 (below chance): its reversed-test AUROC comes mostly from the
  view, not the disease. Arm b keeps 0.763.
- U-MtE is designed for localized overlays inside the ROI and does not remove a global shortcut; it fails on both P1 tasks.

### Location test (primary for P1; phase 4; A15, A16; post-hoc sensitivity A17)

#### Formal result: 3 seeds (A43; machine 2, 2026-11-21) — **this is the registered P1 location result**
Seeds **1234** (machine 1, committed per-image scores; **different GPU and software build**; its results below were seen
before A43), **3232** and **3221** (machine 2: RTX 5070 Ti, torch 2.11 + cu128, scikit-learn 1.3.2 pinned for their code).
Before any training the rebuilt seed-1234 test split matched the committed files exactly (ids, order, labels, tube flags;
`results/replication/viviano/location_rebuild_check.md`). Their code and Standard config, their epoch-selection rule; Masked =
the Standard model with P1's circle mask (A5); arms a–d as registered (arm d via A20). Reversed-test AUROC as the 3-seed mean
± SD; gain and Δ = paired difference on the reversed test; crossover = gain outside − gain inside. **Crossed seed × image
bootstrap**, 10,000 replicates (one Poisson weight per test image, shared by seeds, methods and positions; seeds resampled).

| method | position | reversed (mean ± SD) | correlated | clean | gain over Standard [95% CI] | Δ vs Masked [95% CI] | crossover [95% CI] |
|---|---|---|---|---|---|---|---|
| Standard (theirs) | inside | 0.672 ± 0.187 | 0.933 | 0.885 | — | — | — |
| Standard (theirs) | outside | 0.913 ± 0.017 | 0.918 | 0.916 | — | — | — |
| Masked (theirs, A5) | inside | 0.615 ± 0.195 | 0.912 | 0.845 | −0.057 [−0.082, −0.039] | — | +0.040 [+0.018, +0.067] |
| Masked (theirs, A5) | outside | 0.896 ± 0.013 | 0.896 | 0.896 | −0.017 [−0.025, −0.010] | — | (same) |
| a: mask_cmc on their net | inside | 0.867 ± 0.010 | 0.899 | 0.889 | +0.195 [−0.006, +0.338] | +0.252 [+0.037, +0.384] | −0.195 [−0.324, −0.007] |
| a: mask_cmc on their net | outside | 0.913 ± 0.007 | 0.913 | 0.913 | +0.000 [−0.012, +0.013] | +0.017 [+0.009, +0.026] | (same) |
| b: DINOv2 + mask_cmc | inside | 0.876 ± 0.005 | 0.912 | 0.897 | +0.204 [−0.006, +0.359] | +0.261 [+0.038, +0.404] | −0.215 [−0.354, −0.015] |
| b: DINOv2 + mask_cmc | outside | 0.902 ± 0.002 | 0.902 | 0.902 | −0.011 [−0.025, +0.005] | +0.006 [−0.007, +0.020] | (same) |
| c: U-MtE | inside | 0.618 ± 0.021 | 0.963 | 0.890 | −0.054 [−0.257, +0.080] | +0.004 [−0.214, +0.131] | +0.055 [−0.068, +0.251] |
| c: U-MtE | outside | 0.915 ± 0.006 | 0.915 | 0.915 | +0.002 [−0.010, +0.014] | +0.019 [+0.009, +0.029] | (same) |
| d: EfficientNet-B0 + mask_cmc (A20) | inside | 0.754 ± 0.023 | 0.964 | 0.910 | +0.082 [−0.129, +0.218] | +0.139 [−0.086, +0.269] | −0.072 [−0.194, +0.127] |
| d: EfficientNet-B0 + mask_cmc (A20) | outside | 0.924 ± 0.004 | 0.924 | 0.924 | +0.010 [−0.003, +0.026] | +0.027 [+0.016, +0.040] | (same) |

**Registered expectations (section 5), Holm over the 5 tests of phase 4.** The family is P1's five: P3's location test
ended descriptive (A9 check failed) and has no E-L test, so the earlier note "the family also contains the P3 location test"
no longer applies.

| expectation | Δ [95% CI] | p | p Holm | verdict |
|---|---|---|---|---|
| E-L1 Masked: crossover > 0, gain inside ≤ 0 or CI includes 0 | +0.040 [+0.018, +0.067]; gain inside −0.057 | 0.0001 | 0.0005 | **supported** (by the letter; see below) |
| E-L2 arm a: gain inside > 0 | +0.195 [−0.006, +0.338] | 0.074 | 0.276 | **not supported** |
| E-L2 arm b: gain inside > 0 | +0.204 [−0.006, +0.359] | 0.069 | 0.276 | **not supported** |
| E-L2 arm d (A20): gain inside > 0 | +0.082 [−0.129, +0.218] | 0.52 | 1.00 | **not supported** |
| E-L3 arm c (U-MtE): gain inside > 0 | −0.054 [−0.257, +0.080] | 0.61 | 1.00 | **not supported** |

No expectation is contradicted. **Tier: formal (3 seeds, crossed bootstrap, Holm).** Sources:
`results/replication/viviano/location_3seed.{md,csv}`, `location_3seed_expectations.csv`; per-image scores
`results/replication/viviano/scores/location_{inside,outside}[_<arm>]_{1234,3232,3221}.csv.gz`; arm d per seed
`results/replication/armd/p1_loc_{inside,outside}_s{3232,3221}.md`.

**Per seed, reversed-test AUROC** (Standard: correlated / reversed / clean; the epoch their rule kept):

| | seed 1234 | seed 3232 | seed 3221 |
|---|---|---|---|
| Standard inside | 0.943 / 0.514 / 0.866 (epoch 11) | 0.887 / **0.879** / 0.884 (**epoch 5**) | 0.971 / 0.624 / 0.903 (epoch 15) |
| Standard outside | 0.901 / 0.894 / 0.898 (epoch 8) | 0.930 / 0.923 / 0.927 (epoch 12) | 0.923 / 0.923 / 0.923 (epoch 9) |
| Masked inside | 0.469 | 0.836 | 0.540 |
| a inside | 0.856 | 0.871 | 0.874 |
| b inside | 0.877 | 0.870 | 0.880 |
| c inside | 0.598 | 0.618 | 0.640 |
| d inside | 0.735 | 0.746 | 0.780 |

**Reading.** (1) The arms' own inside AUROC is stable across seeds (a 0.856–0.874, b 0.870–0.880). What varies is the
Standard reference. **At seed 3232 their selection rule kept epoch 5** (the end of burn-in), before the inside marker was
learned: the kept Standard model has no inside shortcut (correlated 0.887 ≈ reversed 0.879), so the arms gain ≈ 0 there
(a −0.008, b −0.009), against +0.34 / +0.25 (a) and +0.36 / +0.26 (b) at seeds 1234 / 3221. With 3 seeds resampled, this
spread puts the lower CI bound of arms a and b just below 0 (−0.006), so E-L2 is not supported as registered. Their
paired advantage over Masked inside is significant before multiplicity correction (a +0.252 [+0.037, +0.384], b +0.261
[+0.038, +0.404]) but was not a registered test. (2) At the outside position the kept Standard model has no shortcut at any
seed (correlated ≈ reversed; as found for seed 1234), so E-L1's crossover is "supported by the letter": it reflects Masked
costing less outside than inside, not Masked removing an outside shortcut. (3) U-MtE (arm c) does not remove an inside
marker (reversed 0.62, correlated 0.96). Seed 1234's one-seed "supported" for E-L3 (+0.084, image-only CI) does not hold up: arm c gains
+0.016 at seed 3221 and −0.261 at seed 3232 (where Standard has no inside shortcut). (4) A17's epoch-100 sensitivity analysis was not repeated for
the new seeds (A43).

#### Seed 1234 alone (machine 1; A16, registered one-seed table, superseded by the 3-seed result above)
**Design.** P1's own pipeline (their code, Standard config, seed 1234) on P1's balanced cardiomegaly split. The artifact
is **a synthetic bar-shaped radio-opaque marker (43 x 6 px at 224 px; straight, bright, with a central stripe), not a
realistic tube**. It is drawn on the 224-px image after their intensity normalisation and before their resize to 128 px.
Real chest drains look different (long, thin, curved, faint; 9 examples, marker vs NEATX drains, were sent to the author
on 2026-11-18 and are not committed because they contain patient pixels); realism is covered elsewhere in the thesis
(real device traps on NIH / RANZCR; transplant of real artifacts). The marker sits either inside the lungs ∪ heart ROI
(PSPNet mask; 99.95% of its pixels inside; 98.6% inside P1's circle) or outside both the ROI and P1's circle (0% inside
either). The outside placements lie near the image edge: below the lungs + heart near the bottom edge in 47.5% of test
images, above the lungs near the top edge in 38.2% (both: median 9–10 px from that edge at 224 px), beside the ROI in
14.3% (`results/replication/viviano/location_outside_regions.csv`). **Limitation:** because "outside" must avoid P1's
central circle (and lungs ∪ heart), outside markers necessarily lie near the image border (median 8 px from the nearest
edge at 224 px; 99.7% within 25 px of an edge) and inside markers near the centre (median 55 px; 2.6% within 25 px), so
position relative to the ROI is partly confounded with centre vs edge (`results/replication/viviano/location_edge_distance.csv`);
the thesis's transplant experiment (the same real artifact moved across a lesion boundary) addresses location without
this confound.
Presence: 90% of positives / 10% of negatives in training; validation reversed (P1's design); tests on P1's test split:
correlated (90/10), reversed (10/90), clean (none). Masked = the same Standard model scored with P1's circle mask (A5).

**Registered result (primary).** One seed: paired image-only bootstrap, 10,000 replicates; training-seed variance is not
included (A3). Gain and Δ are on the reversed test; crossover = gain outside − gain inside.

| position | method | kept by circle | kept by lungs + heart | correlated | reversed | clean | reversed gain vs Standard [95% CI] | Δ vs Masked (reversed) [95% CI] | crossover [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| inside | Standard (theirs) | 0.986 | 1.000 | 0.943 | 0.514 | 0.866 | +0.000  | +0.045 [+0.035, +0.054] | — |
| inside | Masked (theirs, A5) | 0.986 | 1.000 | 0.935 | 0.469 | 0.837 | -0.045 [-0.054, -0.035] | — | +0.032 [+0.023, +0.041] |
| inside | a: mask_cmc on their net | 0.986 | 1.000 | 0.893 | 0.856 | 0.884 | +0.342 [+0.324, +0.360] | +0.387 [+0.369, +0.405] | -0.328 [-0.347, -0.310] |
| inside | b: DINOv2 + mask_cmc | 0.986 | 1.000 | 0.904 | 0.877 | 0.895 | +0.364 [+0.343, +0.384] | +0.408 [+0.387, +0.430] | -0.359 [-0.379, -0.338] |
| inside | c: U-MtE | 0.986 | 1.000 | 0.960 | 0.598 | 0.881 | +0.084 [+0.063, +0.105] | +0.129 [+0.107, +0.150] | -0.070 [-0.092, -0.049] |
| outside | Standard (theirs) | 0.000 | 0.000 | 0.901 | 0.894 | 0.898 | +0.000  | +0.013 [+0.006, +0.019] | — |
| outside | Masked (theirs, A5) | 0.000 | 0.000 | 0.881 | 0.881 | 0.881 | -0.013 [-0.019, -0.006] | — | +0.032 [+0.023, +0.041] |
| outside | a: mask_cmc on their net | 0.000 | 0.000 | 0.908 | 0.908 | 0.908 | +0.014 [+0.007, +0.021] | +0.027 [+0.021, +0.033] | -0.328 [-0.347, -0.310] |
| outside | b: DINOv2 + mask_cmc | 0.000 | 0.000 | 0.899 | 0.899 | 0.899 | +0.005 [-0.004, +0.015] | +0.018 [+0.007, +0.029] | -0.359 [-0.379, -0.338] |
| outside | c: U-MtE | 0.000 | 0.000 | 0.908 | 0.908 | 0.908 | +0.014 [+0.004, +0.023] | +0.026 [+0.015, +0.037] | -0.070 [-0.092, -0.049] |

Source: `results/replication/viviano/location_1234.{md,csv}`; per-image scores in `results/replication/viviano/scores/`.

**Why the outside Standard model shows no shortcut (checked; not a bug).** The marker reaches the network at the outside
position (about 109 changed pixels per image at 128 px, as inside; presence as registered). Their selection rule
(`training.py`: burn-in 5 epochs, then the lowest loss on P1's reversed validation split) kept epoch 11 inside, after the
marker was learned (epoch 5), but **epoch 8 outside, before the marker was learned (epoch 11)**; late outside epochs reach
only reversed-validation AUROC ≈ 0.70–0.75, so the outside marker is also learned less strongly. At the outside position
there is therefore no shortcut in the kept model for any method to remove, and the outside rows are near Standard for
every method. Masked, arm a and arms b and c score identically on the three outside tests because their masks remove the
whole marker.

**Seed 1234 alone, expectations before Holm (superseded by the 3-seed analysis above; kept as seen before A43):**
- E-L1 (Masked): crossover +0.032 [+0.023, +0.041] > 0 and gain inside −0.045 ≤ 0 → *supported by the letter*, but not
  for the reason the expectation states: the outside Standard model has no shortcut, so the crossover reflects Masked
  costing less outside than inside, not Masked removing an outside shortcut.
- E-L2 (mask_cmc, arms a and b): gain inside +0.342 [+0.324, +0.360] and +0.364 [+0.343, +0.384] → supported.
- E-L3 (U-MtE, arm c): gain inside +0.084 [+0.063, +0.105] → supported; much smaller than mask_cmc, because the marker
  lies inside the region U-MtE keeps and U-MtE is label-free.

**Post-hoc sensitivity analysis (A17; every number POST HOC, descriptive, no verdict).** Their epoch-100 models
(`last_model_1234.pth.tar`) at both positions: Standard, Masked and arm a; arms b and c reused unchanged (their gains
change only because the Standard reference is now the epoch-100 model). Same test images and bootstrap as the registered
table. Recorded as A17 before any epoch-100 model was scored.

| position | method | kept by circle | kept by lungs + heart | correlated | reversed | clean | reversed gain vs Standard [95% CI] | Δ vs Masked (reversed) [95% CI] | crossover [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| POST HOC inside | Standard (theirs) | 0.986 | 1.000 | 0.966 | 0.468 | 0.897 | +0.000  | +0.042 [+0.025, +0.058] | — |
| POST HOC inside | Masked (theirs, A5) | 0.986 | 1.000 | 0.929 | 0.426 | 0.799 | -0.042 [-0.058, -0.025] | — | +0.211 [+0.193, +0.229] |
| POST HOC inside | a: mask_cmc on their net | 0.986 | 1.000 | 0.921 | 0.633 | 0.844 | +0.166 [+0.150, +0.182] | +0.208 [+0.198, +0.218] | +0.006 [-0.013, +0.025] |
| POST HOC inside | b: DINOv2 + mask_cmc | 0.986 | 1.000 | 0.904 | 0.877 | 0.895 | +0.410 [+0.390, +0.429] | +0.452 [+0.430, +0.473] | -0.225 [-0.242, -0.207] |
| POST HOC inside | c: U-MtE | 0.986 | 1.000 | 0.960 | 0.598 | 0.881 | +0.130 [+0.112, +0.149] | +0.172 [+0.149, +0.194] | +0.063 [+0.042, +0.085] |
| POST HOC outside | Standard (theirs) | 0.000 | 0.000 | 0.962 | 0.714 | 0.910 | +0.000  | -0.169 [-0.183, -0.156] | — |
| POST HOC outside | Masked (theirs, A5) | 0.000 | 0.000 | 0.884 | 0.884 | 0.884 | +0.169 [+0.156, +0.183] | — | +0.211 [+0.193, +0.229] |
| POST HOC outside | a: mask_cmc on their net | 0.000 | 0.000 | 0.886 | 0.886 | 0.886 | +0.172 [+0.157, +0.187] | +0.003 [-0.006, +0.011] | +0.006 [-0.013, +0.025] |
| POST HOC outside | b: DINOv2 + mask_cmc | 0.000 | 0.000 | 0.899 | 0.899 | 0.899 | +0.185 [+0.169, +0.201] | +0.016 [+0.004, +0.027] | -0.225 [-0.242, -0.207] |
| POST HOC outside | c: U-MtE | 0.000 | 0.000 | 0.908 | 0.908 | 0.908 | +0.193 [+0.177, +0.210] | +0.024 [+0.013, +0.036] | +0.063 [+0.042, +0.085] |

POST HOC reading (descriptive, no verdict): with both positions scored at the end of their training run, the outside
Standard model has learned the marker (correlated 0.962 vs reversed 0.714), Masked removes it outside (gain +0.169
[+0.156, +0.183]) and not inside (−0.042 [−0.058, −0.025]), and its crossover is +0.211 [+0.193, +0.229]: the location
pattern E-L1 describes, which the registered selection rule had hidden. Arm a (mask_cmc on the epoch-100 network) gains
inside (+0.166) and outside (+0.172), with no crossover (+0.006 [−0.013, +0.025]); its inside gain is half the
registered one (+0.342), as the epoch-100 network's features carry the marker more strongly. Arms b and c gain at both
positions. One seed; image-only bootstrap. Source: `results/replication/viviano/location_1234_posthoc_last.{md,csv}`.

## P2 — Pahde et al., Machine Learning 2025 (primary)

**Reproduction: not reproduced (final; author's decision 2026-11-18).** Target: RR-ClArC biased-test accuracy 0.76
(Table 1, ResNet-50, ISIC 2019). Primary run (A18, the paper's stated settings: λ = 5·10⁹ from Tab. 12, lr 1e-4 = training
lr / 10 from p. 31, our Vanilla's weights with a fresh Adam, 10 epochs, layer chosen on validation): **0.524 [0.505, 0.543]**,
clean 0.839. The section-3 runs (their code path: λ ∈ {10, 50} from their config generator, effective lr 1e-5 because
their `get_optimizer` loads the Vanilla's decayed optimizer state) gave 0.338. Our Vanilla matches the paper (clean 0.839
vs 0.87; biased 0.311 vs 0.28), so the biased test is built as theirs. The exact configuration behind Table 1 has been
requested from the authors (`docs/EMAIL_DRAFT_PAHDE_RRCLARC.md`). **No verdict** in any comparison with RR-ClArC
(section 6); the comparisons below are descriptive. The decisive RR-ClArC comparison is carried by phase 5 (thyroid Trap
A, both methods run by us at the paper's stated settings).

**Selection criterion.** RR-ClArC's layer (among 3) and our arms' C (among 4) are chosen by the same criterion: the mean of
clean and biased accuracy on P2's 2,533 validation images (accuracy of the argmax prediction). RR-ClArC is taken at the
end of its 10 epochs (`last.ckpt`, as in their evaluation); no method selects an epoch.

**All methods, P2's tests (seed 0; image-only bootstrap, 10,000 replicates; training-seed variance not included; Δ paired
on the same test images):**

| method | clean [95% CI] | biased [95% CI] | Δ biased vs our RR-ClArC [95% CI] | Δ biased vs Vanilla [95% CI] |
|---|---|---|---|---|
| Paper: Vanilla / RRR / RR-ClArC | 0.87 / 0.84 / 0.86 | 0.28 / 0.51 / 0.76 | — | — |
| Our Vanilla | 0.839 [0.825, 0.853] | 0.311 [0.293, 0.329] | — | — |
| Our RR-ClArC (A18, identity_2) | 0.839 [0.825, 0.853] | 0.524 [0.505, 0.543] | — | — |
| a: mask_cmc on our Vanilla | 0.822 [0.807, 0.836] | 0.691 [0.673, 0.709] | — | +0.380 [+0.360, +0.401] |
| a': mask_cmc on our RR-ClArC (A19) | 0.818 [0.803, 0.833] | 0.667 [0.648, 0.685] | +0.143 [+0.126, +0.161] | +0.356 [+0.335, +0.377] |
| b: DINOv2-518 on lesion-masked images + mask_cmc | 0.685 [0.666, 0.703] | 0.681 [0.663, 0.700] | — | +0.370 [+0.345, +0.397] |
| c: U-MtE (lesion ROI), label-free | 0.680 [0.662, 0.698] | 0.678 [0.660, 0.697] | — | +0.367 [+0.341, +0.394] |

Arm a' on clean: −0.021 [−0.033, −0.009] vs our RR-ClArC. Sources: `results/replication/pahde/{p2_reproduction_a18,
p2_reproduction, arm_a, arm_aprime, arm_b, arm_c}.md`; per-image test predictions in `results/replication/pahde/scores/`.

**Reading (descriptive).** On the network side (a, a'), projecting out the one artifact direction recovers most of the
biased accuracy at a small clean cost (−0.02). Lesion masking with a frozen DINOv2 encoder (b, c) removes the microscope
almost completely (clean ≈ biased) but costs about 0.155 clean accuracy against the fine-tuned ResNet on this 8-class
task. Arm a' is not better than arm a on the biased test.

**Notes on the C grid.** The selected C is the smallest value of the registered grid {0.01, 0.1, 1, 10} for arm a
(validation mean 0.772), arm a' (0.751) and arm c (0.694); arm b chose 0.01 as well (`arm_b.md`). The registered grid is
kept; any wider grid is post hoc only (sensitivity, no verdict). U-MtE kept k = 64 directions (its maximum, `max_k`).
Lesion ROIs: HAM10000 manual 10,015, ISIC 2018 manual 772, U-Net 14,544 (held-out Dice 0.942; 7 empty masks, kept).

## P3 — Bassi et al., Nature Communications 2024 (primary)
*pending (data ready; ISNet starts after the P1 gate; BIMCV test images fetching)*

**Framing decided 2026-11-18 (author).**
- **A9 equivalence check:** `COVIDIsNet.pt` scores macro-F1 0.223 (primary) / 0.260 (size-matched) against 0.773, and fails
  on P3's own training sources too; the diagnosis found no difference from P3's stated pipeline
  (`docs/REPLICATION_STATUS.md`, 2026-11-18). **P3 stays descriptive as registered**; the authors are asked
  (`docs/EMAIL_DRAFT_BASSI_ISNET.md`).
- **Corner-run ISNet:** its macro-F1 on the rebuilt tests is reported beside P3's 0.775 as **descriptive supporting
  evidence of test equivalence, not a gate**.
- **Inside-the-lungs comparison** (ISNet and our arms trained by us on identical data, A6): reported with 95% CIs as a
  **controlled, descriptive comparison**.



## P4 — Saab et al., MLHC 2022 (tier 2, descriptive; A13, A31, A38, A40)
**Not reproduced:** Binary-ERM 0.363 vs 0.359 (passes); Segmentation-ERM (A31 rerun) **0.647** vs 0.727 (gap 0.080; also misses
the notebook's 0.772) (`results/replication/saab/p4_gate_seg_pil.md`). Second-tier comparison vs our Seg-ERM run, trap sets 1–3,
772 test images each; image-only bootstrap shared across sets; Holm over 4 (`results/replication/saab/a40/comparison.md`):

| arm | 3-set mean | vs Seg-ERM 0.647: Δ [95 % CI] | p Holm |
|---|---|---|---|
| b DINOv2 + mask_cmc | 0.670 | +0.023 [−0.029, +0.076] | 0.88 |
| c U-MtE | 0.623 | −0.023 [−0.075, +0.029] | 0.88 |
| d EfficientNet-B0 + mask_cmc | 0.621 | −0.026 [−0.073, +0.022] | 0.88 |
| a mask_cmc on Seg-ERM's encoder | 0.552 | −0.095 [−0.141, −0.049] | 0.0004 |

Reading: Segmentation-ERM uses the lesion masks as training supervision; on these trap sets that is as good as our constraint.

## P5 — R2R (dropped)
Step 1 failed: the released checkpoints give 0.838 / 0.833 / 0.552 (original / clean / poisoned accuracy) vs 0.895 / 0.895 /
0.356 in the paper (`results/replication/r2r/step1.md`); not reproduced at 0.03 or 0.05; dropped before any arm was run.

## P6 — Yan et al., MICCAI 2023 (EPVT) / TMI 2025 (PLDG) (tier 1; A29, A33, A34, A36, A38, A39, A41, A42)
**Reproduced at 0.05** (A38). Bias 1 (5 seeds): ERM 0.668 vs 0.653, EPVT (A36: paper's Eq. 3 mixup) **0.696** vs 0.746 (gap
0.0497 — within the digitisation uncertainty); bias 0.9: ERM 0.762 vs 0.762, EPVT 0.775 vs 0.792 (`results/replication/epvt/
A34_gate.json`, `A39_bias09_gate.json`; audit `docs/P6_EPVT_AUDIT.md`). A39 comparison vs our EPVT (5 seeds), crossed seed ×
image bootstrap, Holm over 8, Holm-adjusted CIs (`results/replication/epvt/arms/comparison_holm_ci.md`):

| arm | bias 1: AUROC, Δ [Holm-adj. CI] | bias 0.9: AUROC, Δ [Holm-adj. CI] | beaten (1 / 0.9) | clean check A42 (bias 0 test; within EPVT − 0.01?) |
|---|---|---|---|---|
| **b DINOv2 + mask_cmc** | **0.782, +0.086 [+0.064, +0.107]** | **0.806, +0.031 [+0.009, +0.054]** | **yes / yes** | 0.889 / 0.889 vs EPVT 0.910 / 0.929: no |
| a mask_cmc on EPVT's features | 0.758, +0.061 [+0.039, +0.086] | 0.795, +0.021 [+0.003, +0.040] | yes / yes | 0.885 / 0.886: no |
| **d EfficientNet-B0 + mask_cmc** | 0.718, +0.022 [+0.003, +0.040] | 0.754, −0.021 [−0.039, −0.003] | yes / no | 0.924 / 0.932: yes |
| c U-MtE (label-free) | 0.625, −0.072 | 0.687, −0.088 | no / no | 0.870 / 0.877: no |

EPVT 0.696 / 0.775; ERM 0.668 / 0.762. The clean check is reported, not part of the verdict (A39 registered no clean
condition; A42). Lesion ROIs: HAM10000 manual, ISIC 2018 manual, lesion U-Net (rebuilt on machine 2, held-out Dice 0.942).

**Disclosure (found 2026-11-30, after the P6 verdict; the verdict is unchanged).** EPVT's released code assigns the domain
prompts of the mixup pass in the minibatches' domain order (`DoPrompt_group_decompose.minibatch_domain_prompt`, EPVT
`algorithms.py:2083–2089`) while the mixed images are concatenated in the pairing's permuted domain order (`forward_prompt`,
2105–2110): the prepended prompt is **not x_i's domain in 79.9 %** of rows and **neither mixed image's domain in 59.2 %**
(`scripts/replication/p6b_pldg_mixup_check.py`, 1,000 steps). The paper (Eq. 2–3) feeds each domain prompt its own domain's
images. A36 fixed only the mixup labels (paper Eq. 3), not the prompts, so **our reproduced EPVT runs (A34/A36/A39) carry this
mismatch**, as the released code does. It was found by the P6b fidelity check of PLDG (same pattern), after the P6 verdict;
nothing was rerun (`docs/P6_EPVT_AUDIT.md` section 5).

**New arm v7L on P6 EPVT (branch `claude/arm-v3`, 2026-12-06; `scripts/replication/p6_v7l.py`).** Recipe frozen on PanDerm
validation (PanDerm-Large frozen, [lesion-masked ‖ ring zoom], D4, within-class LEACE on Bissoto's flags); same trap sets, split
and comparison as A39 (crossed seed × image bootstrap vs our 5 EPVT seeds; Holm over the 8 A39 comparisons + v7L's 2): bias 1
**0.780 vs 0.696, +0.083 [0.070, 0.097], Holm 0.001 (beaten)**; bias 0.9 **0.818 vs 0.775, +0.043 [0.028, 0.059], Holm 0.001
(beaten)**. Images: the local ISIC 2019 224 cache (their Resize((224, 224)) input); lesion ROI: shared U-Net. **Location test** (`p6_location.py`;
bias 1 trap set, disc 27 px, train_corr → test_rev; EPVT retrained with its own code on the disc data, 5 seeds per variant; v7L with
the disc + Bissoto flags): outside **0.725 vs 0.422, +0.303 [0.197, 0.405], Holm 0.0002 (beaten)**; inside **0.577 vs 0.367, +0.210
[0.119, 0.296], Holm 0.0002 (beaten)**; clean AUROC v7L 0.763 / 0.786 vs EPVT 0.566 / 0.597.

## P6b — PLDG (Yan et al., IEEE TMI 2025; A44, A45, A49, A50, A53–A58) — **not reproduced** at bias 1 (machine 4)
**Gate (A44, bias 1, 5 seeds): failed.** Our runs of PLDG's released skin trainer (`Latent_EPVT`, 4 pseudo-domains, clustering at
epochs 0 and 10, prompt 4, batch 130 fp32 without checkpointing, ≤ 9,501 steps, patience 22 on `val_bias_1_1`), best-validation
checkpoint scored once on `test_bias_1_1`: **0.606, 0.562, 0.614, 0.573, 0.619 → mean 0.595 (SD 0.026) vs 0.714, gap −0.119**
(`results/replication/pldg/gate.md`). Our ERM 0.668 / EPVT 0.696 on the same test are within the A38 tolerance of the curves PLDG reprints
(0.653 / 0.746), so the benchmark agrees with theirs. **A56 checklist clean** (`diagnostics.md`: port = registered patch; data, labels, checkpoints and scorer
verified exactly; transforms, backbone and ERM path identical to EPVT's; pseudo-domains not degenerate) → **stop**: P6b "not
reproduced" at bias 1, **bias 0.9 not run** (A56; the A50 published-value table below stands for it), the authors asked
(`docs/EMAIL_DRAFT_YAN_PLDG.md`). Why the gap may arise: `results/replication/pldg/gap_investigation.md` (the released trainer is the
OOD-experiment trainer; the authors' trap-set protocol survives only as bytecode and differs: EPVT's epoch unit, class-balanced
sampling, 105-epoch cap; best-of-grid reporting) — tested once by A58 below (exploratory).

**Second-tier comparison (descriptive; gate failed → no verdict), bias 1, our arms vs our PLDG (5 seeds), crossed seed × image
bootstrap, Holm over the 4 comparisons run (A53)** (`results/replication/pldg/comparison.md`):

| arm | AUROC | Δ vs our PLDG [Holm-adjusted CI] | clean check (`test_bias_0_1`; PLDG 0.905) |
|---|---|---|---|
| a mask_cmc on PLDG's features (labelled; per seed 0.741 / 0.777 / 0.741 / 0.785 / 0.730) | 0.755 | +0.160 [+0.112, +0.213] | 0.893 |
| b DINOv2 + mask_cmc (labelled) | 0.782 | +0.187 [+0.156, +0.219] | 0.889 |
| **c U-MtE (label-free; information-matched, A45)** | **0.625** | **+0.030 [+0.005, +0.055]** | 0.870 |
| d EfficientNet-B0 + mask_cmc (labelled) | 0.718 | +0.123 [+0.095, +0.153] | 0.924 |

All four arms are above **our run of PLDG's released code**, which itself is 0.119 below PLDG's published value; this is
second-tier and claims nothing against PLDG's published 0.714 (the A50 table below compares with that value). Arms a, b, d use
artifact labels at training time, which PLDG does not (A45). Lesion ROIs rebuilt for arm a (U-Net held-out Dice 0.942; ROI counts
per source identical to P6's).

**A58 — exploratory test of the authors' recovered trap protocol; stopped by the author after 2 of 5 seeds (A61).** PLDG's
released method code with the trap-set protocol recovered from the authors' bytecode (`trap_train_ept.cpython-38.pyc`): EPVT's
epoch unit (13 steps at bias 1, 100 epochs = 1,300 steps), class-balanced sampling (batch 130), patience 22, best-validation
checkpoint, 105-epoch cap; everything else as the registered runs (`third_party/pldg/a58_trap_protocol.patch`). **Seeds 0–1 on
`test_bias_1_1`: 0.577, 0.565 → mean 0.571, distance from 0.714: −0.143** (clean `test_bias_0_1`: 0.892, 0.887; both ran the full
100 epochs). **A61 disclosure:** the author stopped A58 after seed 0 (0.577) was seen and before seed 1 was scored (seed 1 was
finished and scored once as registered; seeds 2–4 were not run); a discretionary stop, not a futility stop (A59 did not trigger).
**No reading is applied** — A58's pre-set reading was defined for five seeds. EXPLORATORY: no verdict; the registered P6b result
(A56: not reproduced) is unchanged (`results/replication/pldg/a58/summary.md`).

**Paper-code differences of the released PLDG code (author accepted 2026-11-30, A55; the registered runs use the released code
unchanged — no prompt-fixed or "mix every image" variant is run).** Both are in `Latent_EPVT.forward_prompt` (PLDG @ `1dd9999`),
measured with `scripts/replication/p6b_pldg_mixup_check.py` (1,000 steps of 130; the mixup labels do follow their own pairs:
0 / 130,000 mismatched rows, unlike EPVT's released d6):
- **(a) Domain prompts in loader order, mixed images re-ordered.** The prompts are indexed by the pseudo-domain labels in the
  batch's loader order (`algorithms.py:3510–3514`, called at 3568), while the mixed images are concatenated pair by pair
  (3543–3561): prompt ≠ x_i's pseudo-domain in 74.5 % of rows, neither mixed image's in 51.6 % (4 equal clusters; 69.3 % / 51.1 %
  with 0.40/0.30/0.20/0.10). Paper Eq. 2–4: each domain prompt sees its own domain's images.
- **(b) Surplus images mixed with themselves.** In each pseudo-domain pair the larger domain's leftover images (`misc.py:203–206`)
  are concatenated to both sides (`algorithms.py:3558–3559`), so x_mix = x: 9.9 % of rows with 4 equal clusters, 33.7 % with
  0.40/0.30/0.20/0.10 (their trainer does not save the cluster sizes). Paper p. 4: mixing "is applied to every image in each batch".

### P6b, A50 descriptive comparison — published value (kept beside the formal one, A53)
**PLDG runs are deferred (A50; ≈ 60–146 GPU-hours on the RTX 4060 Ti).** Our arms' committed per-image test scores (the A39 runs,
unchanged) against PLDG's **published** trap-set values derived from its Fig. 8 (bias 1 0.714, bias 0.9 0.786; ±≈0.005
digitisation). Image bootstrap, 10,000 replicates (`results/replication/pldg/published_comparison.md`). **No verdict is claimed**:
PLDG is not reproduced. Benchmark check: our ERM 0.668 / 0.762 vs the ERM curve PLDG reprints 0.653 / 0.762.

| arm | bias 1: AUROC [95 % CI], − 0.714 | bias 0.9: AUROC [95 % CI], − 0.786 |
|---|---|---|
| a mask_cmc on EPVT's features (labelled) | 0.758 [0.743, 0.772], +0.044 | 0.795 [0.781, 0.810], +0.009 (CI includes 0.786) |
| b DINOv2 + mask_cmc (labelled) | 0.782 [0.767, 0.797], +0.068 | 0.806 [0.792, 0.820], +0.020 |
| **c U-MtE (label-free; the information-matched comparison, A45)** | **0.625 [0.607, 0.643], −0.089** | **0.687 [0.670, 0.703], −0.099** |
| d EfficientNet-B0 + mask_cmc (labelled) | 0.718 [0.701, 0.736], +0.004 (CI includes 0.714) | 0.754 [0.737, 0.770], −0.032 |

Arms a, b and d use artifact labels at training time, which PLDG does not use (A45); the label-free arm c is below PLDG's
published values at both bias levels. The CIs cover test-image sampling only (not the digitisation uncertainty, PLDG's seed
spread, or the training-seed variance of arms b–d).

## P6c — PLDG, calibrated paper-version re-implementation (A69, A63-P6c + addenda 3–4) — gate **FAILED** (0.593 vs 0.714); formal comparison: all four arms beat P6c
**Label: calibrated paper-version re-implementation. Disclosure (A69, stated with every P6c result):** decided after PLDG failed to
reproduce from its released code (P6b) and after our arms' scores on `test_bias_1_1` were known; our arms are not re-run or re-tuned
(committed P6b scores); calibration can only favour PLDG, so a win is conservative.

**Method (paper version, `scripts/replication/p6c_pldg/`).** PLDG's released method code @ 1dd9999 (P6b port) with every paper–code
difference changed to the paper: each domain prompt sees its own pseudo-domain's images (A55 a), every image is mixed with an image of
another pseudo-domain (A55 b), one-time clustering at epoch 5 (code: epochs 0 and 10). Everything else as P6b (ViT-B/16, batch 130 fp32,
100 epochs, patience 22, best `val_bias_1_1` checkpoint, split 1). Unit tests 9/9 (`tests/test_p6c_pldg.py`).

**Calibration (≤ 6 configurations; set = the 1,255 images of Bissoto split 2's `test_bias_1_2` not in `test_bias_1_1`, all trap-flag
correlations opposite to training but about half as strong as the test's; training / selection on split 1 minus those images).**
Configuration 1 — the plain paper version, no knob moved — scored **0.7153 vs 0.714** and was frozen (registered stop rule: within 0.02).
A scorer bug (random-order loader paired with CSV order) first gave 0.508; it was found because the same scorer gave 0.505 on val' where
the trainer logged 0.966, fixed and validated (0.9663 = the trainer's value) before re-scoring; configuration 2, started because of the
bug, was stopped unscored. `results/replication/pldg_p6c/calibration_log.csv`, `frozen.json`.

**Gate (seeds 0–4, each scored once on `test_bias_1_1`):** 0.607, 0.591, 0.595, 0.585, 0.588 → **0.593 ± 0.009 vs 0.714, gap −0.121:
fails at 0.05 and 0.03**; clean `test_bias_0_1` 0.902 (P6b released code: 0.595 ± 0.026 / 0.905). The calibration result did not
carry over to the test set: the paper-version fixes leave the trap-set performance where the released code had it.

**Comparison (formal under A69 because calibration reached within 0.05; Holm over 4; crossed seed × image bootstrap, 10,000; arm a
paired seed by seed with its committed P6b heads, b–d with every seed)** (`results/replication/pldg_p6c/comparison.md`):

| arm | AUROC | P6c | Δ [Holm-adjusted 95 % CI] | verdict |
|---|---|---|---|---|
| a mask_cmc on P6b's PLDG features (labelled) | 0.755 | 0.593 | +0.162 [+0.130, +0.196] | beaten |
| b DINOv2 + mask_cmc (labelled) | 0.782 | 0.593 | +0.189 [+0.168, +0.210] | beaten |
| **c U-MtE (label-free; information-matched, A45)** | **0.625** | 0.593 | **+0.032 [+0.015, +0.048]** | **beaten** |
| d EfficientNet-B0 + mask_cmc (labelled) | 0.718 | 0.593 | +0.125 [+0.106, +0.144] | beaten |

**Read with the gate:** the formal status comes from the calibration set, on which P6c matched the published value; on the test set
P6c is 0.121 below PLDG's published 0.714. The wins are therefore over our calibrated paper-version PLDG, not over the published
number; against the published value (A50 table above) the label-free arm c (0.625) stays below 0.714. Arms a, b, d use artifact labels
at training time, which PLDG does not.

## P7 — Dreyer et al., AAAI 2024 (RR-ClArC; tier 1; secondary: invisible whole-image trigger; A28, A38)
**Reproduced** (biased-test accuracy): ResNet-18 0.713 vs 0.712, EfficientNet-B0 0.728 vs 0.756, VGG-16 0.531 vs 0.570 (passes at
0.05). Our arms vs our RR-ClArC, Holm over 9; a clean drop > 0.01 = not beaten (`results/replication/rrclarc/p7/arms_comparison.md`):
ResNet-18 arm a 0.709 (−0.004, n.s.), arm b 0.614; EfficientNet-B0 arm a 0.712 (−0.017), arm b 0.668; VGG-16 arm a 0.571
(+0.039, clean −0.015) and arm b 0.616 (+0.085, clean −0.078) → **not beaten** on any architecture. Arms a and a′ coincide (the
paper's `Freeze` leaves the pooled features unchanged).

## P8 — Wu et al., ICML 2023 (DISC; tier 2; A32, A35, A37, A38)
**Not reproduced:** ERM 5-set mean **0.507** vs 0.364, DISC **0.489** vs 0.551 (`results/replication/disc/gate.md`), with one
data root per trap set (A37: their released code's image cache is shared across trap sets; caches verified row by row). The
published numbers may carry that bug (pre-specified A37 reading). Second-tier comparison vs our DISC run (DISC's own 154 / 618
rows; image bootstrap shared across sets; Holm over 4; `results/replication/disc/arms/comparison.md`):

| arm | primary rule (DISC's 154 val) | secondary (held-out 259 val) |
|---|---|---|
| b DINOv2 + mask_cmc | **0.736** (+0.247 [+0.204, +0.290]) | 0.757 (+0.268) |
| d EfficientNet-B0 + mask_cmc | 0.691 (+0.201 [+0.154, +0.248]) | 0.648 (+0.159) |
| c U-MtE | 0.630 (+0.141) | 0.661 (+0.171) |
| a mask_cmc on DISC's features | 0.621 (+0.132) | 0.608 (+0.118) |

Our DISC 0.489, our ERM 0.507. Published row (descriptive): CBDebug (ICLR 2026) 0.580 ± 0.116 — not reproduced: no ISIC code.

**Faithfulness gate (A46, A49, A59; machine 3) — FAILED, decided by futility after 2 of 5 DISC sets.** Their released pipeline with
one shared `--root_dir` (ERM 1→5 then DISC 1→5; ERM set 1 built the shared image cache): **ERM 5-set mean 0.405 vs published 0.364
(+0.041: within 0.05, not within 0.03)**; DISC sets 1–2 scored 0.344 and 0.189, so a DISC mean ≥ 0.501 would need sets 3–5 to average
≥ 0.657, above every DISC trap-set result seen on this benchmark (0.451–0.525) — sets 3–4 were stopped unscored, set 5 not run
(`results/replication/disc/faithfulness_gate.{json,md}`). **P8 stays second-tier; the descriptive comparison above stands; no formal
verdict.** The shared-cache bug of the released code **explains the published ERM value but not DISC's**: with it, ERM falls from 0.507
(correct cache) to 0.405, near 0.364, while DISC falls further from 0.551. Audit of the paper, the full repository history and its issues
(`docs/P8_DISC_GAP_AUDIT.md`): the published DISC numbers most likely come from an unreleased internal configuration ("Owl": method
initialised from the ERM's last epoch, a 500-image concept bank that was never released, options that no longer exist), and every
version of their script runs ERM with GROUP=5 first (so their cache was probably built from trap set 5, not set 1). The authors were
re-contacted on 2026-12-01 (cache order, code and concept bank behind Table 1, ISIC logs).

## P9 — Unnikrishnan et al., WACV 2026 (SilverLining; PneumoniaMNIST letter / brightness shortcuts; A47, A49, A51, A52, A57, A59, A60) — complete: NOT REPRODUCED in any setting
**Disclosures (stated with every P9 result).** A52: the paper-version cleaning was decided after two released-code seeds of pnu_spatial
were seen; it can only favour SilverLining; the released code uses test-time bias labels (`engine/slvr_utils.py:8–42, 115–122`). A57: the
extension to three configurations (released defaults, released algorithm with the paper's settings, paper version) and the diagnostics were
decided after released-algorithm results with the paper's settings were seen; every added configuration can only favour SilverLining. A59:
the futility rule and the reduced order were decided after those results; they only stop runs early. Machines 3 (A49 pnu_spatial,
pnu_spectral) and 5 (everything else; RTX 6000 Ada, their pinned stack torch 2.3.0 / torchvision 0.18.0 / Python 3.12.16).

**Gates (A47 / A57).** Counter-shortcut-half AUROC (312 images of the 624-image counter test; A49), seeds 10–12; gate = the setting's own
variant within 0.05 of Table 1 (0.03 also reported). Futility (A59): first seed > 0.25 below the published value → remaining seeds skipped.

| setting (published) | released defaults (patch 7, 15 ep.; A57) | A49: released algorithm, paper settings | A52: paper-version cleaning |
|---|---|---|---|
| pnu_spatial, Spatial (0.93) | 0.276 ± 0.433 (0.776 / 0.041 / 0.010) **FAIL** | 0.031 ± 0.052 **FAIL** | not run (A59: its class union covers 52 / 52 / 0 % of "R", 11 / 0 / 0 % of "L") |
| pnu_spectral, Spectral (0.97) | 0.706 ± 0.031 **FAIL** | 0.582 ± 0.004 **FAIL** | 0.537 — failed by futility after 1 seed |
| pnu_both, Both (0.94) | 0.001 — failed by futility after 1 seed | 0.009 — failed by futility after 1 seed | 0.003 — failed by futility after 1 seed (its spatial union covers 0 % of "R" and "L") |

**Verdict (A57): SilverLining is not reproduced in any of the three settings under any configuration**; every comparison is second-tier
(descriptive). ERM benchmark check (A49): pnu_spatial 0.009 (Table 1 0.02), pnu_spectral 0.593 (0.70). All variants, seeds, clean halves
and selection values: `results/replication/silverlining/gates.{md,json,csv}`; per-image scores `runs/`; run ledger `m5_run_ledger.md`.

**Diagnostics (A57 item 2; findings only; `diagnostics.md`, `port_review.md`).** `port.patch`: 7 changes in 5 files (two paths, three import
guards for modules missing from the release, one argument the release reads but never defines) — none touches the method. Synthetic
patch-index test passes (patch 7 and 14). Their code scores every debiaser on the test sets when it trains; read from that file, the
debiasers learned the shortcut (e.g. pnu_spatial spatial debiaser, released defaults: counter-shortcut AUROC 0.000) and put 0.118 of their
attention on the letter patches (uniform 0.007; top-8 hits a letter in 7 of 20 validation images); in pnu_both the spatial debiaser trained on
the spectrally cleaned images puts 0.004 there (below uniform) — it does not find the letters, which matches the failure of every "Both"
run. Large seed variance of the released defaults on pnu_spatial (0.776 vs 0.041 / 0.010) with similar clean-validation AUROC (0.986 /
0.980 / 0.980) — reported as is, no exploratory follow-up (author's decision 2026-12-01). **Limitation:** machine 3's per-epoch logs were never committed and are lost (only their selected values survive), so per-epoch curves cover machine 5's runs only. Our renders equal their loader's input
on every image (max |diff| 0); the rebuilt A51 lung template is bit-identical to the committed one.

**Our arms vs SilverLining (second-tier, descriptive; `comparison.md`).** Target = the best configuration run by clean-validation AUROC (A57):
pnu_spatial released-defaults Both (3 seeds; 0.082), pnu_spectral released-defaults Spectral (3 seeds; 0.706), pnu_both A49 Both (best
single seed; 0.009). Template ROI (A51). Δ = ours − theirs [95 % CI], crossed seed × image bootstrap:

| setting | a: mask_cmc on their classifier | b: DINOv2 + mask_cmc | c: U-MtE (label-free) | d: EfficientNet-B0 + mask_cmc |
|---|---|---|---|---|
| pnu_spatial | 0.931 (+0.849 [+0.713, +0.942]) | 0.989 (+0.908) | 0.990 (+0.908 [+0.772, +0.992]) | 0.986 (+0.905) |
| pnu_spectral | 0.827 (+0.121 [+0.065, +0.177]) | 0.980 (+0.274) | 0.979 (+0.273 [+0.211, +0.337]) | 0.830 (+0.124) |
| pnu_both | 0.728 (+0.719) | 0.980 (+0.972) | 0.986 (+0.977 [+0.959, +0.991]) | 0.831 (+0.822) |

On pnu_spatial the corner letters lie outside the lung template, so masking alone already removes them (next table).

**Location variant (thesis evidence; `location.md`).** Letters moved from the corner to the template's lung centroids; counter-shortcut-half
AUROC, crossover = corner − inside [95 % CI]; SilverLining = released defaults Both (highest 3-seed mean clean-validation AUROC on
pnu_spatial, 0.9838); ERM at the same defaults at both positions (the corner ERM runs were **added by machine 5, not registered**; their 3-seed mean selected clean-validation AUROC 0.9791 and counter-shortcut mean 0.009 equal machine 3's A49 ERM, which has the same seeds and recipe apart from 20 vs 15 epochs). Descriptive (no pnu_spatial gate passed).

| method | corner | inside | crossover |
|---|---|---|---|
| ERM (their code; corner runs at the released defaults **added by machine 5, not registered**) | 0.009 | 0.000 | +0.009 [−0.000, +0.028] |
| SilverLining (Both, released defaults) | 0.082 | 0.060 | +0.022 [−0.131, +0.183] |
| ROI masking alone (DINOv2 + linear head, template-masked) | 0.990 | 0.511 | **+0.478 [+0.414, +0.544]** |
| reference: DINOv2 + linear head, unmasked | 0.717 | 0.676 | +0.041 [+0.023, +0.061] |
| arm a: mask_cmc on the SilverLining classifier | 0.931 | 0.231 | +0.699 [+0.422, +0.918] |
| arm b: DINOv2 + mask_cmc | 0.989 | 0.786 | +0.204 [+0.158, +0.252] |
| **arm c: U-MtE (label-free; information-matched)** | 0.990 | **0.946** | +0.044 [+0.026, +0.064] |
| arm d: EfficientNet-B0 + mask_cmc | 0.986 | 0.005 | +0.981 [+0.967, +0.992] |

Observed: ROI masking works only while the shortcut is outside the ROI (it loses 0.48 when the letter moves inside); U-MtE keeps 0.946
inside the lungs; mask_cmc keeps 0.786 on frozen DINOv2 features (arm b) but falls to 0.005 on the EfficientNet-B0 trained on masked images
(arm d). *Interpretation (not tested; no exploratory work, author's decision 2026-12-01):* a network trained with the letter in view may
encode it in directions that the within-class mean difference does not capture, so projecting out that difference leaves the shortcut in
arm d's features.

**SECONDARY — secondary, per-image PSPNet masks, no verdict (A51; run after the author's decision of 2026-12-01).** The same arms with
each image's own PSPNet lung mask (empty → whole image) instead of the template; full tables in `location.md` and `comparison.md` (second
sections), `location_pi.*`, `comparison_pi.*`, `arms/*_pi.*`.

| location (counter-shortcut half) | corner | inside | crossover [95 % CI] |
|---|---|---|---|
| ROI masking alone (per-image masks) | 0.989 | 0.664 | +0.326 [+0.270, +0.382] |
| arm a: mask_cmc on the SilverLining classifier | 0.874 | 0.355 | +0.519 [+0.252, +0.786] |
| arm b: DINOv2 + mask_cmc | 0.986 | 0.831 | +0.155 [+0.117, +0.196] |
| arm c: U-MtE | 0.989 | 0.817 | +0.172 [+0.130, +0.217] |
| arm d: EfficientNet-B0 + mask_cmc | 0.983 | 0.071 | +0.912 [+0.880, +0.941] |

(ERM, SilverLining and the unmasked reference use no ROI and are unchanged.) Arms vs SilverLining with per-image masks: a 0.874 / 0.770 /
0.674, b 0.986 / 0.972 / 0.977, c 0.989 / 0.971 / 0.974, d 0.983 / 0.825 / 0.802 (pnu_spatial / pnu_spectral / pnu_both) vs 0.082 /
0.706 / 0.009 — above the target everywhere, as with the template. No verdict.

**Skipped runs (A59 / A60).** Released defaults pnu_both: seeds 11, 12 and the Spatial / Spectral variants (futility). A52: pnu_spatial (A59
item 3); pnu_spectral seeds 11, 12 and other variants (futility); pnu_both seeds 11, 12 and other variants (futility). A49: pnu_both seeds
11, 12 and the other variants (futility); pnu_spectral Both seed 12 (A59 item 4). No run skipped for budget; no memory block. One step hung
(DataLoader deadlock before its first epoch) and was restarted from the start (A60 (4)); no run failed. Added by machine 5, not
registered: the corner ERM runs at the released defaults (pnu_spatial, seeds 10–12), used only for ERM's location crossover. Arm a uses
the targets' networks trained on machine 5 (machine 3's A49 networks were not kept and no target needed them). The A51 secondary
per-image-mask arms were run after the author's decision of 2026-12-01 (below). Spend (machine 5): see STATUS.

## P9c — SilverLining, calibrated paper-version re-implementation (A69, A63-P9c + addenda 1–4) — **not reached even with calibration**; descriptive only
**Label: calibrated paper-version re-implementation. Disclosure (A69, with every P9c result):** decided after SilverLining failed to
reproduce from its released code (P9) and after our arms' test scores were known; our arms are not re-run or re-tuned; calibration
(including addenda 1–2: the released attention block, the debiaser checkpoint rule and length) can only favour SilverLining.

**Method (`scripts/replication/p9c_silverlining/`, README maps every equation).** Eqs. 1–14 as written (class-mean top-k union masked
identically on every image, no test-time labels; log-magnitude spectral attention and Eq. 14 blending with β 0.95; patch 14, K 1/128 /
1/256, 20 classifier epochs); code values for unstated details. Unit tests 14 pass; the toy check showed that the as-written single
attention (Eqs. 2–5) gives the shortcut patch the *lowest* attention, while the released attention block localises it exactly
(addendum 1: block made a calibration knob).

**Calibration (calibration pool = 707 training images rendered with the counter-test protocol; 10 configurations, then stopped by the
author, addendum 4; `results/replication/silverlining_p9c/calibration_log.csv`):** pnu_spatial (target 0.93): 0.131, 0.003, 0.0003,
0.058, 0.131, 0.0003 — best 0.131 (ERM check 0.0001 vs 0.02); pnu_spectral (0.97): 0.772, 0.679, 0.710, 0.664 (ERM check 0.739 vs 0.70);
pnu_both: none (uncalibrated). No setting reached within 0.05.

**Final (frozen configurations, seed 10 scored once; A59 futility skipped seeds 11–12):** pnu_spatial **0.000** (clean half 0.919) vs
0.93; pnu_spectral **0.571** (0.915) vs 0.97; pnu_both: final runs stopped by the author before any test score (dead end). Verdict:
**not reached even with a calibrated paper-version re-implementation (10 configurations; stopped by the author).**

**Comparison (descriptive; committed arm scores, template ROI; crossed bootstrap):** pnu_spatial — a 0.932, b 0.989, c 0.990, d 0.986 vs
0.000 (Δ +0.93 to +0.99); pnu_spectral — a 0.815, b 0.980, **c 0.979**, d 0.830 vs 0.571 (Δ +0.24 to +0.41). Per-image-mask arms
(secondary) likewise above. `results/replication/silverlining_p9c/{gate,comparison,comparison_pi}.md`.

**Why it fails (finding, not tested further):** at the paper's settings the method removes too little. K = 1/128 at patch 14 masks 2
patches per class, while each letter spans ≈ 4–6 (even when both masked patches lie on the letters, pnu_spatial calibration 0.131), and
Eq. 14 with β 0.95 changes 5 % of one or two frequency patches, which cannot undo a ±10 % brightness change (pnu_spectral ≈ ERM). Supp.
Table 5 reports 0.879 at K = 1/512, where patch 14 gives k = int(0.5) = 0 masked patches (= ERM, 0.02): the published numbers are
arithmetically consistent with the code's default patch 7 and the released per-batch union (which uses test-time bias labels), not
with the stated patch 14 / Eq. 6.

## Phase 5 — thyroid TN3K calipers (confirmatory; `docs/PREREGISTRATION_PHASE5.md`, approved 2026-11-20)
72 networks (ERM ResNet-50d bases, arm d, RR-ClArC 3 λ × 3 layers chosen on val_clean, ISNet ImageNet init), folds 0–2, one
selection criterion (val_clean AUROC) (`results/replication/phase5/analysis/results.md`). test_rev AUROC (mean ± SD):

| method | Trap A (inside the ROI) | Trap B (outside) |
|---|---|---|
| **DINOv2 + mask_cmc** | **0.716 ± 0.027** | 0.789 |
| **arm d (EfficientNet-B0 + mask_cmc)** | **0.690 ± 0.076** | 0.746 |
| ISNet (P3) | 0.561 ± 0.172 | 0.673 |
| RR-ClArC (P2) | 0.467 ± 0.049 | 0.595 |
| U-MtE | 0.504 | 0.782 |
| ERM ResNet-50d | 0.440 | 0.546 |

Trap A, Holm family of 4, crossed fold × image bootstrap; "beaten" also needs a clean drop ≤ 0.01: arm d vs RR-ClArC +0.224
[+0.159, +0.292]; arm d vs ISNet +0.129 [+0.035, +0.239]; DINOv2 + mask_cmc vs RR-ClArC +0.249 [+0.192, +0.304]; DINOv2 +
mask_cmc vs ISNet +0.155 [+0.019, +0.316] — **all beaten**, clean AUROC higher in every case. ISNet improves when the marker is
outside (0.673) rather than inside (0.561), as the thesis predicts for location-based methods.

## P11 — Kina & Petersen, MICCAI 2026 MLMI (prevalence calibration / DCSM; CheXpert drain shortcut; A62) — **REPRODUCED**; no arm beats DCSM
**Gate (A62): passed.** Their code (`f88bddb`, unchanged; frozen MedImageInsight from `lion-ai/MedImageInsights`, weights SHA-256
`5eeda63b…`), CheXpert-v1.0-small, their splits (train 2,307 / val 577; pure test sets 50 aligned + 50 misaligned), 75 epochs, batch 64,
10 final runs (seeds 42–51). DCSM selected by 50 GPSampler trials on validation (best λ = 37.18). Means over runs with crossed run ×
image bootstrap 95 % CIs (`results/replication/kina/gate.md`):

| method | aligned AUROC | **misaligned AUROC** | fairness score | paper (aligned / misaligned / fairness) |
|---|---|---|---|---|
| **DCSM** (target) | 0.772 [0.626, 0.901] | **0.885 [0.778, 0.963]** | 0.824 [0.724, 0.905] | 0.773 / **0.890** / 0.828 |
| ERM\* (benchmark check) | 0.921 [0.812, 0.999] | 0.694 [0.537, 0.836] | 0.792 [0.673, 0.884] | 0.898 / 0.642 / 0.749 |

DCSM misaligned gap −0.005 (within 0.05 and 0.03). Their logged metrics are reproduced exactly from per-image logits re-scored from the
kept checkpoints with their own numerics (`precision="16-mixed"`, their setting). The test sets are small (50 images each), hence the
wide CIs.

**Our arms vs DCSM — formal (gate passed), primary ROI = fixed lung template (A51/A62: mean PSPNet lung mask of the 866 training
images without pneumothorax or drain, > 0.5, dilated 3 %; 39.0 % of the image). Selection = validation fairness score (their criterion).
Holm over arms a, b, d; "beaten" = Holm-adjusted CI of the misaligned-AUROC difference above 0 AND fairness mean ≥ DCSM's**
(`results/replication/kina/comparison.md`):

| arm | misaligned AUROC | Δ vs DCSM [Holm-adjusted CI] | fairness | beaten |
|---|---|---|---|---|
| a mask_cmc on MedImageInsight (Drain labels) | 0.837 | −0.048 [−0.112, +0.013] | 0.792 | no |
| b DINOv2 @ 518 + mask_cmc (Drain labels) | 0.581 | −0.304 [−0.484, −0.128] | 0.624 | no (worse) |
| d EfficientNet-B0 + mask_cmc (Drain labels; 10 seeds) | 0.423 | −0.461 [−0.630, −0.285] | 0.558 | no (worse) |
| c U-MtE (label-free; reported, not information-matched) | 0.339 | −0.545 [−0.698, −0.389] (unadj.) | 0.477 | — |
| ROI masking alone (DINOv2 + logistic) | 0.301 | −0.584 | 0.437 | — |
| ERM (DINOv2 unmasked + logistic) | 0.387 | −0.497 | 0.530 | — |

**No arm beats DCSM.** Arm a (the same frozen encoder as DCSM, lung-masked, with mask_cmc) is closest and not significantly different
(−0.048, Holm-adjusted CI includes 0); arms b and d are significantly worse. Lung masking does not remove this shortcut: the drain
lies largely inside the lung region, so masking alone (0.301) is no better than unmasked ERM (0.387) — the drain stays in the ROI by
design (A62: "that is the point of the test"). The drain-location measurement on author-traced drains (A62 finding) was not run: no
tracings were available on this machine.

**Secondary ROI (per-image PSPNet masks; no verdict; `comparison_pi.md`):** arm a 0.886 (Δ +0.002 [−0.058, +0.061] unadjusted),
b 0.648, d 0.389, c 0.330, masking alone 0.309.

Caveats: arms a, b, c, ERM and masking alone are deterministic (fixed features, liblinear heads) — one fit, paired with every DCSM
run; arm d's selected C is at the grid's lowest edge in 8 of 10 seeds (validation fairness 0.57–0.67); arm a's C at the highest edge
(10). Per-image scores of every method: `results/replication/kina/{scores/,arms_scores*.csv.gz}`.

**P11-v7L (A70; 2026-12-10) — the final arm v7L vs DCSM, on DCSM's own frozen MedImageInsight: not beaten.** v7L recipe unchanged except
the encoder: [lung-template-masked frame ‖ `armv7.ring_zoom` around the template box] through DCSM's MedImageInsight (same weights,
SHA-256 `5eeda63b…`), D4-averaged, within-class LEACE of Drain on the training images, class-balanced logistic regression; C chosen on
the validation fairness score over the A21 grid = **0.001 (lowest edge)**. One deterministic fit, paired with each of DCSM's 10 committed
final runs (not re-run); crossed run × image bootstrap (10,000). Checks passed before any fit: the 100 test paths equal DCSM's, all
2,984 paths resolve, template area 0.38956 vs 0.38957 (`results/replication/kina/v7l/`).

| method | aligned AUROC | **misaligned AUROC** | fairness score |
|---|---|---|---|
| v7L (MedImageInsight) | 0.746 [0.593, 0.875] | **0.858 [0.737, 0.951]** | 0.798 [0.692, 0.882] |
| DCSM (10 committed runs) | 0.772 [0.626, 0.901] | **0.885 [0.778, 0.963]** | 0.824 [0.724, 0.905] |

Δ misaligned (v7L − DCSM) **−0.027 [−0.080, +0.019]** (p 0.258); Δ aligned −0.027 [−0.115, +0.051]; Δ fairness −0.027 [−0.081, +0.024].
**Not beaten** (CI includes 0 and fairness 0.798 < 0.824); with Holm over A62's arms a, b, d + v7L, p_Holm 0.258, also not beaten.
v7L is not significantly worse either, and lies between arm a (0.837) and DCSM. **Disclosure (A70):** this comparison was decided after
DCSM's reproduced result and our registered arms' scores on the same test sets were known; v7L's recipe was fixed on PanDerm validation
data (skin) and had never seen this benchmark. Read with the 50-image test sets.

## P16 — Enouen & Galhotra, ICLR 2026 (CBDebug; Post-hoc CBM on frozen BioMedCLIP; ISIC trap sets) — reproduced within the paper's SD; all arms beat it on its own test; thesis location test

Code `scripts/replication/p16_cbdebug/` (README maps every setting to the paper / released code @ 3808f71); results
`results/replication/cbdebug/`. Setting = the paper's own: Bissoto trap sets 1–5 with DISC's split rule (1,822 / 154 / 618),
2,594 ISIC 2018 images, frozen BioMedCLIP, 53 DISC texture + 8 ISIC concepts, PCBM elastic net (λ 0.02), permutation weighting +
concept Mixup (γ 5), 5 splits × 3 seeds. The ISIC LLM feedback list is unpublished; it was replaced by a fixed rule from the
paper's prompt, decided before any run.

**Reproduction (test AUROC, 15 runs):** Original 0.408 ± 0.037 (paper 0.393 ± 0.037), Retrain 0.406 (0.377), Reweight only
0.545 (0.526), **CBDebug 0.498 ± 0.110 — reproduced within the paper's reported SD (paper 0.580 ± 0.116)**.

**Our arms on CBDebug's own test** (selection on validation only; lesion ROI = shared U-Net trained on HAM10000 manual masks,
held-out Dice 0.945; crossed (split × seed) × image bootstrap, 10,000; Holm over a–d):

| arm | AUROC | Δ vs CBDebug [95 % CI] | Holm p | beaten |
|---|---|---|---|---|
| b DINOv2 @518 lesion-masked + mask_cmc | **0.766** | +0.269 [+0.198, +0.343] | 0.0004 | yes |
| a mask_cmc on CBDebug's BioMedCLIP (lesion-masked) | 0.654 | +0.157 [+0.080, +0.235] | 0.0004 | yes |
| d EfficientNet-B0 lesion-masked + mask_cmc | 0.644 | +0.147 [+0.069, +0.227] | 0.0004 | yes |
| c U-MtE (label-free) | 0.611 | +0.114 [+0.038, +0.191] | 0.0034 | yes |
| ROI masking alone (descriptive) | 0.603 | +0.105 [+0.030, +0.181] | – | – |
| ERM, DINOv2 unmasked (descriptive) | 0.460 | −0.038 [−0.115, +0.043] | – | – |

Arm b also exceeds CBDebug's published 0.580 by +0.186. Arms a, b, d use the trap sets' artifact labels at training; c is label-free.

**Thesis location test in CBDebug's own environment** (`location.py`): a black disc (27 px) placed fully outside (overlap ≤ 0.02)
or fully inside (≥ 0.95) the lesion on the same 2,508 images; disc on 90 % of malignant / 10 % of benign training images,
reversed (10 / 90) at validation and test. Reversed-test AUROC:

| method | disc outside | disc inside |
|---|---|---|
| ROI masking alone | 0.577 | **0.227** |
| c U-MtE | 0.588 | 0.231 |
| d EfficientNet-B0 masked + mask_cmc | 0.605 | 0.357 |
| b DINOv2 masked + mask_cmc | 0.571 | **0.505** |
| a BioMedCLIP masked + mask_cmc | 0.547 | **0.489** |
| CBDebug (15 runs) | 0.348 ± 0.196 | 0.367 ± 0.243 |
| ERM | 0.277 | 0.256 |

Lesion masking removes the shortcut only when it lies outside the lesion; inside, masking alone falls to the ERM level, while the
class-conditional constraint (mask_cmc, arms a, b) keeps most of its effect. CBDebug is location-independent but weak and
unstable. Versus CBDebug: outside, all four arms beat it (Δ +0.200 … +0.257, Holm CIs above 0); inside, none after Holm
(b +0.139, Holm p 0.130; a +0.123, Holm p 0.158) — descriptive.

**New arm v7L on CBDebug (branch `claude/arm-v3`, 2026-12-06).** PanDerm-Large frozen, [lesion-masked ‖ ring zoom], D4,
within-class LEACE (recipe frozen on PanDerm validation): own test AUROC 0.715 vs 0.498 (+0.217 [0.145, 0.292], Holm p 0.0005,
**beaten**; +0.135 over the published 0.580). Location test: with the registered disc-only flag v7L fails (0.405 / 0.353); the
location sets are trap sets whose own artifacts reverse at test (no disc: v7 0.48 vs 0.71 own test). With all training artifact
flags (disc + trap labels, as on the own test): outside 0.616 (+0.268 [0.157, 0.370], Holm 0.0005, beaten), inside 0.511
(+0.144 [0.011, 0.261], raw p 0.036, Holm 0.145 — same pattern as arm b). Earlier v3 (unmasked view) failed both and is superseded.

## P23 — Pewton, Cassidy, Kendrick & Yap, CMPB 2024 (dark-corner artifacts, DCA; ISIC + Fitzpatrick17k) — reproduced (documented micro-AUC variant); beaten on its own test; thesis location test

Code `scripts/replication/p23_pewton/` (README: every paper / code choice, the pre-registered gate, deviations); results
`results/replication/pewton/`. Setting = the paper's own: the released DCA split-balanced CSVs (train 2,756 + 2,756, val
307 + 307, real-DCA test sets small / medium / large / other, 4,124 images), their `res_crop` 224 preprocessing, their
synthetic DCA operators and the group's released 2022 DCA masks (realistic DCA = `augment_dca(…, 'erode')`), InceptionResNetV2
from scratch (their training code is not released: paper Sec. 3.3 + Keras defaults). Data rebuilt completely (10,025 ISIC
images; all 220 Fitzpatrick17k images from a Kaggle mirror, the source URLs being dead). Admitted under the author's relaxed
venue rule (solid journals) and approximate-rebuild rule.

**Reproduction (5 seeds per model; the paper reports single runs, so the gate — registered before any run — is "paper value
inside our 5-seed 95% interval" for accuracy and AUC of the clean and the realistic-DCA model on the full DCA test set):**
faithful run: clean acc 0.550 ± 0.016 (paper 0.57), clean AUC 0.684 ± 0.020 (0.61, outside), realistic acc 0.624 ± 0.049
(0.61), realistic AUC 0.700 ± 0.028 (0.66) → miss on one check. **One documented variant:** their README reports every metric
as "Micro-Average" (AUC over the flattened one-hot softmax outputs); with that AUC: clean 0.610 ± 0.012 (paper 0.61),
realistic 0.682 ± 0.043 (0.66) → **all four checks inside → reproduced (variant)**. Large-DCA set: clean acc 0.501 ± 0.002
(paper 0.51), TNR ≈ 0, as in the paper.

**Our arms on Pewton's own test** (vs the realistic-DCA model, 5 seeds; paired image bootstrap × seeds, 10,000; Holm over b, c):
AUROC b (DINOv2 @518 lesion-masked + mask_cmc) 0.802 vs 0.700 (+0.102, CI low 0.077), c (U-MtE) 0.804 (+0.104, 0.079); on the
large-DCA set b 0.816 vs 0.679 (+0.137), c 0.822 (+0.143); accuracy and macro-F1 likewise, all Holm p ≤ 0.006 → **beaten**.
Caveat: unmasked DINOv2 ERM also beats their from-scratch CNN (+0.088 AUROC), so most of this margin is the pretrained backbone;
the thesis-specific gain is on large DCA (masking / U-MtE +0.03 to +0.05 accuracy over ERM).

**Thesis location test inside Pewton's environment** (black disc, 27 px, outside ≤ 0.02 / inside ≥ 0.95 lesion overlap;
train_corr → reversed test; competitor = their realistic-DCA recipe, 5 seeds per variant; reversed-test AUROC):

| arm | disc outside the lesion | disc inside the lesion |
|---|---|---|
| b DINOv2 masked + mask_cmc | **0.801** vs 0.526 (+0.274, CI low 0.177, Holm p < 0.001) | **0.716** vs 0.462 (+0.254, CI low 0.162, Holm p < 0.001) |
| c U-MtE | 0.803 (+0.277, p < 0.001) | 0.370 (−0.092, Holm p 0.057) |
| ROI masking alone | 0.799 | 0.379 |
| ERM (unmasked DINOv2) | 0.544 | 0.512 |

Outside the lesion, ROI masking alone removes the shortcut; inside, masking keeps it and collapses, U-MtE also fails, and only
mask_cmc keeps the reversed-test AUROC — the thesis' in-ROI result, now inside a second paper's own environment.

**New arm v7L on Pewton (branch `claude/arm-v3`, 2026-12-06).** Recipe frozen on PanDerm validation (PanDerm-Large frozen,
[lesion-masked ‖ ring zoom], D4, within-class LEACE). Own test: AUROC 0.807 vs 0.700 (+0.107 [0.082, 0.134]), accuracy 0.718 vs
0.624, macro-F1 0.716 vs 0.611, all Holm p ≤ 0.0003; large DCA +0.098 / +0.082 / +0.090 (Holm ≤ 0.0024) → **beaten**. Location
test: outside 0.777 vs 0.526 (+0.251 [0.153, 0.347]), **inside 0.693 vs 0.462 (+0.231 [0.140, 0.326])**, both Holm 0.0003 →
**beaten in both positions**; inside the lesion ROI masking alone (0.379) and U-MtE (0.370) collapse, v7L does not.

## P26 — Yan et al., Nature Medicine 2025 (PanDerm; BCN20000 9-class linear probe; natural in-ROI vignetting) — reproduced (weighted-AUPR variant); arm v7L beats it on their benchmark; after fixing the lesion leak in their split, never worse and better on 3 of 4 metrics (BACC, AUROC, AUPR), W-F1 no significant difference

Code `scripts/replication/p26_panderm/` (README: registration, every round in order, amendments, run notes); results
`results/replication/panderm/`. Setting = theirs: released PanDerm-Large weights, their `linear_eval.py`, their released
BCN20000 split (9,930 / 1,241 / 1,242). Chosen by the author as a paper with metrics on ISIC 2019 data; BCN20000 carries the
natural in-ROI vignetting shortcut found by our audit of the ISIC 2019 artifact masks (Wegley et al. 2026, CC BY-NC;
`scripts/replication/isic2019_artifacts/audit.py`, `results/replication/isic2019_artifacts/`: vignetting touching the lesion in
8.1 % of malignant vs 2.5 % of benign BCN images).

**Reproduction:** their code unmodified: W-F1 0.767, AUROC 0.956, BACC 0.647 inside the paper's CIs; AUPR inside with the
class-frequency-weighted average (0.842; their `metrics.py` uses macro, 0.751) → reproduced (documented variant).
**Finding:** their released split is lesion-leaky — 90.4 % of test images show a lesion that also has images in train. Added
check: 5 lesion-disjoint re-splits (StratifiedGroupKFold by lesion_id), their probe refitted with their own code on each.

**Arm v3** (round 5; superseded — see below) (frozen PanDerm encoder): [CLS ‖ mean patch token] averaged over the last 4 blocks, averaged over the 8
dihedral transforms, for the original ‖ lesion-masked view (shared lesion U-Net); class-balanced logistic regression; mask_cmc
mode and C per split on validation. Recipe chosen on validation only (worst margin over their probe on validation sets that are
never a test set), frozen before the test was scored once. Earlier arms (rounds 1–3: a, b, a2, a3, v2) did not beat PanDerm and
are reported in the README; a fine-tuning comparison (round 4) was stopped by the author after its gate (their fine-tuning
reproduced, weighted AUROC 0.985 vs paper 0.9765).

| setting | W-F1 | BACC | AUROC (weighted) | AUPR (weighted) |
|---|---|---|---|---|
| their split, v3 vs their probe (diff [95 % CI]) | 0.820 vs 0.767, +0.053 [0.030, 0.077] | 0.806 vs 0.647, +0.159 [0.111, 0.209] | 0.967 vs 0.951, +0.016 [0.010, 0.022] | 0.895 vs 0.842, +0.053 [0.037, 0.069] |
| their split, v3 vs the paper (95 % CI) | 0.820 vs 0.772 (0.750–0.795) | 0.806 vs 0.662 (0.616–0.708) | 0.967 vs 0.952 (0.944–0.960) | 0.895 vs 0.846 (0.825–0.867) |
| lesion-disjoint (5 re-splits, crossed bootstrap) | 0.655 vs 0.651, +0.004 [−0.012, 0.020] | 0.501 vs 0.409, +0.093 [0.043, 0.140] | 0.907 vs 0.901, +0.006 [0.001, 0.010] | 0.724 vs 0.701, +0.023 [0.012, 0.033] |

**v3 verdict (author's wording, 2026-12-06; superseded):** beats PanDerm on their benchmark (every metric significantly better, Bonferroni over
7 arms; above the upper end of every paper CI); after fixing the data leak in their split, never worse and better on 2 of 4
metrics (BACC, AUPR; AUROC better only before multiplicity adjustment), W-F1 tied.

**v3 superseded (2026-12-06).** In CBDebug's location test v3 learned the synthetic disc both outside and inside the lesion
(reversed AUROC 0.35 / 0.32): its unmasked full-image view lets non-ROI artifacts in. Rounds 6–8 (README) replaced it:
**arm v7L** = PanDerm-Large frozen, [lesion-masked full frame ‖ ring zoom (square crop around the lesion box, 15 % margin)],
last-4-block CLS+mean, D4 TTA, within-class LEACE erasure of the training artifact flags (replacing mask_cmc), class-balanced logistic regression. Views chosen on PanDerm validation only.

| setting | W-F1 | BACC | AUROC (weighted) | AUPR (weighted) |
|---|---|---|---|---|
| their split, v7L vs their probe (diff [95 % CI]) | 0.814 vs 0.767, +0.048 [0.024, 0.073] | 0.804 vs 0.647, +0.157 [0.099, 0.214] | 0.967 vs 0.951, +0.016 [0.009, 0.022] | 0.892 vs 0.842, +0.050 [0.032, 0.068] |
| their split, v7L vs the paper (95 % CI) | 0.814 vs 0.772 (0.750–0.795) | 0.804 vs 0.662 (0.616–0.708) | 0.967 vs 0.952 (0.944–0.960) | 0.892 vs 0.846 (0.825–0.867) |
| lesion-disjoint (5 re-splits) | 0.654 vs 0.651, +0.003 [−0.016, 0.024] | 0.516 vs 0.409, +0.108 [0.036, 0.179] | 0.910 vs 0.901, +0.009 [0.005, 0.014] | 0.734 vs 0.701, +0.033 [0.017, 0.047] |

**Verdict (v7L):** beats PanDerm on their benchmark (all four metrics significant after Bonferroni over the 9 arms tried; above the
upper end of every paper CI); after fixing the data leak in their split, never worse and better on 3 of 4 metrics (BACC, AUROC,
AUPR, all significant after adjustment), W-F1 no significant difference. **Location test** (their split, malignant vs benign, disc; v7L vs their probe refitted on
the disc data): reversed AUROC outside 0.892 vs 0.520 (+0.372 [0.340, 0.404]), inside 0.854 vs 0.377 (+0.478 [0.443, 0.510]); BACC
and W-F1 also significant (Holm p < 0.001) → **beaten in both positions**; clean AUROC 0.932 / 0.919 vs 0.870 / 0.854.

## P27 — Confirmatory test of arm v7L on PAD-UFES-20 (smartphone clinical images, CC BY 4.0; registered before download)
`scripts/replication/p27_padufes/` (README: registration and results); `results/replication/padufes/`. Frozen v7L vs PanDerm-Large's
linear probe (their code), patient-disjoint 70/15/15 split (seed 0), test scored once on all 2,298 images. An earlier run on 1,505
images (incomplete download) is kept for reference in `partial_1505/`; nothing was changed between runs.
**Own test (6 classes): no significant difference** — W-F1 0.710 vs 0.683 (+0.027 [−0.019, 0.073]), BACC 0.613 vs 0.579, AUROC 0.900 vs 0.900, AUPR
0.765 vs 0.762; no metric worse. **Location test: beaten in both positions** (Holm p < 0.001): reversed AUROC outside 0.832 vs
0.567 (+0.265 [0.223, 0.309]), inside 0.828 vs 0.546 (+0.282 [0.238, 0.327]); clean AUROC equal (~0.89).
