# P27 — Confirmatory test of arm v7L on PAD-UFES-20 (registered 2026-12-06 before any download; author's request)

**Purpose.** One confirmatory test of the frozen arm v7L (scripts/replication/arm_v3/armv7l.py, frozen on PanDerm validation data)
on a skin dataset that none of our choices has seen: PAD-UFES-20 (Pacheco et al., Data in Brief 2020; Mendeley Data zr7vgbcyr2,
CC BY 4.0): 2,298 smartphone clinical close-ups (not dermoscopy), 6 classes (ACK, BCC, MEL, NEV, SCC, SEK), patient / lesion ids.
Competitor: PanDerm-Large's linear probe (their code), which PanDerm reports on PAD (Nature Medicine 2025, Extended Data Table 26,
100 % data): W-F1 0.758 (0.720–0.796), AUROC 0.931 (0.914–0.947), BACC 0.710 (0.644–0.776), AUPR 0.844 (0.812–0.876).
Nothing below is changed after the data are seen.

## Data
Images resized once to 512 px (longer side; aspect kept) on download, original archives deleted (disk). Lesion ROI = the shared
lesion U-Net (HAM10000-trained; unchanged, applied to the 224-squashed image as everywhere). **Split:** patient-disjoint
(StratifiedGroupKFold by patient_id, labels stratified), 70 / 15 / 15 train / val / test, seed 0 — PanDerm's PAD split is not
released. Artifact flags for v7L: none are annotated in PAD (v7L then runs without an eraser), except in the location test.

## Comparison (own test)
- **v7L**: armv7l.features + armv7l.fit unchanged (C on validation by mean(W-F1, BACC, AUROC)); test scored once.
- **Their probe**: `train_linear_probe` (cost D·C/100) on their LP feature (last-block CLS, their preprocessing), train only.
- Paired image bootstrap (10,000) of W-F1, BACC, weighted one-vs-rest AUROC, weighted AUPR (v7L − probe).
- **Beaten** = the programme rule: W-F1, BACC and AUROC 95 % CIs above 0 and no metric significantly worse.
- Also reported (descriptive): v7L against PanDerm's published PAD numbers (their split differs).

## Location test
Thesis protocol, binary task (malignant = BCC, MEL, SCC vs benign = ACK, NEV, SEK — ACK is premalignant and counted benign as in
the PAD paper's cancer / non-cancer grouping): disc 12 % of image width placed by wtss.synthetic on the U-Net mask, outside
(overlap <= 0.02) / inside (>= 0.95), feasible images only; presence train_corr (train) / test_rev (val, test), seed 0; v7L with
the disc flag vs their probe refitted on the same images; reversed-test AUROC (primary), BACC, W-F1; paired bootstrap; Holm over
the two variants; clean test reported.

## Results (registered run on all 2,298 images, 2026-12-07 03:47 UTC; `results/replication/padufes/`)
Split: train 1,608 / val 345 / test 345 images (964 / 204 / 205 patients). An earlier run on 1,505 images (the mirror download had
silently failed for 793 images) is kept in `results/replication/padufes/partial_1505/`; nothing was changed between the runs.
**Own test (6 classes): not beaten — tied.** v7L vs their probe: W-F1 0.710 vs 0.683 (+0.027 [−0.019, 0.073]), BACC 0.613 vs
0.579 (+0.035 [−0.045, 0.116]), AUROC 0.900 vs 0.900 (+0.000 [−0.015, 0.016]), AUPR 0.765 vs 0.762 (+0.003 [−0.026, 0.034]);
no metric significantly worse. (PanDerm's published PAD values, other split: 0.758 / 0.710 / 0.931 / 0.844.)
**Location test (malignant vs benign; disc): beaten in both positions on all three metrics (Holm p < 0.001).** Reversed-test AUROC
outside 0.832 vs 0.567 (+0.265 [0.223, 0.309]), inside 0.828 vs 0.546 (+0.282 [0.238, 0.327]); BACC / W-F1 +0.21 to +0.22. Clean
test AUROC equal (v7L 0.893 / 0.888 vs probe 0.893 / 0.890).
