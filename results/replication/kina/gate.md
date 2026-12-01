# P11 — gate (A62; P11 machine)

Their code (`f88bddb`, unchanged), frozen MedImageInsight features, 75 epochs, batch 64, 10 final runs (seeds 42–51); DCSM = `dataset_score_matching`, fairness selection, 50 GPSampler trials on validation; ERM* = `standard`, BCE selection. Each test set = 50 images. Means over runs with crossed run × image bootstrap 95 % CIs (10,000). Gate: |DCSM misaligned mean − 0.890| ≤ 0.05.

| method | runs | aligned AUROC [CI] (paper) | **misaligned AUROC** [CI] (paper) | fairness score [CI] (paper) |
|---|---|---|---|---|
| DCSM | 10 | 0.772 [0.626, 0.901] (0.773) | **0.885 [0.778, 0.963] (0.890)** | 0.824 [0.724, 0.905] (0.828) |
| ERM* | 10 | 0.921 [0.812, 0.999] (0.898) | **0.694 [0.537, 0.836] (0.642)** | 0.792 [0.673, 0.884] (0.749) |

**Gate: DCSM misaligned mean 0.885 vs 0.890 → gap -0.005 → PASS** (within 0.03: yes).
Benchmark check (no gate): ERM* misaligned 0.694 vs 0.642, aligned 0.921 vs 0.898.

Scores = their fp16 logits (their Trainer runs `precision="16-mixed"`, matmul precision "high" — their settings); their logged AUROCs are reproduced exactly from the per-image files. Fairness here = harmonic mean of the two AUROCs; their logged fairness (computed on fp16-quantised probabilities, with ties) is shown beside.

Per run (aligned / misaligned / fairness):

- DCSM run 1 (seed 42): 0.760 / 0.894 / 0.822 (their logged fairness 0.822)
- DCSM run 2 (seed 43): 0.781 / 0.877 / 0.826 (their logged fairness 0.826)
- DCSM run 3 (seed 44): 0.784 / 0.874 / 0.826 (their logged fairness 0.826)
- DCSM run 4 (seed 45): 0.776 / 0.877 / 0.823 (their logged fairness 0.823)
- DCSM run 5 (seed 46): 0.797 / 0.858 / 0.826 (their logged fairness 0.826)
- DCSM run 6 (seed 47): 0.784 / 0.878 / 0.829 (their logged fairness 0.829)
- DCSM run 7 (seed 48): 0.782 / 0.882 / 0.829 (their logged fairness 0.828)
- DCSM run 8 (seed 49): 0.763 / 0.901 / 0.826 (their logged fairness 0.825)
- DCSM run 9 (seed 50): 0.725 / 0.917 / 0.810 (their logged fairness 0.810)
- DCSM run 10 (seed 51): 0.771 / 0.890 / 0.826 (their logged fairness 0.826)
- ERM* run 1 (seed 42): 0.922 / 0.699 / 0.795 (their logged fairness 0.795)
- ERM* run 2 (seed 43): 0.918 / 0.685 / 0.785 (their logged fairness 0.785)
- ERM* run 3 (seed 44): 0.920 / 0.700 / 0.795 (their logged fairness 0.795)
- ERM* run 4 (seed 45): 0.920 / 0.696 / 0.792 (their logged fairness 0.792)
- ERM* run 5 (seed 46): 0.922 / 0.698 / 0.794 (their logged fairness 0.794)
- ERM* run 6 (seed 47): 0.920 / 0.694 / 0.791 (their logged fairness 0.791)
- ERM* run 7 (seed 48): 0.923 / 0.694 / 0.793 (their logged fairness 0.793)
- ERM* run 8 (seed 49): 0.922 / 0.693 / 0.791 (their logged fairness 0.791)
- ERM* run 9 (seed 50): 0.923 / 0.691 / 0.791 (their logged fairness 0.790)
- ERM* run 10 (seed 51): 0.923 / 0.694 / 0.793 (their logged fairness 0.793)
