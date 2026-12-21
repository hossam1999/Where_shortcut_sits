# P4 supplementary paired degradation analysis (POST HOC, EXPLORATORY) — T4-9-Z vs WZ, BCN nine-class disc stress test
Saved P4 predictions only; original P4 bootstrap (crossed re-split × lesion; 10,000 draws; seed 20261221; equal split means over rs0–rs4).
Preflight reproduced every published value exactly. Protocol and script were hashed before any interval was computed.

| Model | Clean wF1 | Inside | Outside | Worst | Degradation | Reduction vs WZ | Paired 95 % CI |
|---|---|---|---|---|---|---|---|
| T4-9-Z | 0.6758 | 0.6714 | 0.6742 | 0.6714 (inside) | 0.0044 | **+0.0265** | **[+0.0048, +0.0492]** |
| WZ | 0.6752 | 0.6443 | 0.6601 | 0.6443 (inside) | 0.0309 | — | — |

- Main endpoint, Drop(WZ) − Drop(T4-9-Z): +0.026505, 95 % CI [0.004832, 0.049155]. All 10,000 draws usable; 58 draws ≤ 0, 9,942 ≥ 0.
- The interval excludes zero. Relative reduction is 85.8 % (descriptive only).
- Per split (reduction): rs0 +0.036, rs1 +0.061, rs2 +0.000, rs3 +0.013, rs4 +0.020. All five are ≥ 0, but rs2 is essentially nil.

Clean differences (T4-9-Z − WZ, 95 %):
- wF1 +0.0005 [−0.0065, 0.0075]
- BACC +0.0008 [−0.028, 0.051]
- macro-F1 +0.0008 [−0.030, 0.049]
- melanoma recall +0.0008 [−0.020, 0.018]
- SCC recall −0.0047 [−0.083, 0.077]

The smaller drop is **not** explained by worse clean performance: clean scores are essentially equal, and worst-position wF1 is +0.027 [0.004, 0.051].

Secondary degradation reductions (WZ − T4-9-Z; 95 % / Bonferroni-6 simultaneous):
| Contrast | T4-9-Z drop | WZ drop | Reduction | 95 % CI | Bonferroni-6 CI |
|---|---|---|---|---|---|
| Inside wF1 | 0.0044 | 0.0309 | +0.0265 | [0.0047, 0.0500] | [−0.0012, 0.0583] |
| Outside wF1 | 0.0016 | 0.0152 | +0.0136 | [0.0014, 0.0266] | [−0.0026, 0.0315] |
| Worst BACC | 0.0066 | 0.0177 | +0.0110 | [−0.0130, 0.0352] | [−0.0224, 0.0437] |
| Worst macro-F1 | 0.0096 | 0.0411 | +0.0315 | [−0.0022, 0.0680] | [−0.0149, 0.0775] |
| Worst melanoma recall | 0.0044 | 0.0103 | +0.0059 | [−0.0032, 0.0160] | [−0.0064, 0.0195] |
| Worst SCC recall | 0.0140 | 0.1628 | **+0.1488** | [0.0342, 0.2711] | **[0.0089, 0.3179]** |

Reading:
- On the defined synthetic disc artefact, T4-9-Z loses less weighted F1 than its matched clean classifier, and the gain is not paid for in clean performance.
- The largest component is SCC recall: WZ drops 0.163, T4-9-Z drops 0.014. This is the only secondary contrast that survives Bonferroni.
- The remaining secondary contrasts are positive in point estimate but their simultaneous intervals include zero. That is not evidence of equivalence.

Limitations:
- Post hoc and exploratory.
- One synthetic disc artefact and its two placements; no generalisation to natural artefacts.
- Feasible marked test rows only; intervals condition on the five re-splits and fitted models.
- rs2 shows no reduction.
