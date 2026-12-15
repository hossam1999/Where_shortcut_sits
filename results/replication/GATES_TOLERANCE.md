# Reproduction gates at 0.03 and 0.05 (A38; unrounded values; no result changes)

Updated 2026-12-15: the first two tables cover P2–P8 (machines 1–2); the section **Later papers (A44–A70)** covers P6b, P6c, P9,
P9c, P11, P16, P23 and P26. P1 keeps its ±1 SD rule (preliminary, one seed).

The tolerance was widened from 0.03 to 0.05 by the author on 2026-11-20, **after the first gate results**, for every paper alike (P2–P8; P1 keeps its ±1 SD rule). Values are read unrounded from the committed result files.

| paper | method | metric | ours | published | gap | passes at 0.03 | passes at 0.05 | source |
|---|---|---|---|---|---|---|---|---|
| P2 Pahde 2025 | RR-ClArC (A18) | biased-test accuracy | 0.523885 | 0.760 | 0.236115 | no | no | `pahde/p2_reproduction_a18.csv` |
| P3 Bassi 2024 | released COVIDIsNet.pt, primary test (A9) | deceiving macro-F1 | 0.223012 | 0.773 | 0.549988 | no | no | `isnet/covidisnet_check.csv` |
| P3 Bassi 2024 | released COVIDIsNet.pt, size-matched test (A9) | deceiving macro-F1 | 0.259983 | 0.773 | 0.513017 | no | no | `isnet/covidisnet_check.csv` |
| P4 Saab 2022 | Binary-ERM (3 trap sets) | robust AUROC | 0.363234 | 0.359 | 0.004234 | yes | yes | `saab/p4_gate_seg_pil.csv` |
| P4 Saab 2022 | Seg-ERM (3 trap sets) | robust AUROC | 0.646773 | 0.727 | 0.080227 | no | no | `saab/p4_gate_seg_pil.csv` — A31 rerun; also misses the notebook value 0.772 |
| P5 R2R (step 1) | released Vanilla, ch test | accuracy | 0.838137 | 0.895 | 0.056863 | no | no | `r2r/step1.csv` |
| P5 R2R (step 1) | released Vanilla, ch test | macro-F1 | 0.772320 | 0.821 | 0.048680 | no | yes | `r2r/step1.csv` |
| P5 R2R (step 1) | released Vanilla, clean test | accuracy | 0.833004 | 0.895 | 0.061996 | no | no | `r2r/step1.csv` |
| P5 R2R (step 1) | released Vanilla, clean test | macro-F1 | 0.769040 | 0.821 | 0.051960 | no | no | `r2r/step1.csv` |
| P5 R2R (step 1) | released Vanilla, attacked test | accuracy | 0.552310 | 0.356 | 0.196310 | no | no | `r2r/step1.csv` |
| P5 R2R (step 1) | released Vanilla, attacked test | macro-F1 | 0.622479 | 0.390 | 0.232479 | no | no | `r2r/step1.csv` |
| P6 Yan 2023 (EPVT) | ERM, bias 1, 5 seeds | AUROC | 0.667727 | 0.653 | 0.014727 | yes | yes | `epvt/A34_gate.json` — target digitised (±≈0.005) |
| P6 Yan 2023 (EPVT) | EPVT (A36), bias 1, 5 seeds | AUROC | 0.696288 | 0.746 | 0.049712 | no | yes | `epvt/A34_gate.json` — target digitised (±≈0.005) |
| P7 Dreyer 2024 (RR-ClArC) | RR-ClArC vgg16 | biased-test accuracy | 0.531386 | 0.570 | 0.038614 | no | yes | `rrclarc/p7/vgg16_summary.csv` |
| P7 Dreyer 2024 (RR-ClArC) | RR-ClArC resnet18 | biased-test accuracy | 0.713383 | 0.712 | 0.001383 | yes | yes | `rrclarc/p7/resnet18_summary.csv` |
| P7 Dreyer 2024 (RR-ClArC) | RR-ClArC efficientnet_b0 | biased-test accuracy | 0.728385 | 0.756 | 0.027615 | yes | yes | `rrclarc/p7/efficientnet_b0_summary.csv` |
| P8 Wu 2023 (DISC) | ERM, 5 trap sets | AUROC | 0.507410 | 0.364 | 0.143410 | no | no | `disc/gate.json` |
| P8 Wu 2023 (DISC) | DISC, 5 trap sets | AUROC | 0.489418 | 0.551 | 0.061582 | no | no | `disc/gate.json` |

**Gate verdicts (registered combination rule per paper):**

| paper | rule | at 0.03 | at 0.05 |
|---|---|---|---|
| P2 Pahde 2025 | RR-ClArC | not reproduced | not reproduced |
| P3 Bassi 2024 | A9 check (either variant) | not reproduced | not reproduced |
| P4 Saab 2022 | both | not reproduced | not reproduced |
| P5 R2R (step 1) | every number | not reproduced | not reproduced |
| P6 Yan 2023 (EPVT) | both | not reproduced | reproduced |
| P7 Dreyer 2024 (RR-ClArC) | per architecture | vgg16 no, resnet18 yes, efficientnet_b0 yes | vgg16 yes, resnet18 yes, efficientnet_b0 yes |
| P8 Wu 2023 (DISC) | both | not reproduced | not reproduced |

Descriptive published-number row (P8 table): **CBDebug (Enouen & Galhotra, ICLR 2026) 0.580 ± 0.116** on the same Bissoto trap sets — *not reproduced: no ISIC code released*.

P6 note: the EPVT gap (0.049712) is inside 0.05 by less than the digitisation uncertainty of the published figure (±≈0.005); the pass is stated with that caveat.

## Later papers (A44–A70)

Same 0.05 tolerance (also reported at 0.03) unless the registration fixed a different rule for that paper, stated per row.
Values from the committed gate files; three decimals where the source file rounds.

| paper | method | metric | ours | published | gap | passes at 0.03 | passes at 0.05 | source |
|---|---|---|---|---|---|---|---|---|
| P6b PLDG, IEEE TMI 2025 | released trainer, bias 1, 5 seeds | test AUROC | 0.595 (SD 0.026) | 0.714 | −0.119 | no | no | `pldg/gate.md` (A56 checklist clean; bias 0.9 not run) |
| P6b PLDG (A58, exploratory) | authors' recovered protocol, 2 of 5 seeds (A61) | test AUROC | 0.571 | 0.714 | −0.143 | — | — | `pldg/a58/`; no reading applied |
| P6c PLDG | calibrated paper-version re-implementation, 5 seeds | test AUROC | 0.5931 (SD 0.0085) | 0.714 | −0.1209 | no | no | `pldg_p6c/gate.md` |
| P9 SilverLining, WACV 2026 | released defaults, pnu_spatial (Spatial), 3 seeds | counter-half AUROC | 0.275715 | 0.93 | −0.654285 | no | no | `silverlining/gates.csv` |
| P9 SilverLining | released defaults, pnu_spectral (Spectral), 3 seeds | counter-half AUROC | 0.705887 | 0.97 | −0.264113 | no | no | `silverlining/gates.csv` |
| P9 SilverLining | released defaults, pnu_both (Both), 1 seed (futility, A59) | counter-half AUROC | 0.000830 | 0.94 | −0.939170 | no | no | `silverlining/gates.csv` |
| P9 SilverLining | paper settings (A49), pnu_spatial / pnu_spectral / pnu_both | counter-half AUROC | 0.031219 / 0.581753 / 0.008737 | 0.93 / 0.97 / 0.94 | −0.899 / −0.388 / −0.931 | no | no | `silverlining/gates.csv` |
| P9 SilverLining | paper-version cleaning (A52), pnu_spectral / pnu_both, 1 seed (futility) | counter-half AUROC | 0.536847 / 0.002665 | 0.97 / 0.94 | −0.433 / −0.937 | no | no | `silverlining/gates.csv` |
| P9c SilverLining | calibrated re-implementation, pnu_spatial / pnu_spectral, 1 seed (futility); pnu_both not run | counter-half AUROC | 0.000 / 0.571 | 0.93 / 0.97 | −0.930 / −0.399 | no | no | `silverlining_p9c/gate.md` |
| **P11 Kina & Petersen, MICCAI 2026 MLMI** | DCSM, 10 runs, their code | misaligned AUROC | 0.885 | 0.890 | −0.005 | **yes** | **yes** | `kina/gate.md` (aligned 0.772 vs 0.773; fairness 0.824 vs 0.828) |
| P16 CBDebug, ICLR 2026 | 15 runs (5 splits × 3 seeds) | test AUROC | 0.497585 (SD 0.110) | 0.580 ± 0.116 | −0.082 | no | no | `cbdebug/cbdebug_summary.csv`; **rule applied: within the paper's reported SD → reproduced\*** |
| P23 Pewton, CMPB 2024 | InceptionResNetV2, 5 seeds; rule: paper value inside our 95 % interval | clean / realistic acc and AUC | AUC 0.684 (standard) / 0.610 (micro) clean; 0.700 / 0.682 realistic | 0.61 / 0.66 | — | — | — | `pewton/gate.md` (standard AUC: clean outside → not reproduced); `pewton/gate_variant_micro_auc.md` (micro-AUC: all inside → reproduced\*) |
| P26 PanDerm, Nat. Med. 2025 | their code, BCN20000 probe; rule: inside the paper's 95 % CI | W-F1 / BACC / AUROC / AUPR | 0.767 / 0.647 / 0.956 / 0.842 (weighted; macro 0.751) | 0.772 [0.750, 0.795] / 0.662 [0.616, 0.708] / 0.952 [0.944, 0.960] / 0.846 [0.825, 0.867] | — | — | — | `scripts/replication/p26_panderm/README.md`, `panderm/STATUS.txt`; **reproduced\* only with weighted AUPR** |

**Gate verdicts (later papers):** P6b not reproduced; P6c not reproduced; P9 not reproduced (every configuration and setting);
P9c not reached; **P11 reproduced** (also within 0.03); P16 reproduced\* (paper-SD rule; the gap would fail 0.05); P23
reproduced\* (micro-AUC variant); P26 reproduced\* (weighted-AUPR variant). The asterisk marks a reproduction that depends on a
documented variant or a non-0.05 rule; the manuscript's statement governs how it is reported.
