[Overview](README.md) · [Structure](STRUCTURE.md) · [Experiments](EXPERIMENTS.md) · [Reuse](REUSE.md)

# 2 · Findings and limits

**Evidence snapshot** · [a1c82cb98e56b567ed3cf8071870415831613b20](https://github.com/hossam1999/Where_shortcut_sits/tree/a1c82cb98e56b567ed3cf8071870415831613b20)  
The benchmark tables summarize repository results. The PAD loss and CBDebug contrast tables are exploratory recalculations from archived scores. No new models were trained for this plan.

## A. Reproduction and improvement on BCN20000

[Yan et al., Nature Medicine 2025](https://www.nature.com/articles/s41591-025-03747-y) studied a foundation model across many tasks. This comparison concerns its **nine-class linear probe**. Both pipelines use the same PanDerm-Large encoder.

| Released split | Published | Reproduced probe¹ | v7L |
|---|---:|---:|---:|
| Weighted F1 | 0.772 | 0.767 | 0.814 |
| Balanced accuracy | 0.662 | 0.647 | 0.804 |
| AUROC | 0.952 | 0.951 | 0.967 |
| AUPR | 0.846 | 0.842 | 0.892 |

¹ The paired evaluator uses class-frequency-weighted AUROC and AUPR. The original evaluation run logged AUROC 0.956 and macro AUPR 0.751. The AUPR match requires weighted averaging. Report both variants. The released CSV uses an 80/10/10 split, while the repository notes a different paper description.

The original branch reports that **1,123 of 1,242 test images** share lesion identity with training images. Independently reconstruct that count from the source manifest. All four adjusted differences favor v7L on the released split, but lesion identity overlap restricts what this can show about new lesions.

[Reproduction details](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/scripts/replication/p26_panderm/README.md) · [Paired scores and intervals](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/results/replication/panderm/round7/comparison_v7l.csv) · [Original decision](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/results/replication/panderm/round7/verdict_v7l.json)

## B. Five lesion-disjoint splits

| PanDerm pipeline | Weighted F1 | Balanced accuracy | Weighted AUROC | Weighted AUPR |
|---|---:|---:|---:|---:|
| Published probe refitted locally | 0.651 | 0.409 | 0.901 | 0.701 |
| Original features and balanced classifier | 0.617 | 0.494 | 0.895 | 0.695 |
| Masked features and balanced classifier | 0.607 | 0.501 | 0.886 | 0.681 |
| Masked features and CMC | 0.604 | 0.504 | 0.885 | 0.678 |
| v7 | **0.656** | 0.511 | **0.911** | **0.735** |
| v7L | 0.654 | **0.516** | 0.910 | 0.734 |

| v7L minus original probe | Mean difference | Repository adjusted interval |
|---|---:|---:|
| Weighted F1 | +0.003 | [−0.023, +0.032] |
| Balanced accuracy | +0.108 | [+0.020, +0.209] |
| Weighted AUROC | +0.009 | [+0.002, +0.016] |
| Weighted AUPR | +0.033 | [+0.012, +0.054] |

**Interpretation.** The full original rule required a positive adjusted weighted F1 difference among other criteria. It failed here. The balanced head alone improves balanced accuracy by 8.5 percentage points versus 10.8 for the full pipeline. Previous variants used different validation objectives. Treat these rows as complete pipelines. The very small v7L–v7 differences require paired predictions before drawing inferences. The existing bootstrap resampled images within splits. Repeat uncertainty estimation at lesion level.

[Earlier solutions](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/results/replication/panderm/lesion_split/comparison_lesion_split.csv) · [v7](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/results/replication/panderm/round7/comparison_v7.csv) · [v7L](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/results/replication/panderm/round7/comparison_v7l.csv)

## C. The location finding

![Reversed-test masking benefit declines across 18 overlap bins covering four cohorts](figures/overlap.svg)

On frozen DINOv2, benefit decreased at each successive bin in all four cohorts. The reported slope tests have Holm-adjusted p = 0.0004 per cohort. The tests concern the slopes, not each adjacent pair. The bins contain different images, so the curves do not establish a universal threshold. Treat the capsule results as descriptive given sample limitations.

| Cohort | Lowest-overlap gain | Highest-overlap gain | Slope per 10 percentage points |
|---|---:|---:|---:|
| Dermoscopy | +0.124 | −0.086 | −0.0235 |
| Thyroid | +0.336 | +0.116 | −0.0250 |
| Ovary | +0.293 | +0.109 | −0.0205 |
| Capsule | +0.465 | +0.032 | −0.0489 |

Controlled synthetic ruler results support the mechanism. Moving the ruler from outside to inside changed masking gain from +0.184 to −0.129. Neutral-paste controls also produced substantial effects. The excess over neutral paste was clearly resolved only in dermoscopy and thyroid. Keep the controls adjacent to this claim.

[Bin data and slope estimates](https://github.com/hossam1999/Where_shortcut_sits/tree/a1c82cb98e56b567ed3cf8071870415831613b20/results/round4/dose_response) · [Original study](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/manuscript_bmc/manuscript.tex)

## D. What the external PAD evaluation adds

![The probe lost about 0.34 AUROC and v7L about 0.06 when the synthetic disc reversed](figures/pad-loss.svg)

| Disc placement | Probe clean → reversed | v7L clean → reversed | Reduction in AUROC loss [95% interval] |
|---|---|---|---|
| Inside | 0.890 → 0.546 | 0.888 → 0.828 | +0.284 [0.240, 0.330] |
| Outside | 0.893 → 0.567 | 0.893 → 0.832 | +0.266 [0.223, 0.312] |

For each fixed model, subtract reversed-test AUROC from clean-test AUROC. Subtract v7L loss from probe loss. The inside-minus-outside difference in this protection is +0.018 [−0.006, +0.043]. The data support protection in both positions. They do not resolve a larger advantage inside.

The separate unedited six-class task yielded weighted F1 0.710 versus 0.683, with no clear difference. There were no artifact flags for erasure in that task. PAD used a refitted classifier on a patient-separated split. The synthetic result cannot substitute for evidence on naturally occurring artifacts.

[PAD protocol](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/scripts/replication/p27_padufes/README.md) · [Archived predictions](https://github.com/hossam1999/Where_shortcut_sits/tree/a1c82cb98e56b567ed3cf8071870415831613b20/results/replication/padufes)

## E. The competing explanation on CBDebug

| PanDerm-backed contrast | Mean AUROC change | Nominal 95% interval |
|---|---:|---:|
| v7L − v7, original task | −0.0026 | [−0.0143, +0.0093] |
| v7L − v7, inside, disc flag only | +0.0008 | [−0.0006, +0.0023] |
| v7L − v7, outside, disc flag only | −0.0183 | [−0.0317, −0.0016] |
| v7L all flags − disc only, inside | +0.1583 | [+0.1378, +0.1795] |
| v7L all flags − disc only, outside | +0.2113 | [+0.1814, +0.2404] |

Additional flags moved inside AUROC from 0.353 to 0.511, still close to chance. The outside change was 0.405 to 0.616. The strongest missing control is v7 with the same full flags. Keep PanDerm and BioMedCLIP results separate.

**How the two exploratory checks were computed.** Use 10,000 paired bootstrap draws with seed 20261215, processing the CBDebug original, location and PAD tasks in sequence. For CBDebug resample the five splits and shared image identities independently, calculate within-split AUROC and average with split weights. For PAD pair 323 feasible images across placements and resample groups inferred from the first numeric PAT filename field. Verify those patient IDs against metadata. Intervals condition on the fitted models and have no multiplicity correction. Earlier tunable pipelines used reversed validation on the synthetic tests. New comparisons should use clean validation.

[CBDebug setup](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/scripts/replication/p16_cbdebug/README.md) · [Archived score files](https://github.com/hossam1999/Where_shortcut_sits/tree/a1c82cb98e56b567ed3cf8071870415831613b20/results/replication/cbdebug) · [Encoder-matched controls](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/docs/V7L_ENCODER_FOLLOWUP.md)
