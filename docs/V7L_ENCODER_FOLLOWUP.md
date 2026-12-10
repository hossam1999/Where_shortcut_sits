# v7L with the comparator encoder

This follow-up uses the original benchmark splits, artifact flags and comparison metrics where available. The encoder-matched arms freeze the comparator's visual representation and apply the two v7L ROI views, eight-way flip and rotation averaging, within-class LEACE, and a balanced logistic head. For CNNs and BioMedCLIP, the views use the encoder's native pooled image representation. EPVT uses the representation passed to its classifier during the prompted inference pass.

| Benchmark | Encoder | Status at this snapshot |
|---|---|---|
| PanDerm, BCN20000 | PanDerm-Large, shared with the published linear probe | Already reported in [replication results](REPLICATION_RESULTS.md). |
| PAD-UFES-20 | PanDerm-Large, shared with the linear probe | Already reported in [replication results](REPLICATION_RESULTS.md). |
| Dreyer, ISIC 2019 | Released vanilla ResNet-18, with PanDerm-Large as a separate arm | Rebuilt validation and test IDs and labels matched the archived RR-ClArC rows. The released vanilla checkpoint reproduced the archived clean and attacked accuracies, 0.8164 and 0.5574. v7L attacked accuracy was 0.649 with ResNet-18 and 0.373 with PanDerm versus RR-ClArC's 0.713. Clean accuracy was 0.766 and 0.799 versus 0.780. Training trigger support is confined to melanoma, so the existing LEACE support rule drops that flag. |
| CBDebug | Released BioMedCLIP | Complete. Own-test AUROC **0.721 vs 0.498** (Holm p = 0.0006). Reversed-test AUROC **0.659 vs 0.348** outside (Holm p = 0.0006) and **0.554 vs 0.367** inside (Holm p = 0.048). [Scores and comparisons](../results/replication/cbdebug/v7l_biomedclip/). |
| Pewton | Per-seed realistic-DCA InceptionResNetV2 | Complete. Own test AUROC **0.756 vs 0.700** (+0.056 [0.032, 0.085]); large DCA **0.781 vs 0.679**. Reversed-test AUROC **0.697 vs 0.526** outside (+0.171 [0.075, 0.266]); **0.437 vs 0.462** inside (−0.026 [−0.141, +0.090], not beaten). The [paired comparisons](../results/replication/pewton/v7l_inceptionresnetv2/) use the freshly rebuilt models and the same test images. |
| EPVT | Per-seed trained ViT-B/16 and EPVT prompts | Complete. Own test AUROC **0.756 vs 0.697** at bias 1 (+0.059 [0.043, 0.076]) and **0.815 vs 0.779** at bias 0.9 (+0.036 [0.025, 0.047]). Reversed-test AUROC **0.645 vs 0.422** outside (+0.223 [0.114, 0.331]); **0.443 vs 0.367** inside (+0.076 [−0.010, +0.156], not significant). The [paired comparisons](../results/replication/epvt/v7l_epvt/) cover both original bias levels and both disc positions. |
| Phase 5 TN3K | Per-fold ISNet DenseNet-121 | Complete. Reversed-test AUROC **0.550 vs 0.514** inside (trap A; +0.036 [−0.035, +0.105], not significant) and **0.727 vs 0.629** outside (trap B; +0.097 [0.022, 0.179], unadjusted p 0.015). The [matched comparison](../results/replication/phase5/v7l_isnet/) uses six ISNet checkpoints rebuilt under the Phase 5 protocol. The separate DINOv2-backed comparison is below. |

## Completed DINOv2 thyroid follow-up

All 18 test environments matched the archived Phase 5 ISNet image IDs and labels. The v7L adaptation used DINOv2 ViT-B/14 at 224 pixels and clean-validation AUROC for head selection. These results are a cross-encoder comparison on the Phase 5 caliper traps.

| Caliper position | Reversed v7L AUROC | Reversed ISNet AUROC | Paired difference [95% CI] | Holm p |
|---|---:|---:|---:|---:|
| Inside | 0.600 | 0.561 | +0.039 [−0.107, +0.189] | 0.628 |
| Outside | 0.751 | 0.673 | +0.079 [−0.010, +0.168] | 0.153 |

The paired bootstrap resampled folds and images. The [per-image results](../results/replication/phase5/v7l/) include clean and positively correlated test environments.
