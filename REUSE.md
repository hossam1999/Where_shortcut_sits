[Overview](README.md) · [Structure](STRUCTURE.md) · [Findings](FINDINGS.md) · [Experiments](EXPERIMENTS.md)

# 4 · Make each earlier experiment answer a question

Use the thesis as the complete intellectual record. Keep a result in the paper when it changes the answer to a research question or qualifies a claim. Retain negative findings beside the relevant positive result.

## Where each part belongs

| Existing work | Main article | Supplement or thesis |
|---|---|---|
| PanDerm and split investigation | Starting paper, local reproduction, disjoint check, original success rule | Metric reconciliation, shared-lesion counts and split construction |
| Multi-view v7 and v7L | Closest comparison under equal labels, with and without erasure | Development versions, pooling and augmentation grid, run history |
| Masking and CMC | Show why a simpler spatial solution is insufficient. Include the balanced-head control | Per-class and pooled variants, failed dominance rule and natural cost |
| U-MtE | Briefly introduce an alternative when artifact flags are unavailable | ROI requirements, rank sensitivity, failure after fine-tuning and full controls |
| Synthetic rulers and discs | Same cue at different locations. Show when an outside cue is removed | Placement feasibility, strength sweeps, assignment seeds and matched image IDs |
| Real hair, transplantation and neutral paste | Mechanism check with editing effects visible | Matching balance, effective sample sizes and all four cohorts |
| Thyroid, ovarian and capsule data | One compact overlap figure supports the scope of the problem | Dedicated thesis chapter. Keep thyroid subgroup and achieved-specificity analyses distinct from v7L performance |
| PAD-UFES-20 | External dataset. Show synthetic gains beside ordinary six-class uncertainty | Patient grouping, data flow, masks, refitting and separate operating points |
| CBDebug, EPVT and Pewton | Concise comparison with declared reproduction qualifications | Full matched-encoder and annotation-budget tables |
| DFR, balancing and GroupDRO | Bring a control into the main results if it materially changes the interpretation | Full baseline suite and supervision assumptions |
| Fourteen-paper audit | Explain the selection of relevant comparators | Preserve every success, failed reproduction, protocol change and reason for exclusion in the thesis |
| Theory | Use the intuition to explain how masking can change the sign of its effect | Derivations, assumptions, simulation checks and counterexamples |

## Comparator selection

PanDerm is the primary published classification target. If the supervisor also requires a dedicated mitigation paper, include [CBDebug, ICLR 2026](https://openreview.net/pdf?id=zZNYUkBS77) as a separate qualified comparison. Keep the published number, the local reproduction and the proposed pipeline in distinct columns.

| Benchmark | Local method → v7L on comparator encoder | Qualification to retain |
|---|---|---|
| CBDebug | BioMedCLIP 0.498 → 0.721 | The published 0.580 ± 0.116 used feedback that was reconstructed locally. The gap passes the paper-SD rule and misses 0.05. Inside-disc AUROC was 0.367 → 0.554 with adjusted p = 0.048 |
| Pewton | InceptionResNetV2 0.700 → 0.756 | The reproduction required micro-AUC. This row reports standard AUROC. Inside-disc AUROC 0.462 → 0.437 shows no improvement |
| EPVT | Prompted ViT-B/16 0.697 → 0.756 at bias 1 | The reproduction is borderline against a digitized target. The inside-disc interval includes zero |
| ISNet on thyroid | DenseNet-121 0.514 → 0.550 inside | The interval includes zero. Keep cross-encoder results separate |

The numbers above concern local head-to-head comparisons. The reported encoder-matched experiments cover overlapping skin benchmarks and cannot be counted as independent patient cohorts. Retain the RR-ClArC whole-image trigger loss and the DCSM comparison when discussing scope.

[Replication record](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/docs/REPLICATION_RESULTS.md) · [Comparator encoders](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/docs/V7L_ENCODER_FOLLOWUP.md) · [Reproduction tolerances](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/results/replication/GATES_TOLERANCE.md)

## Questions to answer before submission

| Reviewer question | Evidence to put within reach |
|---|---|
| What is new beyond existing concept erasure? | The matched conditional versus global versus no-erasure comparison, with actual flags used and a precise contribution statement |
| Is this just a better backbone or head? | The same encoder, balanced classifier and two-view controls |
| Is supervision responsible for the improvement? | Equal-flag comparisons and annotation-budget curves |
| Do repeated lesions explain the result? | Verified split manifest, lesion-disjoint test and lesion-level uncertainty |
| Did tuning assume knowledge of the shift? | Clean-validation results alongside the older reversed-validation protocol |
| Is the effect specific to a synthetic disc? | Unedited artifact subgroups, neutral-paste controls and a clearly labeled synthetic endpoint |
| Does the method harm ordinary use? | Clean and reversed scores in the same table, per-class results and calibration |
| Is the method practical? | Inference dependencies, mask failure cases, annotation effort and latency |
| What happens when the method fails? | Global triggers, incomplete annotations, non-skin limits and negative results |

## Submission priorities

1. **Settle the central comparison.** Complete the [P0 and P1 work](EXPERIMENTS.md) before expanding the experiment list.
2. **Write to the evidence.** Choose the title and abstract after the matched comparison. Keep results that weaken a preferred explanation visible.
3. **Prepare the research record.** Rebuild figures and tables from frozen score files, preserve split and evaluation manifests, and verify redistribution permissions before releasing data.
4. **Protect the funding constraint.** At submission, confirm the university's required quartile index, year and category. Prefer a suitable route with no mandatory author charges. For a paid route, obtain written confirmation of STDF coverage for the exact journal, article type, institution and corresponding author before committing to a fee. This plan does not certify journal eligibility or guarantee acceptance.
