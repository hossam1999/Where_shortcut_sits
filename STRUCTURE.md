[Overview](README.md) · [Findings](FINDINGS.md) · [Experiments](EXPERIMENTS.md) · [Reuse](REUSE.md)

# 1 · Paper and thesis structure

## Working title

**Beyond ROI masking — Testing multi-view PanDerm classifiers under artifact shift in skin lesion classification**

Keep the title focused on skin lesions while the proposed method is tested primarily in dermatology. Use a broader title only if a comparable method evaluation supports it in additional modalities.

## Supervisor brief

We reproduced the BCN20000 linear-probe experiment from Yan and colleagues and compared a new classifier with the same frozen PanDerm backbone. We then asked which improvements persist when lesions are separated across splits and when a predictive artifact changes location or reverses its association with diagnosis. Earlier masking studies motivate two complementary lesion views. Comparing v7L with v7 and simpler controls will establish how much protection comes from the views, the available artifact labels and the class-conditional erasure step.

This is a logical presentation order. Preserve the dates and development history of the actual experiments. Keep exploratory findings separate from the follow-up design.

| Research question | Most informative comparison | What would count as an answer? |
|---|---|---|
| Can we improve an established classifier? | Original PanDerm linear probe versus candidate on BCN20000 | Published and local scores, paired changes and the original success rule on each split design |
| Why can masking fail? | Same synthetic cue at two locations, then real artifact overlap bins | A smaller masking benefit as overlap increases, with occlusion and editing controls |
| Which solution helps? | Mask, zoom, two views, v7, global erasure and v7L | A measurable additional gain under equal training information |
| How far does it travel? | Patient-separated PAD, naturally occurring artifacts and matched-encoder comparisons | Separate conclusions for ordinary accuracy, controlled reversals and natural subgroups |

## Argument for the paper

```mermaid
flowchart TD
    A["Reproduce the PanDerm probe"] --> B["Check lesion separation"]
    B --> C["Measure vulnerability to artifact shift"]
    C --> D["Explain the role of overlap"]
    D --> E["Compare earlier solutions"]
    E --> F["Hold views and flags fixed"]
    F --> G["Test v7L against v7"]
    G --> H["Validate on independent data"]
```

## Manuscript outline

| Section | Content to write | Evidence to display |
|---|---|---|
| Abstract | State the baseline, lesion separation, intervention and main uncertainty. Name the synthetic test explicitly. | One disjoint estimate, one robustness estimate and the closest competing explanation |
| Introduction | Begin with the published classification problem and the ambiguity of relying on a lesion mask. End with the four questions above. | A worked example of an external versus internal cue |
| Related work | Separate foundation-model probing, spatial masking and artifact removal in feature space. Credit prior LEACE and CMC-related work. | A compact comparison of training labels, masks, encoder and inference requirements |
| Methods | Specify splits, mask source, views, transforms, flag eligibility, validation, controls, endpoints and sampling units. | Figure 1 and a reproducible methods table |
| Results 1 | Reproduce the PanDerm probe and compare on the released and grouped splits. | Table 1, with the AUPR averaging issue and lesion overlap next to the scores |
| Results 2 | Show where masking fails using the ruler, hair, neutral paste and four-cohort gradient. | Figure 2, with the descriptive capsule caveat |
| Results 3 | Compare proposed and earlier solutions. Quantify incremental benefit from feature selection, labels and erasure. | Table 2, including v7, no erasure, failures and actual eligible flags |
| Results 4 | Report transfer and limitations on PAD and natural artifact strata. Include difficult competitor results. | Figure 3 and Table 3, separating clean, reversed and unedited evaluations |
| Discussion | Explain the annotation cost, competing mechanisms, uncertainty, unsupported settings and external scope. | One paragraph on what would falsify the proposed explanation |

## Figure plan

1. **Method and controls.** Use the [two-view drawing](figures/method.svg) to show where the artifact remains visible, how both inputs share an encoder and which projection is applied. The image is schematic.
2. **Why location matters.** Use the [four-cohort plot](figures/overlap.svg). For the manuscript, add a matched ruler pair and neutral-paste example from permitted source material.
3. **What transfers.** Use the [PAD loss plot](figures/pad-loss.svg) and report the individual clean and reversed AUROCs alongside it.
4. **Pending result.** Once disjoint predictions are available, draw a forest plot of inside and outside effects against the probe, v7 and no erasure. Include paired intervals and a zero reference line. Leave this figure out until the analyses exist.

## Thesis chapters

1. Clinical motivation, terminology, research questions and prior work.
2. Reproduction of the published probe, data provenance, split audit and metric reconciliation.
3. Controlled and natural evidence on shortcut location, including the four cohorts and theoretical explanation.
4. Alternative solutions, why they were tried, failure cases and the evolution of the two-view method.
5. Comparative evaluation, disjoint controls, annotation requirements and generalization.
6. Synthesis, limits and a deployment-oriented discussion of what information is available at inference.

Keep the full reproduction programme, derivations, protocol amendments and detailed results in appendices. Use the [reuse map](REUSE.md) to decide what earns space in the journal article.
