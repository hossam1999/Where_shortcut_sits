# Where the Shortcut Sits · v7L research plan

**Recommendation for the MSc thesis and journal paper · 15 December 2026**

Start with the BCN20000 experiment from [PanDerm, Nature Medicine 2025](https://www.nature.com/articles/s41591-025-03747-y). Reproduce its linear probe, keep the encoder frozen and test whether a classifier using two lesion views and training-time artifact labels is more robust. Make **v7L the candidate** and **v7 its closest competitor**. Use the earlier masking experiments to explain why the position of an artifact matters.

> **The next decision**  
> Give v7 and v7L identical artifact labels on the same lesion-disjoint folds. Include the two views with erasure switched off. This separates the value of the images, the labels and the erasure method. Prioritize this comparison over reproducing another paper.

![Proposed matched comparison of the two image views, a frozen PanDerm encoder and four heads](figures/method.svg)

## What we can defend today

| Question | Current answer | Implication |
|---|---|---|
| Did we improve the published baseline? | All four metrics improved over the local probe on the released split. The repository reports extensive lesion overlap. | Show the reproduction and put the lesion-disjoint results beside it. |
| Does the improvement survive lesion separation? | Three metrics improved. Weighted F1 changed by +0.003 with an adjusted interval crossing zero. | The full original success rule remains unmet on disjoint data. |
| Is v7L the best version? | v7 is very close on BCN20000. Adding training labels made a large difference on CBDebug. | Isolate the source of the improvement before naming the final method. |
| Does the result transfer? | On PAD, v7L lost 0.060 AUROC versus 0.344 for the probe under an inside-lesion synthetic reversal. Ordinary six-class performance was inconclusive. | Claim a synthetic stress-test result. Investigate natural artifacts separately. |

## Reading order

| Document | Use it for |
|---|---|
| [1 · Paper and thesis structure](STRUCTURE.md) | The supervisor discussion, working title, research questions, section order and planned figures |
| [2 · Findings and limits](FINDINGS.md) | Reproduction details, matched comparisons, uncertainty, negative results and original evidence |
| [3 · Missing work and priorities](EXPERIMENTS.md) | A checklist ordered by cost and importance, a controlled ablation design and decision rules |
| [4 · How to reuse the earlier work](REUSE.md) | Which experiments belong in the paper, supplement and thesis, plus likely reviewer questions |

### Scope

This branch contains planning documents and drawings only. The [reviewed research snapshot](https://github.com/hossam1999/Where_shortcut_sits/tree/a1c82cb98e56b567ed3cf8071870415831613b20) contains the code, data references and original results. The follow-up experiments are proposals. A checked result and an unrun experiment are distinguished throughout.

Keep this as a reference branch. **Do not merge its complete tree into the implementation branch.** Copy individual documents if needed.
