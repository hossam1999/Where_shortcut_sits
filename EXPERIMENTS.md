[Overview](README.md) · [Structure](STRUCTURE.md) · [Findings](FINDINGS.md) · [Reuse](REUSE.md)

# 3 · Missing work and priorities

**Proposed follow-up.** The items below remain open. The [existing findings](FINDINGS.md) were measured under earlier protocols. Preserve those results separately.

## P0 · Before spending GPU time

| Task | Completion evidence |
|---|---|
| Reconstruct the published and disjoint splits | One manifest with image, lesion, patient where available, diagnosis, source and fold. Counts of train, validation and test overlaps, including missing IDs |
| Reconcile evaluator variants | A one-page table of original code, paper and common evaluator for macro and weighted AUPR, AUROC, F1 and balanced accuracy |
| Audit feature and mask provenance | Record image ordering, hashes, checkpoint, preprocessing, mask source and training-set overlaps. Verify cached features align with each image ID |
| Count usable annotations | Counts by class, fold and flag including missingness. Record whether each eraser ran. Keep unknown labels separate from confirmed absence |
| Fix the comparison and evidence standard | Save the planned contrasts, primary endpoint, folds, validation access, seeds, exclusions and reporting rules before obtaining new scores |

**Important implementation detail.** The [current v7L training code](https://github.com/hossam1999/Where_shortcut_sits/blob/a1c82cb98e56b567ed3cf8071870415831613b20/scripts/replication/arm_v3/armv4.py) keeps a flag only if every class has at least three training images with it and three without it. If no flag qualifies, the method skips erasure. Report this explicitly for each fold. A model name alone cannot tell us whether erasure was active.

## P1 · Experiments that decide the paper

Run in this order. Reuse cached features wherever the images and transformations are identical.

### 1. Separate the effects of classifier, views and erasure

- [ ] Refit the natural nine-class BCN20000 task on the original five lesion-disjoint splits.
- [ ] Use the original probe as a reference. For the controlled comparisons, share the backbone, features where applicable, regularization grid, training images, clean validation objective and test IDs.
- [ ] Use the matrix below for the natural and stress tests. Record masks, supervision, CMC selection, transform count, train and inference costs, and class support.
- [ ] Add pooling-only and augmentation-only comparisons if the feature caches permit. Otherwise attribute improvements to the combined representation.

| Arm | Input and projection | Question answered |
|---|---|---|
| Original probe | Whole-image PanDerm features, original classifier settings | Can the pipeline improve the published baseline? |
| Balanced classifier | Original features, our standardized class-balanced head | How much is explained by head selection? |
| Mask only | Masked frame, no erasure | Does removing context alone help? |
| Zoom only | Lesion crop with surrounding context | Does magnification explain the gain? |
| Two views | Mask plus crop, no erasure | What does combining views achieve? |
| v7 | Same two views, CMC off, pooled or per class selected on validation | Is the earlier solution sufficient? |
| Global LEACE | Same views, unconditional projection with matched shrinkage | Does class centering add anything? |
| v7L | Same views, within-class centering and LEACE | Does the proposed recipe improve over all relevant controls? |

CMC constrains directions estimated from within-class artifact mean differences. LEACE is a linear concept-erasure procedure. Here v7L centers features and artifact indicators by diagnosis before estimating a shared projection. Credit the underlying methods. Include a fixed-mode CMC comparison if the larger v7 search space affects interpretation.

### 2. Repeat the location experiment with disjoint lesions

- [ ] Assign lesions to folds before testing placement feasibility. Preserve original fold IDs. Check train, validation and test intersections separately.
- [ ] Use the binary malignant-versus-benign task. Place the same disc, 12% of image width, inside or outside the ROI on images supporting both positions. Match the repository's placement definition and thresholds. Report exclusions by class and lesion.
- [ ] Use the same presence assignments for both positions. Disc prevalence in training is 90% for malignant images and 10% for benign images. Reverse those proportions only in the stress test. Score paired clean copies as well.
- [ ] Select hyperparameters on clean validation images. Keep the published reference settings fixed. Fit every learned transformation on training data only.
- [ ] Cross the competing projections with disc-only and all-eligible training flags. Give v7 and v7L the same information. In BCN20000 the extra flags are vignetting touching the lesion, any vignetting and ink touching the lesion. The separate CBDebug experiment uses its own trap annotations.
- [ ] Save per-image probabilities, fold and lesion identifiers, model choices, actual flags and exclusion counts in the approved research environment. Retain fold-level results.

**Why this matters.** The previous inside-disc AUROCs of 0.854 versus 0.377 and outside values of 0.892 versus 0.520 came from the released split. The clean nine-class disjoint table does not validate those binary results.

### 3. Complete the matched CBDebug comparison

- [ ] Reuse the same five trap splits and PanDerm features. Run v7, v7L and the two-view head without erasure. Give v7 and v7L identical information in each of the disc-only and disc-plus-seven-flags settings.
- [ ] Evaluate the original task and the two altered locations separately. Keep the supervision costs of the CBDebug comparator visible.
- [ ] Report the paired contrast under identical flags and the change from adding flags within each model. If labels explain the improvement, say so.

### 4. Test naturally occurring artifacts

- [ ] Begin with untreated BCN20000 images grouped as vignetting touching the lesion, vignetting elsewhere or no vignetting. Keep uncertain or missing annotations separate. Use disjoint predictions and define the grouping without examining errors.
- [ ] Show lesion and image counts and class prevalence. Estimate class-specific recall, average recall over common classes, and the paired difference in error rates between methods by stratum.
- [ ] Estimate whether the difference between methods changes across strata. Use lesion-level resampling and report uncertainty. If support is sparse, show counts and intervals without strong subgroup claims.
- [ ] Check natural hair on a suitably separated skin cohort if available. Document overlap with ISIC and pretraining data. Observational associations cannot establish an artifact's causal impact.

## Analysis plan for the new binary experiment

| Item | Proposed rule |
|---|---|
| Primary endpoint | Inside-lesion reversed AUROC, averaged equally across the five fixed test folds |
| Primary contrast 1 | v7L with all eligible flags minus the original probe. Measures pipeline improvement |
| Primary contrast 2 | v7L minus v7 with the same eligible flags. Measures incremental benefit |
| Uncertainty | 10,000 paired lesion resamples within fixed folds. Report two Bonferroni 97.5% intervals for the primary pair. Resample every image of a selected lesion together |
| Other outcomes | Clean and outside AUROC, clean-to-reversed loss, location interaction, weighted F1, balanced accuracy, average precision, per-class recall and cost |
| Guardrail | Report clean performance beside the stress test. A nonsignificant change does not prove equivalence. Justify any noninferiority margin before using it |
| Sensitivity | Show all fold estimates, additional artifact assignments and sensitivity to seed. Conditional intervals omit training variability |

These proposed endpoints answer new questions. The original nine-class overall verdict remains unchanged.

## P2 · Strengthen generalization after P1

| Priority | Experiment | Design |
|---|---|---|
| 1 | Annotation cost | Nested 5%, 10%, 25%, 50% and 100% labeled subsets, repeated draws, same data across methods. Log unusable flags |
| 2 | ROI quality | Compare predicted masks, controlled erosion, dilation and boundary perturbations. Track changes in actual overlap |
| 3 | Shortcut strength | Vary correlation strength and include an uncorrelated control. Retain paired images and report clean trade-offs |
| 4 | New artifact type | Withhold one artifact type during development and report cross-artifact transfer |
| 5 | Calibration and cost | Report reliability curves, Brier score, latency, peak memory, mask generation and the eight transforms per view |

## P3 · Expand only for a specific unresolved claim

Additional backbones, datasets, theory or competitor papers are useful when they test a named limitation. Avoid adding another benchmark solely to increase the paper count.

## Decide what to publish

| Observed outcome | Defensible direction |
|---|---|
| v7L improves over the probe, matched v7 and no erasure | Lead with the incremental method result. Check global erasure and natural artifacts before attributing the mechanism |
| v7L and v7 are close or uncertain | Lead with the shared representation if supported. Prefer the simpler effective recipe and report the unresolved contrast |
| Gains depend on extra annotations | Quantify the supervision requirement and limit the claim accordingly |
| Gains appear only on synthetic reversal | State synthetic scope in the title and abstract. Retain the natural null result |
| The disjoint advantage disappears | Lead with evaluation design and location-dependent failure. Explain why the reproduction-and-improvement objective remains open |
