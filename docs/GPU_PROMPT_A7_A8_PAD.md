# Agent instructions for A7, A8 and PAD balanced accuracy

You are the implementation and research agent for my MSc thesis, *Where the Shortcut Sits*. Implement, test, register, and, when the existing queue has finished and budget permits, run the three studies below. Start the isolated engineering work now. Preserve every running experiment. Work autonomously within the existing authorization, keep an audit trail and report negative results.

**Repository** [hossam1999/Where_shortcut_sits](https://github.com/hossam1999/Where_shortcut_sits), working branch `claude/festive-bohr-95evo5`. My review snapshot is `2e609dc37a48b02c976766b98636f05ebd134f0b` on 17 December 2026. This work is registered as **A73 amendment 17** (`docs/PREREGISTRATION_VF.md`, commit `5c8427b`). Check for later commits and local instructions first. Never roll the project back to this snapshot.

## 1. Protect the current work

These instructions add three studies. They do not replace the active research program or change its scoring rules.

1. Read current Git status, status logs, queue definitions, active processes, completion markers and spend records without modifying them. Give me a short inventory in your first update. Check whether another agent has already implemented any of this work. Reuse verified outputs and avoid duplicate runs.
2. Use a separate Git worktree of the latest `claude/festive-bohr-95evo5`, or an isolated checkout if worktrees are unavailable. Leave the active checkout exactly as found. Do not pull into it, switch its branch, stash, reset, clean, rebase, merge, force-push or edit its tracked or untracked files. Do not stage another agent's changes. Keep all new code, docs, outputs, logs, caches, locks and markers under unique extension paths. **Push only to the existing branch `claude/festive-bohr-95evo5`** from your worktree (`git pull --no-edit` there before every push; retry with backoff; never force-push); do not create a new branch. Touch only the extension paths and append-only STATUS lines. Resolve any A7/A8 naming collision by namespacing these labels.
3. Never pause, kill, restart, reprioritize or attach to existing workers. Do not edit queue scripts, watchers, traps, scheduler state, environment packages, GPU settings, shared cache files, score markers or budget controls. Keep off the active GPU. Do not use a low-priority job as a substitute for an idle machine.
4. While existing jobs are active, do documentation, code review, isolated implementation and tiny synthetic CPU unit tests only, preferably on a separate host. If sharing the rental, limit tests to one thread with CUDA hidden, skip even those tests during timing, and avoid material I/O, data scans and feature loads. Check imports for directory creation or other side effects before using repository modules.
5. **All real-data computation waits** for existing work to finish, including pending launches, HAM Amendment 16, CBDebug, PAD Amendment 15, efficiency, MONET, remaining fits, any later additions and the final exclusive timing run. Verify completion from the actual orchestrator, logs, sentinel files and worker state. Low utilization or a gap between jobs is insufficient. Do not infer completion from a stale marker. Do not manually release held jobs. Recheck before every substantial stage. Yield only your own jobs if the original program needs the machine again.
6. Prepare a separate, resumable runner with read-only preflight, dry-run mode, a unique nonblocking lock and explicit resource and spend checks. Do not hook it into the existing orchestration. If an authorized session can wait, poll gently and run automatically after the checks pass. Never keep a billable machine alive solely to wait. If the machine is due to shut down, preserve the existing shutdown plan and leave a tested resume command with the exact blocker.
7. The overall ceiling is **US$25 cumulative since P1**, unless the author has explicitly updated it. Read actual spend, hourly billing, reserved jobs and storage costs. Estimate each stage from observed throughput, including idle time and final reporting. Keep a safety margin of at least the larger of US$1 or 15% of the proposed remaining spend. Do not start a stage that cannot finish safely. No new rental, paid service, license acceptance, external upload of patient data or additional budget. If cost is unknown, implement and test on fixtures only until verified.
8. Respect the existing scope. Leave unrelated C/D work and historical registrations untouched. Never stop the entire extension because one study is blocked. Finish independent feasible work. Do not change the manuscript, the official model, existing result tables or primary verdicts.

## 2. Read and register first

Read applicable AGENTS.md files and the latest versions of these project materials.

- `docs/PREREGISTRATION_REPLICATION.md` A73, `docs/PREREGISTRATION_VF.md` including Amendments 6–16 and any successors, `docs/PREREGISTRATION_V7L_P1.md` E2, E3, E5, E8 and E9, and the tail of `results/v7l_p1/STATUS.md`.
- Under `scripts/replication/final/`, inspect `ablate.py`, `abl12.py`, `a3.py`, `vf.py`, `vfpd.py`, `padgroup.py`, `d7.py`, `locdiag.py`, `ham16.py` and their actual dependencies. Trace the imported BlockProbe, LEACE, data loaders and bootstrap implementations. Reuse pure helpers. Never invoke an existing score entry point or write into its defaults.
- Under `results/final/`, review the ablations, interactions, location diagnostics, Amendment 16 outputs, PAD label audit, patient-fold manifest, Amendment 15 validation choices and reports as they become available. Check provenance rather than assuming a file is final.

Use new paths such as `docs/extensions/a7_a8_pad/`, `scripts/replication/extensions/a7_a8_pad/`, `tests/extensions/a7_a8_pad/` and `results/extensions/a7_a8_pad/`. Keep an append-only extension STATUS with UTC timestamps. Use a private, separate workspace for restricted or large files.

**Before any real-data development fit**, record and commit the three protocols, known prior results, split hashes or their trusted sources, allowed information, model grids, endpoint definitions, candidate selection, failure handling, comparisons and budget order. Commit and push the protocol under `docs/extensions/a7_a8_pad/` on `claude/festive-bohr-95evo5`. That commit is the registration of record for A73 amendment 17. Do not allocate further amendment numbers yourself. If a push is unavailable, prepare the complete patch and continue engineering without scoring.

These proposals were motivated by seen results; record that fact, with the order of events, in the protocol and STATUS. In result tables and reports, mark every extension row with **"*"** (the author writes its wording later) — do not write "exploratory" on result rows. No new confirmatory win, fresh-test claim, clinical claim or retrospective substitution. Preserve all original rows, including failed versions. Only a separately authorized, genuinely untouched cohort or artifact family can support a future prospective claim. Record any additional findings seen before protocol freeze.

## 3. Execute in this order

| Priority | Work | Dependency |
|---|---|---|
| P0 | Protect existing queue, implement all three modules, tests, manifests and cost estimates | Start isolated work immediately |
| P1 | A7 on PAD E5 and BCN E2, then the PAD six-class adjustment study | Original queue and timing finished. Adjustment also requires verified Amendment 15 outputs |
| P2 | A8 matched comparison on PAD E5 and BCN E2 | Complete training pairs or verified feasible plan to generate them |
| P3 | A7 and A8 on corrected HAM and rebuilt CBDebug | Integrity checks and budget pass. Keep HAM A2/A5 restriction |
| P4 | Unseen-artifact transfer, matched occlusion and DermLIP transfer | Core studies secured. Use existing authorized resources |

If the adjustment is ready before A7, run it first after P0. If pairs require new GPU extraction, finish all feasible cached studies first. Implement the complete experiment matrix even if some runs must be deferred. Priorities determine resource allocation, never whether to report an unfavorable result.

## 4. Shared location-test protocol

Keep the binary location tests separate from the six-class PAD patient study. Never reuse a six-class decision rule as a binary robustness result.

- Use PAD-UFES-20 E5 with the existing patient partitions, BCN20000 E2 with its five lesion-disjoint splits, HAM10000 with the corrected Amendment 16 pipeline and original split, and CBDebug E3 with the verified rebuilt bank, five splits and existing image identifiers. Preserve each benchmark's real split limitations. Record overlaps and leakage checks. Do not silently repair a published split by changing its membership.
- Use the existing feasible images, placement coordinates, presence vectors, seed, artifact size, colors, masks and training-environment validation. Keep the published reversed and clean test definitions. No reversed-test, clean-test, oracle-position or prior test-based selection. Align by dataset, split, image ID and variant, never row offset alone. Verify labels, patient or lesion groups, support, duplicates, missing keys and one-to-one pairing.
- Confirm identical decoding, resolution, mask source, crop geometry, pooling, feature order and normalization across clean and artifact versions. Verify raw changes are confined to the drawn footprint and view changes to the transformed footprint, allowing for documented interpolation support. Check A7 outside-disc survival and inside-disc visibility numerically. Report tiny nonzero fractions accurately. Never apply the HAM native-mask cache to corrected no-disc rows. Use valid clean twins for training rows too. Missing twins cannot be filled with an artifact-bearing image.
- Verify the latest HAM and CBDebug checks. At the review snapshot, CBDebug passed its consistency check and HAM was being rebuilt. Use corrected HAM files explicitly because the historical aggregate table may still contain superseded rows. Do not refit HAM A2/A5 or generate missing paired contrasts without separate authorization. If a reference lacks per-image scores, report its historical point estimate separately and mark the paired interval unavailable. Never fabricate pairing from aggregate intervals.
- Preserve the original train/validation/test separation of each arm. Fit preprocessing, LEACE, any detector and heads only on training rows. Test labels, artifact flags, clean twins, masks of artifacts, location labels and outcome-based routing are forbidden prediction inputs. A pretrained lesion segmenter or the registered lesion mask may be used for views. Disclose manual masks, supervision and inference requirements.
- Reference A0 is the published PanDerm-L probe, A1 masked only, A2 whole-image layers, A3 whole + masked + ring without erasure, A4 the existing full model with within-class erasure, A5 whole + erasure and A6 masked + ring + erasure. Keep all as fixed references. Verify saved predictions against published aggregates on the same rows before forming contrasts. Where permitted, use deterministic control refits at already locked settings only if declared before running and required for missing scores. Never touch official scoring code or markers.

## 5. A7 — Masked-only features with within-class LEACE

**Question.** Does removing both context paths preserve A1's outside protection while recovering the inside performance of A4? The A6 ring and A4 whole-image paths can still expose outside artifacts. Treat this as a hypothesis.

1. Implement an isolated arm equivalent to `(False, "masked", True)` in the current `ablate.Arm` convention. Select exactly A1's cached masked PanDerm-L features. At the review snapshot this is the first 2,048 columns of the fifth block. Assert dimensions, feature manifest, block order, image IDs and numerical equivalence to A1 before relying on that slice. No whole-image or ring input, metadata, extra encoder, backbone tuning or artifact detector.
2. Reuse A4's training-only eligibility, within-class centering, shrinkage, erasure map, normalization and BlockProbe. Use the official training flags for that benchmark, including natural flags if registered. Record each flag's support and eligibility. If none qualify, erasure is identity. At identical settings the output must then match A1. Include a unit test.
3. Fit separately per position and split to match A1–A6. Select by training-environment validation AUROC using the existing location grid and tie rule. At the review snapshot alpha is in {0.5, 1} and C in {0.3, 1, 3, 10, 30}, with smaller alpha then smaller C preferred on ties. Keep single-block weighting identical to A1. Add a matched-settings comparison using A1's frozen settings for A7 to isolate erasure.
4. Primary contrasts are A7 minus A1 inside and A7 minus A4 outside. Also compare against A0, A4 inside, A1 outside, A5 and A6 wherever paired outputs exist. Report clean scores, change from clean to reversed, both positions, the worse position and location interaction. Compare A7 vs A6 to isolate the ring. Inspect paired clean-to-outside flips for evidence of preprocessing leakage.
5. As a descriptive development target, check whether inside AUROC is within 0.02 of A4, outside within 0.02 of A1 and clean within 0.02 of A1 in each position on both core datasets. Report every component and uncertainty. These are engineering targets, not evidence of equivalence. Do not tune to them or stop A8 if A7 misses.

A7 uses cached features where available. At inference it still needs a lesion mask. Measure timing separately from the original timing study.

## 6. PAD — Constrained class-specific decision adjustment

**Question.** Can we improve balanced accuracy on patients excluded from each model's training without a large loss in accuracy? Investigate SCC and melanoma separately. Previous exploratory analysis found 163 of 164 missed SCC images predicted as BCC or ACK. Treat that observation as disclosed motivation, never a training target.

### Data and comparators

Use exactly `padgroup.folds()` and the full registered fold hash from the manifest, beginning `9cc2d81c00ab`. Assert 2,298 images, 1,373 unique patients, zero shared patients across partitions within a fold, exactly one held-out prediction per image and all 16 byte-identical pairs accounted for. Verify the class order from metadata with `pad_classes()`.

| Index | Diagnosis | Full support |
|---|---|---:|
| 0 | NEV | 244 |
| 1 | BCC | 845 |
| 2 | ACK | 730 |
| 3 | SEK | 235 |
| 4 | SCC | 192 |
| 5 | MEL | 52 |

For outer fold k, test on k, validate on (k+1) modulo 5, train on the remaining three. Use the registered image-only vF-img-PD, PanDerm-L, DermLIP ViT-B/16 and DermLIP PanDerm-B. For each method and fold, compare the following.

- **B0** uses original argmax.
- **B1** reproduces Amendment 15 exactly, with tau in {0, 0.5, 1}, training class priors, maximum validation balanced accuracy subject to accuracy at least B0 minus 0.010, ties to smaller tau. Verify against finalized starred outputs and choices. Keep those official results intact.
- **B2** uses the constrained class-specific decision rule below. This is the sole new primary adjustment.
- **B3** is a diagnostic of shrinkage. Use the same B2 candidates with zero regularization. Report without promoting it if B2 fails.

Reuse verified, fold-specific validation probabilities from the actual training-only fits. The validation predictions for model k must come from that same model trained on the three specified folds. **Never take validation rows from the pooled test OOF CSV.** Those predictions may come from a model trained on the current outer test patients. Verify training keys, label order and hashes. Preserve the recorded base hyperparameters. A validation set previously used to choose the base head is still development data. If validation scores are missing, use the original Amendment 15 extraction only after it has finished, in isolation with frozen settings and the same parity tolerances. If verification fails, block that comparison.

### Predefine B2 exactly

Let p be a row of base probabilities and pi the class frequencies on the outer training rows only. Require all six classes in training. Use natural logarithms.

~~~text
base_tau[c] = -tau * log(pi[c])
b = center(base_tau + delta)             # subtract six-class mean
decision = argmax_c(log(max(p[c], 1e-12)) + b[c])
objective = macro_recall - rho * mean(center(delta)^2)
constraint = accuracy >= accuracy(B0 on same selection rows) - 0.010
~~~

Enumerate tau in {0, 0.5, 1} and each of six delta values independently in {-0.25, 0, +0.25}. This gives at most 2,187 candidates before deduplication, including B0 and the B1 family. Generate in deterministic chunks on CPU. For equal objectives within 1e-12 prefer higher accuracy, smaller centered bias norm, smaller tau, then lexicographically smaller delta. Argmax ties use the lowest verified class index. Penalize class-specific deviations from the global prior rule. No manual SCC/MEL boosts after reviewing a result.

- Use inner three-way stratified patient-grouped splits of the outer validation partition, seed 20261215, to choose rho from {0.01, 0.05, 0.20}. For each rho fit offsets on two validation parts, enforce the constraint there, and evaluate on the held-out third. Pool the three inner held-out decision vectors. Choose highest pooled balanced accuracy satisfying the same one-point accuracy floor relative to pooled B0. Break ties by higher accuracy, then larger rho. If none qualifies, B2 defaults to B0. For B3 simply fit the unpenalized rule on the outer validation partition.
- Check class and patient support before inner fitting. If three parts cannot support all classes, try two using the same seed. If still impossible, use fixed rho = 0.20 on all validation rows and mark the small-sample fallback. If any class is absent from the full validation set, use B0 for that fold and disclose it. Never borrow patients from the test fold. Inner selection checks offset stability conditional on the frozen base head. It is not an independent estimate of the full pipeline.
- Refit B2 offsets at the chosen rho on the full outer validation rows subject to the same floor. Log priors, candidate counts, feasible counts, bias vectors, validation metrics and fallback reasons. Freeze all four methods' choices for all five folds before any new outer test decision is evaluated. The one-point floor applies to validation only. Report any test violation transparently.
- Keep original probabilities for log loss, Brier, calibration and ranking metrics. These are decision adjustments. Never describe altered decisions as better probability calibration without a separately validated calibration analysis.

### Evaluation

Pool the 2,298 held-out decisions and report each fold too. Show accuracy, balanced accuracy, weighted and macro F1, class support, recall, precision, false positives, false negatives, confusion matrices, fixes and breaks. Include one-vs-rest AUROC and average precision from unchanged scores, SCC→BCC/ACK errors, melanoma errors and precision–recall trade-offs. Report absent predicted classes explicitly. Repeat the evaluation excluding all 32 byte-identical images without retuning. Report patient counts per class.

Primary comparisons are our B2 vs our B0 and B1, and our B2 vs each competitor's B2, on both balanced accuracy and accuracy. Report the same table for all methods and rules. Engineering aspirations on the original PAD scale are balanced accuracy ≥70%, accuracy ≥75%, SCC recall ≥35% and melanoma recall ≥65%. These are neither promised outcomes nor scoring gates. Do not optimize using these outer-fold outcomes. A benefit shared by every model supports the decision strategy and does not by itself establish a model advantage.

## 7. A8 — Paired counterfactual consistency

**Question.** Does explicitly penalizing changes between clean, inside and outside versions of the same training image improve worst-position performance beyond ordinary augmentation and erasure? Use one shared classifier for both positions, with no test-time routing. This is a proposed extension inspired by conditional variance regularization. Do not claim the general idea is new.

### Pair inventory and scope

1. Begin with PAD E5 and BCN E2. Use frozen PanDerm-L whole-image W blocks, layers 15, 18, 21 and final, with the registered pooling and D4 averaging. This matches A2/A5 and avoids dependence on a lesion mask at inference. Masks may be used to render training discs. Keep all features frozen.
2. Inventory clean, inside and outside feature availability by source image and split. Each triplet must have the same underlying image, diagnosis and geometry, with position as the intended intervention. Audit decoded pixels, rendering footprints, feature ID order, preprocessing hashes and duplicate groups. Report triplet coverage by class, original presence and group. Do not assume existing disc caches cover every image. Some may contain only originally disc-positive examples.
3. Use all eligible training originals and create both synthetic positions for each, irrespective of original disc presence. Generate missing training views only from authorized training images, with the existing renderer and deterministic, label-independent placement. Match size, texture, intensity and mask overlap rules. Use the same feasible training IDs for every matched arm. Do not synthesize new test examples to fill missing training pairs. If the full eligible set cannot be completed within budget, defer the primary run. A separately labeled pilot may use a deterministic label-independent training subsample fixed before fitting, with all triplets generated for that subsample. A cache subset selected by original disc presence alone is forbidden as a replacement.
4. Never use clean test twins in training, loss construction or tuning. Store provenance and verify that all versions of an original stay together. Fit per-block standardization and unit normalization from the same training source per matched arm. For paired arms, give each original equal total weight. Precompute necessary statistics once per split where valid.

### Matched training arms

| ID | Training input | Erasure | Pair penalty |
|---|---|---|---|
| T0 | Original correlated training environment | Off | Off |
| T1 | Clean, inside and outside triplets | Off | Off |
| T2 | Same triplets | Within-class LEACE | Off |
| T3 / A8 | Same triplets | Off | On |
| T4 | Same triplets | Within-class LEACE | On |

For T0, use each original once with its registered presence. For the shared-head version assign present cases to one of the two positions by a fixed label-independent ID hash. Keep the original per-position A2/A4/A5 references separate. T0 is a descriptive reference. T1, T2, T3 and T4 must see exactly the same examples, labels and aggregate weights. T1 is indispensable because triplet augmentation alone breaks the original artifact-label correlation. For T2/T4 use the same training-only flag matrix on rendered rows, disc presence 0/1/1 and eligible natural flags repeated across the triplet. Apply the same fitted map to all variants. Record any inactive flags.

Use binary malignant-vs-benign logit margins z from a shared linear head on normalized blocks. For an original i, let L be the mean binary cross-entropy across its three variants. Use the following objective, with an unpenalized intercept.

~~~text
D_i = ((z_clean - z_inside)^2 + (z_clean - z_outside)^2) / 2
loss = mean_i(L_i + lambda * D_i) + ||w||^2 / (2 * C * N_originals)
~~~

For two-logit implementations use the positive-minus-negative margin. Never penalize a common shift of both logits. Use float64 deterministic CPU optimization where feasible, vectorized gradients and convergence checks. Verify the regularization convention and the lambda-zero objective against a matched weighted logistic fit. Do not accidentally triple effective C by stacking three images. Fit the same solver and class weights for T1–T4. Unit-test gradients and same-input zero penalty. Log objective components, convergence and training margin scale. If material optimization failures occur, stop the affected arm and document the issue.

### Selection and tests

- Grid C in {0.3, 1, 3, 10, 30}. T3 and T4 use lambda in {0.01, 0.1, 1.0}. T1 and T2 provide the exact lambda-zero controls. No lesion weight alpha for W-only. Choose settings independently per arm and split using the mean of inside and outside AUROC on the two registered training-environment validation sets. Ties favor smaller lambda then smaller C. The same frozen head must score inside, outside and clean. Verify identical clean predictions across the two evaluations. Never tune lambda on reversed outcomes.
- Primary A8 contrasts are T3−T1 and T4−T2 on the minimum of inside/outside reversed AUROC. Compute the minimum separately per arm inside every paired bootstrap draw, after the registered fold aggregation. Also show T4−T3, T2−T1, T1−T0, both position-specific effects, clean performance, and descriptive comparisons with A1, A4, A5 and A7. Flag the additional paired supervision and different training regimes.
- On existing matched test images with an intervention, report mean absolute probability change, decision-flip rate and signed margin shift from clean to each position, conditional on class. Include counts. Lower sensitivity alone can arise from a constant classifier, so report clean AUROC and class behavior alongside it. A useful engineering target is a ≥0.02 worst-position gain over the matched no-penalty arm with ≤0.01 clean AUROC loss. Report regardless of thresholds. If only T1 improves, attribute the benefit to augmentation.

## 8. Transfer and negative controls

Register these before evaluating them. Keep them below the core studies in the resource queue. Report each as completed, blocked or deferred, with a reason.

1. **Unseen artifact shape or family.** Freeze disc-trained heads and use an existing authorized, source-disjoint, geometrically feasible hair, ruler or other transplant benchmark. Verify that the chosen artifact family was absent from extension learning and selection. Disclose earlier project exposure. Match the same artifact inside and outside for each image. If no suitable real family is available, prespecify a novel synthetic shape with matched area and intensity as a separate synthetic stress test. Label this limitation explicitly.
2. **Occlusion control.** Pair each intervention with an equal-area, same-position neutral occluder and a no-change render passed through the identical pipeline. Compare prediction shifts and AUROC. Distinguish loss of lesion information from reliance on a particular cue. A neutral shape can itself be a cue. State that limitation. Check mask-boundary artifacts and report rendering failures before looking at scores.
3. **DermLIP transfer.** On PAD E5, then BCN E2 if feasible, use DermLIP PanDerm-B with its official probe, an otherwise matched whole-image probe with and without within-class LEACE, masked-only with and without LEACE, and matched triplet augmentation with and without A8 consistency. Use native DermLIP features, the same IDs, rendering, folds, validation rule, training supervision and evaluation measures within each contrast. Document preprocessing and dimensional changes. Do not repeat completed Amendment 14 natural classification scores. If licensed weights or feasible features are missing, provide the exact dependency and cost estimate.
4. **Artifact-label sensitivity.** Reuse existing Amendment 12 and E9 protocols and outputs when available. If budget remains, test A7 and T4 on PAD with 10% noisy training flags and the existing 10%-labeled training detector, alongside true flags. Keep flags fixed across paired comparisons, avoid test annotations and document how rendering-derived flags are perturbed. T3 needs no erasure flags but does require paired training versions. Do not represent these supervision costs as identical.

## 9. Execution integrity and statistical reporting

- Provide explicit commands for environment check, dry run, fixture tests, data audit, development, freeze, score, bootstrap, report and safe resume. A default invocation must never launch a score. Keep train/validation and scoring code paths separate. Before each freeze, use tests to prove that shuffling held-out labels or changing held-out features cannot change development settings. Use synthetic sentinels for this test, never modify actual results.
- For each preregistered study, freeze all feasible folds, arms and settings together before new held-out evaluation. Commit and push the immutable choices, hashes, dataset versions, eligibility exclusions, class orders, software versions, seeds, planned contrasts and known missing comparisons to `claude/festive-bohr-95evo5` under the extension paths. Verify remote commit visibility. For deferred work, freeze its already specified protocol now and its choices before its own score. Do not redesign later studies using earlier scores.
- Use atomic per-study markers keyed by protocol, dataset, split, arm and frozen config. Acquire an exclusive lock and write the start record before evaluating. Refuse an existing completed score or a mismatched hash. Resume only demonstrably unfinished chunks from verified checkpoints with identical inputs. Never delete markers to rerun. Compute all additional summaries from saved predictions. Record interruptions or partial outputs. If exposure is ambiguous, stop the affected score and report it.
- Use 10,000 paired bootstrap draws with seed 20261215 and shared indices for every arm and position. For grouped PAD classification, resample patients within held-out folds and recompute pooled metrics. For PAD E5 use patients, BCN E2 use lesions within split and equal split means, HAM use lesions, and CBDebug use its registered split and image procedure with no patient claims. Check repeated IDs across CBDebug splits and disclose dependence. Preserve all variants of an original in every draw. Report the sampling unit, effective groups and any overlap. Intervals are conditional on trained models.
- For location runs, report clean and reversed AUROC, balanced accuracy, sensitivity, specificity, clean-minus-reversed change, the two positions and the worse position. Keep registered decision thresholds. Report the outside-minus-inside difference of gains over A0, and the paired difference from A1's interaction. Keep separate-position fits distinct from shared-head fits. A zero interaction does not establish invariance. A consistent gain at both positions does not establish equal gains.
- Report raw point estimates, deltas, 95% paired percentile intervals and usable/undefined draw counts. Count both empirical tails, use a finite-draw correction and never print p = 0. If presenting adjusted intervals, freeze a family per study across its two core datasets and primary contrasts before scoring. A7 has four core contrasts, A8 has four, PAD B2 has ten across its five comparisons and two metrics. Use Bonferroni percentiles 100 × 0.025/k and 100 × (1 − 0.025/k). Do not reduce k after a failed or missing run. Other comparisons are descriptive. Never relabel these extensions as official Step 3 victories.
- Do not report clinical deployment readiness, novelty, superiority on all datasets or guaranteed journal acceptance. Specifically distinguish the PanDerm-L Step 3 results with inactive erasure from the location experiments with active erasure. Distinguish image-only and metadata-assisted results.

## 10. Required tests and handoff

Supply unit and integration tests for at least the following.

- Queue isolation, timing exclusion, insufficient funds, duplicate locks, score immutability, interrupted-run recovery, deterministic manifests and read-only source inputs.
- Patient and lesion separation, wrong class order, missing IDs, duplicate twins, shuffled feature rows, mismatched preprocessing, invalid probabilities and missing class support.
- A7 feature identity with A1, identity when erasure is disabled, training-only flag eligibility and absence of whole/ring leakage.
- B0 reproduction, B1 parity, class-bias centering invariance, deterministic tie resolution, validation constraint, patient-grouped inner splits, small-sample fallback and feasibility of the zero adjustment.
- A8 pair integrity, weight equality, lambda-zero parity, numerical gradient agreement, invariance to a common logit shift, zero penalty for identical variants and one shared test head.
- Paired bootstrap identity yields zero differences. Verify that the worse position is recomputed per draw, and that a missing historical prediction cannot generate a paired comparison.

Deliver the following under the extension paths on `claude/festive-bohr-95evo5`.

1. Protocol, decision log, reviewed source SHA, implementation, tests and exact reproduction commands. Include a one-command dry run and a separate safe resume command. Document any site-specific paths without secrets.
2. Resource and coverage manifest with dependencies, training-pair counts, model fits, incremental storage, observed runtime, total spend and projected completion costs. Include the reason for every skipped study.
3. Frozen choices and per-arm predictions in approved private storage. Commit permitted de-identified aggregates, provenance and hashes only. Do not upload raw data, identifiable filenames, credentials, restricted weights or patient-level exports without explicit permission.
4. Machine-readable results, paired contrasts and a short Markdown report. Include an inside/outside AUROC plot with paired intervals and clean results, a PAD accuracy versus balanced-accuracy plot, before/after confusion matrices and per-class recall/precision, plus an A8 augmentation-versus-consistency plot. Mark unavailable results clearly.
5. A final summary for me covering which components helped, where they failed, the price in clean accuracy or precision, what remains marked "*", which findings belong in the main paper or supplement and what genuinely fresh evaluation would still be needed. Include the branch and commit IDs. Leave integration to the existing project owner.

**Stop rule.** Once the specified studies are completed or genuinely blocked, report the evidence. Do not search additional thresholds, substitute favorable controls, launch a new model family or retry failed hypotheses against the same test set. If blocked by current work or budget, leave the runnable implementation, verified tests and exact next command. State plainly what was implemented, what was actually executed and what is still pending.
