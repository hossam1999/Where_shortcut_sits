# T4-9 on unseen lesions | Validation-only pilot

## Instructions for the agent

This is a proposed exploratory follow-up. Receipt grants no permission to run anything, change a running study, access an account, upload, spend, publish, or operate a machine. Wait for Hossam's approval before machine work. Never stop or destroy the instance. No changes to T4-9b, existing study records or Git. No actual thesis predictions are included.

**Question.** Can a better decision on the original T4-9 scores improve weighted F1 beyond PanDerm while recovering some rare-class recall? We keep the binary T4 method, all ranking scores and the original nine-class trained model intact. The pilot changes only which label is returned in a mutually exclusive task. It cannot raise AUROC or AP or fix a missing signal. No assumption of generalization or novelty.

## Before running

1. Finish the existing registered process unchanged. Refresh cumulative spend including idle, commitments, current rate, remaining deadline and backup status. Require spend plus commitments plus projected cost plus the USD 1 reserve to be at most USD 25. Stop if unclear. Give preservation of the originals priority and use only previously authorized local storage. Never export private data.
2. Check for prior equivalent work. The earlier prior correction uses class frequency. This proposal uses the model's own validation confusion matrix as well. Stop if already run. Record the code hash, input hashes, library versions, sheet of checks below and one fixed procedure in a new private dated log before viewing outputs. No search after the pilot.
3. Use only original validation probabilities for the frozen, weighted-F1-selected T4-9 from T4LS and E1's R0 (PanDerm probe) and R7 (v7L). No selection by T4-9b's combined objective. No test arrays, split-wide prediction files containing test rows or unlocked study outputs. If validation arrays are absent or provenance cannot be established, return a feasibility report and stop. Do not refit, extract, or copy a test array into this directory.
4. Use the trusted split manifests to prove validation membership, correct model/split pairing, matching class columns and image-by-image label alignment before constructing the files. The loader can check shapes and declarations, not provenance. Within each split, keep all images of a lesion together, including any verified exact duplicate components under separate IDs. Check for cross-partition duplicates. Report their counts and defer a prespecified sensitivity check to any later evaluation. Never silently change the five splits. Never pool rows across re-splits.
5. This is development on reused evidence. We have seen earlier aggregate test results. Even the original model settings were chosen on these same validation folds. Cross-fitting the decision rule helps measure its stability but does not undo that selection. No confirmatory inference.

## One fixed decision rule

Take the original nine probabilities p for each image. Calculate true class fractions pi, predicted fractions q and class F1 values f using ordinary argmax on a calibration portion. Let K=9 and F be weighted F1. The local score for assigning an image to class c is

    u_c = (1-r) * 2*pi_c/(pi_c+q_c) * (p_c - f_c/2) + r * p_c/(K*pi_c)
    h_c = n_c/(n_c+16)
    d_c = p_c + 0.5*h_c * (u_c + (1-r)*F/2 - p_c)
    predicted class = argmax_c d_c

Here r=0.05, n_c counts calibration images, and ties use the first class in the frozen order. The first term of u is the directional derivative of weighted F1 for fixed true class shares, treating p as an estimate of class probabilities. The second term favors average recall. The common shift centers the update before class-specific shrinkage. The damped step and shrinkage are proposed engineering choices, with no guarantee of an optimum. Scarce classes can still be unstable. Absent classes stop the pilot. Avoid fitting separate thresholds by grid search to tiny classes.

For each fixed fitted rule, d_c = a_c p_c + b_c with a_c strictly positive. The continuous score rankings within class do not change on that fold. Use the original p for all probability metrics including AUROC, average precision, calibration and log loss. Only use the new label for confusion-based metrics. The d values are utilities, not probabilities. Do not softmax or renormalize them. Do not pool utilities from different calibration fits for ranking metrics.

This adapts the confusion-matrix optimization framework in Narasimhan et al., JMLR 2024, https://www.jmlr.org/beta/papers/v25/22-1137.html . The specific heuristic and numerical choices here have no published guarantee. The earlier class-prior rule is documented at https://github.com/hossam1999/Where_shortcut_sits/blob/claude/festive-bohr-95evo5/docs/PREREGISTRATION_VF.md .

## Input and checks

Use an isolated directory with NumPy and scikit-learn. Synthetic checks used Python 3.12 and scikit-learn 1.8.0. Keep versions fixed and record them. No dependency installation is required on a compatible environment.

Create rs0_validation.npz through rs4_validation.npz, using numpy.savez without object arrays. Each contains exactly these keys.

| Key | Format |
|---|---|
| split, partition | scalar Unicode strings such as rs0 and validation |
| image, lesion | length N arrays of Unicode IDs, unique image IDs, trusted grouping ID in lesion |
| class_names | nine unique Unicode strings in frozen order |
| y | length N array of integers 0 through 8 |
| t4, r0, r7 | N by 9 float probabilities aligned to the same images and columns |

After separate approval, from the unpacked kit, run in a new private work area. Use a unique output path. Keep logs and outputs private.

    python -m unittest -v test_pilot
    python pilot.py /path/to/validation_only_directory

The program prints JSON to stdout. It performs three-fold stratified grouped cross-fitting inside each original validation split. Each prediction receives an adjustment estimated on the other two portions of that split. It reports image-level metrics on combined held-out validation decisions and weights the five splits equally. The original and adjusted decisions for R0, R7 and T4 use identical folds. It never reads a test path or trains a classifier. File preparation and manifest checks are the agent's responsibility.

## Proposed development screen

These are proposed thresholds chosen for practical importance, not registered properties of the completed studies. Freeze before use. All conditions must hold for REVIEW ONLY.

- Mean weighted F1 at least 0.010 above unmodified T4-9 and at least 0.025 above unmodified R0.
- Mean balanced accuracy at least 0.030 above T4-9. This is partial recovery, not proof of parity with v7L.
- Weighted F1 higher than T4-9 in at least four splits, and no split loses more than 0.010.
- Higher mean weighted F1 than both R0 and R7 after the same rule is applied to each.

Report absolute values per fold and all deltas, numbers of corrected and broken decisions, class-level recall changes and failures. Flag any decline in melanoma or SCC recall, any reversal versus R0 or R7 for balanced accuracy, or any materially harmful subgroup. This is a human review point. STOP means retain T4-9 unchanged and no more tuning. REVIEW ONLY means stop and send Hossam the results. No test permission follows either outcome.

## Later comparison only if separately approved

Before test access specify full conditions for keeping the new method. First check the released split's validation arm and compare with any finalized T4-9b and the same class-prior control at equal tuning budgets. Require validation evidence for every comparison whose ordering must be preserved. The current pilot covers the five group splits only. Freeze all coefficients from each full validation fold without pooling splits. Bind them to the exact frozen model and class order. No changes to binary T4, no test-controlled choice of head or fallback.

A future separate analysis could use sealed predictions only, one evaluation with the original lesion and re-split crossed resampling, 10,000 paired draws. Prespecify weighted F1 differences versus unmodified PanDerm and T4-9 as two primary contrasts with 97.5% intervals, report the adjusted PanDerm control, v7L, T4-9b, balanced accuracy, classwise precision and recall, all per-fold results and duplicate sensitivity. No new claim of independent confirmation. Compare the released split separately with the overlap caveat and retain losses. Validate any claim about nine-class artifact reversal on its own data, because stable AUROC cannot guarantee stable hard decisions. Never choose between models per test table. MILK10k has a different multi-label scoring rule and needs a different protocol.
