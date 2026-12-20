# One multiclass experiment, then MILK10k

**For Hossam's thesis agent | Proposed exploratory addendum | 20 December 2026**

Test one change to the T4-9 representation on existing BCN20000 splits. Call this candidate **T4-LP**, short for T4 with local prototypes. Retain unmodified T4-9 unless the full rule below passes. Transfer the chosen recipe to the 11-category MILK10k benchmark exactly once. Never select a model separately for each table. Leave the binary T4 evidence and earlier results unchanged.

## Authority and budget come first

This package is a proposal. Receipt alone grants no machine access, compute, data-transfer, spending, submission or account permission. Follow Hossam's actual scope. Never destroy, release, stop or change billing for the instance. No public push or upload. No simultaneous jobs or interruption. Work in new, isolated private directories after prior jobs finish. Never clear old markers or edit prior studies.

1. Verify that the primary private records and numerical states are backed up on owner-approved durable storage. Local archives on an ephemeral instance do not resolve the risk. If pending, report this first. Protect originals and prioritize backup. Do not transfer anything without permission.
2. Check real cumulative spend, remaining account credit, hourly rate, committed costs, idle billing and any time limit. The cumulative ceiling remains USD 25 until changed explicitly. Preserve the USD 1 reserve. At the last reported USD 23.46, the headroom was only USD 0.54 before additional idle billing. Even the earlier USD 0.60 MILK forecast exceeds that. Never treat the USD 3 account balance as additional spending authority.
3. Work out the live spendable amount as min(current credit, approved cumulative ceiling minus cumulative spend) minus reserve and unbilled commitments, accounting for pending charges exactly once. Before starting anything estimate both the pass and fallback paths, including MILK, uncertainty calculations, packaging and idle time. Use a 25% time contingency and check before each stage. If insufficient, return the smallest change needed and wait. The USD 0.60 estimate is provisional. Do not start BCN unless the fallback MILK cost is protected. If only MILK fits and the owner prioritizes it, skip the candidate as budget-blocked and retain T4-9. No partial scientific verdict.
4. After authorization, profile a synthetic full-dimension matrix and solver step under the actual thread and memory limits. Use a measured conservative rate, including LEACE loading, validation, scoring and bootstrap. There are 15 development fits, then one released-split fit only if development passes. No new BCN encoder extraction is planned. MILK has its own extraction and fitting costs.
5. At an integrity fault, stop and preserve evidence. Do not score a fallback on contaminated data. Missing private dependencies, invalid geometry, missing labels or insufficient budget are feasibility blocks, not losses. A valid scientific screen failure routes to T4-9 without another candidate.

## Why this experiment

T4-9 already uses image-level triplet consistency. The new question is whether the feature change from moving the disc differs across groups of visually similar lesions. Estimate that change separately in each neighborhood. Trust it more when two disjoint halves of the neighborhood agree. Add these comparisons to the original features and retain one classifier and whole-image inference. A query needs no mask, neighbor labels or synthetic renders. A learned bank of aggregate vectors is required. Keep it private.

This is an original proposal for this project. Related work on tangent distances, augmentation invariance and nonlinear concept erasure predates it. There is no claim of being first. See METHOD.md for the equations, integration and sources. No test-label access or machine automation is built into these helpers. The private agent must connect trusted split loaders, state serialization, resource guards and the existing evaluator.

## Preflight and registration

- Read METHOD.md, local_map.py, rule.py and milk.py. Inspect the actual private T4LS, T4B, T4B9 and MILK records for conflicts and pre-existing commitments. If an unchanged prior registration conflicts, report it before fitting. Do not quietly replace it.
- Check uniqueness against prior methods, especially v14 matched retrieval, v16 repeat-photo training, v18 k-NN voting, B4 and T4-9b. The two new controls are attribution tests. Neither is eligible for promotion.
- Use the E1 five lesion-disjoint re-splits, released BCN split, same labels, training eligibility, preprocessing, masks, loader order and original flags as T4-9. Verify split hashes and subject units. E1 test k and validation k+1 overlap across different re-splits. Do not pool across splits or claim independent validation. Fit each split separately and seal all five candidates before inspecting any comparative development output. Never import records from a different split into a fit.
- Confirm exact feature identity, class order, flags, row keys and all original T4-9 C and lambda choices from sealed states. Only as a check, the reported (C,lambda) choices for rs0 to rs4 are (3,.01), (3,.1), (3,.1), (3,.01), (30,.1). Released is (30,.01). No new grid. Restore T4-9 validation probabilities and verify recorded validation weighted F1 and state/feature provenance. Reuse the existing PanDerm R0, v7L R7 and T4-9 sealed test predictions for later paired scoring. Never refit them for a test. Keep T4-9b as a descriptive comparator and ordering guard.
- Validate group separation using image and lesion IDs and exact duplicate groups. Within train use connected components of lesion IDs joined by confirmed exact duplicate links as the group key. Do not combine partitions. Keep the historical comparison population for comparability and flag all cross-partition collisions. Exclude entire affected test groups in a separate mandatory sensitivity analysis, using a model-blind rule frozen now. Preserve per-fold counts. Perceptual hashes and high cosine are candidates for review, not automatic evidence of duplicates.
- Record code/data SHA-256, software versions, labels, seeds, group rules, controls, cost estimates, stopping rules, target metrics, both branches of the MILK transfer and any owner-approved deviations before fitting. One append-only private registration and separate score markers. No tuning after the first comparative output. Keep original failed studies and note that earlier aggregate test results informed this proposal. This is exploratory on reused BCN data.

## Stage 1. One validation screen

For each re-split, load the same training rows after their existing training-only LEACE and normalization. Build the map once using feasible training triplets only. Keep all original singletons in the classifier. Fit the same T4-9 solver on each of three augmented inputs, with exactly the old split's C, lambda, row weights, regularization and convergence policy.

| Name | Extra features | Role |
|---|---|---|
| plain | Ordinary radial similarities | Additional nonlinear capacity |
| presence | Discount the common disc shift | Additional capacity and artifact presence |
| location | Discount the common shift and the inside–outside shift | Only eligible candidate |

Compare to unchanged T4-9 on unaltered validation photographs. Compute image-level weighted F1, balanced accuracy, weighted one-vs-rest AUROC and weighted AP in this order. Average the five split metrics equally. Save each arm's per-class recall, confusion counts, changed decisions, number of prototypes with positive reliability, median reliability, and added fit time. Report held-out change in clean-to-inside and clean-to-outside logit margins when aligned validation features already exist. Never render a new test view for this pilot.

Run rule.screen. Require all conditions.

- Mean weighted F1 gain against T4-9 at least 0.005 with improvements in at least three splits.
- Mean balanced accuracy decline at most 0.005 and mean loss at most 0.002 on each ranking metric.
- Mean weighted F1 above both controls.

These practical cutoffs are proposed before the pilot. The controls are essential. If any condition fails, close the candidate without opening a new BCN test evaluation. Retain T4-9 and continue only to authorized MILK work. Do not replace a failed location arm with plain, presence, T4-9b or a new tuning round.

## Stage 2. One paired exploratory BCN evaluation if Stage 1 passes

Fit the location arm on the released partition with its own frozen T4-9 hyperparameters. Save model states, map statistics, checksums and a dated freeze. Claim a fresh one-time marker before scoring the five held-out re-splits for the candidate and controls and the released split for the candidate. Use the same held-out images across methods and the original T4LS crossed re-split by lesion bootstrap. Do not reuse a split's test predictions as model inputs. Resample groups jointly across methods. Preserve equal fold means, metric definitions and seed 20261220. Retain draws privately for audit. Use 10,000 paired draws and require at least 9,900 jointly valid primary draws.

Two primary paired differences on the five re-splits are candidate minus PanDerm R0 and candidate minus T4-9, both in weighted F1. Use Bonferroni 97.5% intervals, quantiles 0.0125 and 0.9875. Provide ordinary 95% intervals too. Secondary comparisons are descriptive. Use unrounded inputs and include every comparator on every applicable table. On the released split use the same official-probe reproduction and v7L source as the completed T4 benchmark, with lesion-clustered uncertainty. Document the 1,123 of 1,242 overlap problem locally next to its results.

**Promotion is all-or-nothing.** Use rule.decide, with the exact conditions below.

- Both adjusted lower bounds positive. Mean weighted F1 gap over PanDerm at least 0.025 and weighted F1 above v7L and both mechanism controls on the re-splits. With the reported 0.6517 baseline, the practical floor is about 0.6767. The 0.680 aspiration is not a predicted score.
- Mean disjoint balanced accuracy at least T4-9's, and all three secondary metrics above PanDerm. AUROC and AP may each trail T4-9 by at most 0.002 while preserving the comparator checks. On both splits retain every strict T4-9 lead over v7L and T4-9b, comparing full-precision point estimates. No claim of equivalence.
- Released split must still exceed PanDerm numerically on all metrics, preserve every strict T4-9 lead over v7L, and lose at most 0.005 weighted F1 versus T4-9. Use the same reproduction variant and full precision. Never mix historical P26 v7L with the later E1 R7 model.
- Set duplicate_sensitivity true only if, after the frozen exact-duplicate exclusions, mean weighted F1 gains still have positive signs vs PanDerm and T4-9. Report all counts, deltas and sensitivity intervals. No unseen-patient claim.
- Set recall_safety true only if melanoma and SCC mean recall on re-splits each fall by at most 0.02 against T4-9. This is a descriptive research safeguard. Report all nine classes. No clinical conclusions.
- Set provenance, complete and passed_screen true only with documented evidence. A tie, a control doing equally well or any valid scientific miss means T4-9. Label both routes as adaptive. An integrity failure requires investigation before any further work.

Publish no aggregate nine-class shortcut-robustness claim from clean metrics alone. If the original authorized nine-class reversal protocol exists, preserve it and its scope. Otherwise keep new reversal testing separate. The binary CBDebug, PAD and BCN results stand on their own and cannot be relabeled as this new method.

## Stage 3. MILK10k for the single selected recipe

Use the ISIC MILK10k challenge, not a different dataset. Carry over the method, not nine-class BCN weights. Freeze this protocol before BCN scores. No selection between two MILK candidates based on validation or leaderboard feedback. If the candidate wins but essential candidate inputs are missing, report the hold. Never silently substitute a cheaper model.

1. Use the already authorized labeled development cohort of 5,240 lesion pairs. Keep the 479 unlabeled benchmark pairs separate. Audit earlier ISIC IDs, paired views, metadata, duplicates, license and possible encoder exposure. The hidden task is an independent scoring service, not proof of an unseen hospital or absence of pretraining overlap.
2. Preserve any already frozen compatible MILK design. In the absence of one, use the following paired extension for both possible routes. Each example is one lesion. Build the triplet on the dermoscopic view only, pairing each with its identical clean clinical close-up. Use cached frozen PanDerm-L blocks, match training-only preprocessing and per-block scaling, and concatenate both views, each scaled by 1/sqrt(2). Both modalities then contribute equally in squared norm. Fit LEACE on the dermoscopic training block as in T4-9 using disc presence and only previously specified and eligible flags. With no registered natural flags use disc presence only. Require a valid disc eraser with actual support and no hidden fallback. Never pass MONET or diagnosis information as inference features. Keep infeasible lesions as clean singletons. The new local block, if selected, uses the processed dermoscopic triplets alone and is multiplied by 1/sqrt(2) before appending. A T4-9 fallback appends nothing. Do not use the clinical photo as a synthetic inside/outside view.
3. Use one 11-logit head with the same per-original CE and centered pair penalty. In the absence of an existing grid, fix C=3, lambda=0.01 for both possible transfers to limit cost. Use five prespecified stratified grouped folds, grouping by patient when reliably provided and otherwise by lesion linked through duplicates. No patient-disjoint claim without identifiers. Keep clinical and dermoscopic pairs together. Check that every training fold contains all eleven classes. If grouped support is inadequate, stop for a documented design decision.
4. Generate out-of-fold probabilities once for each labeled lesion. Evaluate the official independent threshold of 0.5 on every class. Use just one global softmax temperature selected by pooled OOF macro-F1 from 1, 0.75, 0.5, 1/3, breaking ties toward 1. Show the unadjusted score, per-class F1, zero-positive counts and selected temperature. The selected OOF score is optimized development evidence. No independent per-class fitting on rare classes. A global temperature preserves the order of classes within an example but can change rankings across examples. This single-label softmax approach may leave lesions without a positive prediction and cannot exploit the full multi-positive flexibility allowed by ISIC. Record that limitation.
5. Refit the chosen method on all labeled lesions once. Freeze all statistics, temperature, class order, code, model and input IDs. Predict the 479 blind pairs once. Use milk.py to validate and serialize a private CSV, retain a hash and exact command, verify 479 unique data rows and the 12 official columns and read it back before reporting. Never submit without Hossam's explicit approval. ISIC computes the hidden score. No manual guesses, label recovery, leaderboard-based tuning, repeated submissions or substitution. A higher displayed score than PanDerm V2 would be a numerical comparison only.
6. Return the selected route, every gate with full precision, costs, preservation status and the ready-to-upload CSV path. If stopped, report the exact reason. Never upload predictions, source images, feature banks or credentials to GitHub.

Official instructions https://challenge.isic-archive.com/landing/milk10k/
Submission portal https://challenge.isic-archive.com/task/57/
Leaderboard https://challenge.isic-archive.com/leaderboards/milk10k/
