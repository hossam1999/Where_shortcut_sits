# T4-LP | Local prototypes with separate estimates for artifact presence and location

## Rationale

The previous T4 head compares class logits across three training views. LEACE uses global linear removal. A disc on pale skin may change an encoder differently from a disc on a dark lesion. A single shift shared across all images need not capture both. T4-LP tests whether the same matched training renders also reveal useful local directions in feature space. The hypothesis concerns diagnostic generalization to other lesions. Measuring improvement is essential because a new nonlinear feature can amplify nuisance information.

Consider a query that differs from a prototype mainly along the shift induced by moving the disc. The augmented block reduces that contribution to distance only if that pattern agrees across two disjoint groups of neighboring lesions. An orthogonal difference still counts. The original whole-image features remain available to the head, so this is a soft bias, with no guarantee that a final prediction is invariant.

## Fixed construction

Use the same already processed T4-9 whole-image features for clean, in and out views. For each complete training lesion group average repeated views of the same type. Denote these means by x0, xi, xo. Construct

    common = (xi + xo) / 2 - x0
    location = (xi - xo) / 2

These are estimated changes in the encoder, not measured physiological effects. Occlusion of genuine diagnostic information is a competing explanation.

- Sample 128 distinct training groups uniformly with seed 20261220 on sorted group keys. For each, use the nearest 32 other feasible training groups in clean feature distance. The prototype c is the mean of these 32 clean vectors. No class labels enter the map after T4 preprocessing.
- Shuffle each set deterministically and split 16/16. Average the common change in each half, normalize each nonzero mean, take the unit direction of their sum u. Set reliability r to the cosine between the two means, clipped to [0,1]. A zero mean gives zero reliability.
- Project the two mean location changes off u. Repeat the same calculation to obtain v and t, orthogonalizing v to u. Neighboring banks can overlap. The two halves are disjoint within a bank. The agreement is a heuristic, not a p-value.
- For a vector x use

      D(x,c) = ||x-c||² - r [(x-c)·u]² - t [(x-c)·v]².

  Because u and v are orthogonal and weights are at most one, the distance is nonnegative up to rounding. Swapping all inside and outside tags reverses the location axis with no effect on the distance. Plain uses r=t=0. Presence uses t=0. Location uses both.
- At each prototype set the scale to the median clean squared Euclidean distance from the training group means divided by 3. Compute exp(-D/scale). Standardize columns using the mean and SD of plain responses on clean training groups, shared by all arms. Normalize the 128-vector to unit norm per row. Append it to the four original unit-norm blocks. Train one linear softmax head with the original T4 objective. There is no nearest-neighbor vote, teacher probability, method ensemble or mask at inference. Prototypes and directions must be retained privately.
- Fixed settings are proposals to limit degrees of freedom, not literature-optimized constants. If the local location effect is weak, expect the presence and location arms to be very close. Such a result does not support the extra mechanism. Exact grouped checks are needed because the geometry is learned after supervised preprocessing.

## Integration contract

Copy these Python helpers to a new private workspace. Use the trusted existing bench.py and T4LS data adapters. Verify import paths before execution. No external libraries besides the original solver stack and NumPy are needed. Run the following only on an authorized system.

    python -m unittest -v test_methods
    PYTHONPATH=/path/to/audited/t4kit python integration_smoke.py

Both use synthetic data exclusively. The second imports the numerical T4 bench.py. The package omits credentials, feature caches, clinical records, a machine launcher, a scoring service and a private data adapter. The agent must supply the actual loader and authorization checks. Never run the old benchmark launcher.

BCN integration inside the existing split-specific private code, after T4-only transforms. Keep the same precision and original order. Confirm X contains N clean training rows, then feasible inside rows and feasible outside rows in the same ID order. Pairs is the original index array from bench.prepare. No validation or test row is allowed in X. All lesion IDs are normalized strings or integer keys. G contains N keys for original training images only.

    import local_map as lp
    import bench as B
    orig, w, pairs = B.prepare(y_train, feasible_train)
    state = lp.fit_from_t4(X, pairs, len(y_train), G)
    for mode in lp.MODES:
        guard_budget_and_integrity()   # provided by the agent
        aug = lp.extend(X, state, mode)
        mat, steps = B.fit(aug, y_train[orig], w, pairs, len(y_train),
                           9, sealed_C, sealed_lambda)
        del aug
        val = B.predict(lp.extend(Xval, state, mode), mat)
        save_sealed_private_state(mode, state, mat, val, steps)

All three heads must be separate. Do not reuse a fitted plain-head matrix on a location representation. Store np.savez arrays without pickle, checksum and validate their bindings to the outer split, original transforms, class order and mode. Verify the implementation matches locally archived T4 math. The bank computes a temporary matrix over distinct feasible training lesions, then a batch of at most 512 samples at inference. Measure peak RSS before full runs. Independent of available memory, never mix splits.

For MILK follow the paired construction in START_HERE. Use X_derm directly for the bank. If selected append lp.block(X_derm, state, 'location') divided by sqrt(2) to the paired base features. Pass K=11 to the same solver. Neither the official hidden labels nor a leaderboard value enters selection. If the training label encoding differs, explicitly reorder all model outputs to milk.LABELS using an audited mapping. For the final frozen softmax predictions:

    import milk
    temp, dev_scores = milk.choose_temperature(y_oof, p_oof)
    # Seal the temperature and model before reading the blind inputs.
    p = milk.apply_temperature(blind_probabilities, temp)
    csv_text = milk.submission(test_metadata_rows, lesion_ids, p, milk.LABELS)

These functions validate keys and numerical ranges. The caller verifies true label-column identity, data permissions, partition separation and the output file. Joint softmax can make zero positive predictions under the threshold. Record this. Do not adjust after the blind result.

Gate helpers use arrays in rs0…rs4 order. Each has four columns in this exact order: weighted F1, balanced accuracy, weighted one-vs-rest AUROC, weighted average precision.

    gate = rule.screen(candidate, t4, plain, presence)
    # No score if any entry is false.
    # Only after an authorized paired evaluation with all checks complete:
    verdict = rule.decide(disjoint, released, draws, checks)

disjoint is a dict of (5,4) arrays keyed candidate, t4, pan, v7l, t4b, plain and presence. released uses the first five keys with (1,4) arrays. draws is a (10000,2) matrix of paired weighted-F1 differences from the private T4LS evaluator, first versus PanDerm, then versus T4-9. checks is a dict of five Python booleans for provenance, complete, passed_screen, duplicate_sensitivity and recall_safety. Statistical resampling and logging remain the agent's responsibility.

## What the literature already covers

- Hastie, Simard and Säckinger, Learning Prototype Models for Tangent Distance, NeurIPS 1994. Local affine prototype geometry is established. https://papers.neurips.cc/paper_files/paper/1994/file/3df1d4b96d8976ff5986393e8767f5b2-Paper.pdf
- Dao et al., A Kernel Theory of Modern Data Augmentation. Augmentation can affect both representations and regularization. https://pmc.ncbi.nlm.nih.gov/articles/PMC6879382/
- Heinze-Deml and Meinshausen, Conditional variance penalties and domain shift robustness. Paired consistency is established. https://github.com/christinaheinze/core
- Belrose et al., LEACE, and the original implementation. https://github.com/EleutherAI/concept-erasure
- Bendou et al., ProKeR, CVPR 2025. Frozen-feature kernel adaptation is established. https://github.com/ybendou/ProKeR
- Privileged Lesion-Context Relational Distillation for Mask-Free Skin Lesion Classification, 2026 preprint. A generic mask teacher would overlap with this idea. https://arxiv.org/abs/2607.18773
- KINDER, 2026 preprint. Prototype-space erasure also has prior work. https://arxiv.org/abs/2611.00264
- Project history, including v14, v16, v18 and A73. https://github.com/hossam1999/Where_shortcut_sits/tree/claude/festive-bohr-95evo5/docs

The narrow contribution to investigate is the combination of matched inside/outside responses, local presence-versus-location decomposition, split-half reliability across different lesions and the T4 margin penalty. No search establishes absolute novelty. The plain and presence controls can falsify the claim that the location term adds useful information. Agreement is a data-dependent weight, not a certificate of removal. If controls tie, retain T4-9.
