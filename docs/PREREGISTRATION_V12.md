# Pre-registration: v12 — per-task selected multi-encoder linear probe

> **Renamed (A72 amendment 7, 2026-12-16, author):** registered as "v11" in A72 amendment 6; renamed v12 before any of its code,
> features or scores existed. The name v11 now belongs to the author's design (`docs/PREREGISTRATION_V11.md`, registered only if v10
> fails). **v12 runs only on the author's explicit go-ahead after v11's result**, replacing the "Condition" below. Every "v11" in the
> text below means this design (v12); the method is unchanged.

Registered 2026-12-16 (about 12:00 UTC) on the P1 machine at the author's request ("Register v11"). Amendment line: A72 amendment 6 in
`docs/PREREGISTRATION_REPLICATION.md`.

**Timing, stated plainly.** v11 was designed **after** the following confirmation results had been computed and seen: v8 / v8L T1–T5
and location tests (`results/v8/`), v9 T1–T3 and T5 (`results/v9/`). Both v8 / v8L and v9 failed the A72 am. 4 criterion only at T3
(PAD-UFES-20, DermLIP split). v10 is running; **no v10 confirmation score exists or has been seen** at registration. v11's design was
chosen with knowledge that T3 is where the earlier arms failed; this is disclosed with every v11 result.

## Condition

v11 runs **only if v10 fails** under the A72 am. 4 criterion (fail = not "beaten" against every reproduced T1–T3 comparator). If v10
succeeds, v11 is not run and that is logged. Feature extraction (no scoring) may start before v10's result is known.

## Rationale (fixed now)

- v8's configuration was chosen on BCN20000 dermoscopy folds and then applied unchanged to every target, including PAD-UFES-20, which
  is smartphone clinical photography. A single development-time choice of views / encoders need not transfer across image modalities.
  v11 keeps the design space fixed in advance but makes the choice **inside each task, on that task's own validation split only**.
- Fusing frozen features of several foundation models improves over a single model on dermatology classification (Mahbod et al.,
  arXiv 2505.16338, 2025). DermLIP ViT-B/16 (CLIP-style, trained on Derm1M including clinical images) is added as a third encoder.
- Considered and **not** used: PAD-UFES-20 clinical metadata (the comparators are image-only, so the comparison would be unfair);
  text-prior linear probes (LP++, CVPR 2024; CLAP, CVPR 2024), which do not apply to concatenated features from several encoders;
  ensembling v7 / v8 (excluded by the author).

## Method (fixed now)

- **Encoders (frozen, released weights):** `pd` PanDerm-Large (armv3 pooling, its LP transform); `dl` DermLIP PanDerm-B (as v8);
  `dlv` DermLIP ViT-B/16 (`hf-hub:redlessone/DermLIP_ViT-B-16`, its own CLIP transform; last-4-block tokens after `ln_post`, averaged,
  [CLS ‖ mean patch], 1536-d). All with v8's dihedral (D4) averaging and fp16 storage (`v8feats.run`).
- **Views (v8 definitions):** `masked` (lesion-masked full frame), `ring` (ring_zoom), `whole` (unmasked full frame).
- **Menu (30 options):** encoder sets {pd, dlv, pd+dl, pd+dlv, pd+dl+dlv} × view sets {W = whole, V2 = masked+ring, V3 = masked+ring+whole}
  × logit-adjustment τ ∈ {0, 0.5}. Features of the chosen encoders × views are concatenated.
- **Head:** per-feature standardisation fitted on the training split; `fastlr.FastLR` (wpow 0) with C ∈ armv3.CS; post-hoc logit
  adjustment with the training class priors, P ∝ softmax(log p − τ · log prior). No eraser.
- **Per-task selection:** for every fitted split, the (option, C) pair with the best validation score of the task's own metric:
  accuracy for T2 / T3; weighted F1 for T1, T4, T5 and the location tests (as v8). Ties within 0.002 → fewer encoders, then smaller τ,
  then fewer views, then menu order. The test split is never used for any choice. Every split's chosen option is logged
  (`results/v11/confirmation_choices.csv`).
- **No BCN development step:** nothing in the menu is tuned on BCN or on any test set; the menu above is the frozen configuration.
  `results/v11/frozen.json` (menu + code commit) is pushed before any v11 score.

## Confirmation (each test set scored once; a marker file refuses re-runs)

Exactly v8's tests, splits, comparators, bootstrap (lesion / patient clusters, 10,000 replicates, seed 20261215) and code paths
(`docs/PREREGISTRATION_V8.md`, Amendment 1), with **v11's own Holm family**:

- T1 HAM10000 HAM_clean, W-F1 vs PanDerm's probe (descriptive while that gate is not reproduced);
- T2 HAM / T3 PAD DermLIP LP splits, accuracy vs both DermLIP probes; "beaten" = gate reproduced, diff > 0, Holm p < 0.05 (95 %
  intervals beside);
- T4 HAM five lesion-disjoint re-splits vs PanDerm's probe refitted (R0), T5 BCN five test folds vs R0 (E1): reported.
- Location: E5 PAD-UFES-20 re-run with training-environment validation, inside-reversed AUROC vs PanDerm's probe refitted (primary,
  single comparison), other cells reported; E2 protocol on the BCN folds vs R0 and R7_df, reported.

**Disclosure that goes with every v11 result.** DermLIP ViT-B/16 is also the encoder of one T2 / T3 comparator. v11 uses its frozen
image features (with PanDerm and a different head and selection), so a "beaten" verdict against that comparator partly reflects
combining the comparator's own features with others.

Budget: inside the US$20 cap for P1 + v8 (A72); spend logged in STATUS.md.
