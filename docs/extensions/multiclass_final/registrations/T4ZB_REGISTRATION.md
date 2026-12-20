# T4ZB-20261220-v1 — binary T4-Z for the manuscript tables (registered before any T4-Z fit)

Author request 2026-12-20: compare the new solution (T4-9-Z's change: the lesion ring-zoom view) against the normal T4 in every table of
the manuscript draft (Tables 1–4). Completed experiments are not rerun: every T4, probe (A0), masking and CBDebug number is read from the
saved predictions / results; only T4-Z is new. Exploratory, reused test data, descriptive (no pass rule, no selection).

## T4-Z
The manuscript's T4 (A8 arm T4: within-class LEACE on the eligible flags, disc-consistency penalty, PairHead) **with each split's frozen
T4 setting** (choices_a8.json, choices_a8_p3.json; no grid, no selection) and the PanDerm-L ring-zoom view (armv7.ring_zoom crop of the
clean-image lesion mask, CLS and mean of the last four blocks, D4 mean) appended as two blocks to every row and render T4 uses
(training clean / inside / outside, validation, reversed test inside / outside, clean test, transferred-hair / neutral renders).
Ring features: existing caches (BCN v7l_p1, PAD v8 padloc + 1,544 newly extracted padx renders from the existing PNGs, CBDebug v8 a3,
hair X1 v8); identical crop and pooling code. **T4-Z needs a lesion mask (box) at inference; T4 did not.**

## Outputs (Tables 1–4, T4-Z next to T4)
- Table 1: reversed-test AUROC per position (BCN, PAD), T4-Z − probe and T4-Z − T4 (95 %; A8 FoldBoot, lesions BCN / patients PAD).
- Table 2: ISIC (CBDebug splits) on the manuscript's CBDebug intersection where reconstructible from saved files: no-disc AUROC and
  worse-position reversed AUROC; T4-Z − CBDebug and T4-Z − T4. If the intersection cannot be rebuilt from saved files, report the full
  T4 test population and say so.
- Table 3: worse-position AUROC, BCN disc, PAD disc, BCN transferred hair; T4-Z − T4 (95 %).
- Table 4: balanced accuracy, sensitivity, specificity at 0.5 and at the training prevalence, minimum over positions (BCN, PAD, ISIC).
Figure 3 (other encoders) has no ring features and is not extended.

## Budget
Ceiling US$28 incl. US$1 reserve (author); forecast ≈ 1 h (≈ US$0.2) concurrent with MILK10k route Z.
eb93e33b72ccb3f17b6f50f32f77c78e64224241d81b33c30508cb9b7d4da9db  t4zb.py (pre-tables version)
