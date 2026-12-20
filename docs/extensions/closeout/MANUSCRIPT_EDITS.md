# Manuscript consolidation: proposed edits (A73 closeout task 4, 2026-12-20)

These are proposed edits to `manuscript_bmc/manuscript.tex` and `additional_file_1.tex`. No submission or external message was made, and
`manuscript.tex` is unchanged: the author decides what enters the text.

**Evidence labels:**
- **[R]** prior reproduction (audit of published methods);
- **[C]** originally registered or confirmatory results (pre-registrations, am. 17 registered contrasts);
- **[x]** reused-data exploratory follow-ups (X1, X2, X2-C/D, X3).

The labels are never mixed in one claim.

## 1. Structure of the main text

1. **Lead with the matched masking-by-location interaction [C].** Keep the current first Results subsection. Add one sentence giving the
   matched-trap interaction as the headline estimand: the outside-minus-inside benefit of masking, 0.15–0.38 reversed AUROC, in all four
   cohorts.
2. **New figure: PAD and BCN overlap curves [x].** Source: X1 A11 (`results/extensions/x1_followup/a11_overlap.csv`). Panels: AUROC vs
   disc–lesion overlap 0 / 25 / 50 / 75 / 100 % for A1 (masking), A4, A7, C2, T1–T4 and X2-A.
   - **Masking falls steadily as overlap rises:** BCN 0.849 → 0.450; PAD 0.841 → 0.424.
   - **The constraint arms are flat:** T4 0.881–0.882; C2, X2-A and X2-B within 0.002–0.006 (X2 A11 tables).
   - **Caption:** synthetic disc; placement coverage 100 %.
3. **Augmentation and erasure ablations [x].** A compact table drawn from `results/extensions/closeout/method_matrix.csv`:
   - rows C2 (balanced single view), X2-A, X2-B, X2-C, X2-D, T2, T4;
   - columns PAD / BCN / CBDebug clean and reversed, plus BCN hair;
   - with supervision, training views, required annotations and inference requirements.
   - **Message:** view balance (C2) explains most of T1's multi-view gain; disc-presence LEACE adds 0.1–0.3 AUROC points; location
     encoding adds nothing; natural-artifact flags drive CBDebug (0.45 → 0.62 single-view; T2 / T4 0.69).
4. **Real donor hair transfer [x].** A9: BCN, 4,392 recipients, 389 donors, transplanted. Report T4 − T2 +0.011, and that A4 / A7 are no
   better than A1 under real hair. State plainly that the hair is transplanted, not naturally occurring.
5. **CBDebug and the compatible published comparison [R] + [x].**
   - Keep the published 0.580 ± 0.116 and the qualified reproduction 0.498 ± 0.110 (618 test images, 3 seeds) as they are.
   - Add the intersection-only paired comparison (`results/extensions/closeout/baseline_audit.csv`), labelled intersection-only. It does not
     replace the original benchmark, and headline values are not subtracted.
   - Show the differing training information: BioMedCLIP concepts and feedback vs PanDerm-L with artifact flags.
6. **Make the selected method visible in every applicable table.**
   - **T4** is the provisional full method for robustness; **C2** is the essential simple comparator.
   - Mark missing cells with reasons:
     - "not run: HAM split overlaps (507 lesions)";
     - "identity with X2-A (no natural flags on PAD)";
     - "cancelled by the author (X2-C optional extras)";
     - "untested (other encoders / overlap levels) for X3".
7. **Operating point [x].** One sentence plus a supplementary table: T4's low sensitivity at 0.5 (BCN 0.593, CBDebug 0.190) is an
   operating-point property. Moving the threshold to the training prevalence (T4-prior) gives the same balanced-accuracy gain as
   re-weighted training (balanced, X3): +0.02 BCN, +0.08–0.09 CBDebug. AUROC is unchanged.

## 2. Supplement (Additional file 1)

- **Unsuccessful variants:**
  - X2-B (location encoding);
  - X2-C / X2-D (failed the locked T2 target);
  - X3 (incremental effect not established);
  - B4 (no consistent multiclass benefit);
  - P6 cross-encoder T3 / T4 gains not reproduced.
- **Threshold controls:** T4-prior and balanced.
- **Correction log:**
  - X1 regenerator NaN fix;
  - X2 Correction 1 (import-name isolation; PAD A11 / square resumed after verification);
  - X2-C/D Correction A (reference-reader layout, before any fit);
  - X2-C/D optional extras cancelled by the author;
  - PAD P6 DINO identity stop (5.9e-5).
- **Detailed diagnostics:**
  - CBDebug audit (trap reversal of every natural flag; per-arm artifact-count strata);
  - tilt weights;
  - donor-block sensitivity;
  - flips and false-positive costs.
- **Deduplicate display rows only** (for example, the repeated "vs C2" rows in the X2 A11 table). The underlying files are never edited.

## 3. Disclosures to add or strengthen

- **HAM:** the P1B HAM split shares 507 lesions between training and test, so it is excluded from X-series inference.
- **CBDebug grouping:** CBDebug groups are image ids. Patient identity is unavailable, so the bootstrap cannot account for patient
  clustering.
- **Encoder pretraining overlap:** PanDerm, DermLIP and DermFM-Zero pretraining may include evaluation images (flagged per row in P6).
- **Hair:** the hair is transplanted, not naturally occurring, and only on BCN.
- **No independent validation:** every X-series result reuses examined data. Repeated splits are dependent. Selection is retrospective.
- **Operating points:** balanced-accuracy gains depend on prevalence and on the threshold.

## 4. One-page supervisor summary (proposed new final page)

**Question.** Does ROI masking protect classifiers when the artifact lies inside the ROI, and what works instead?

**Answer [C].** No. Masking protects 0.15–0.38 AUROC less when the artifact is inside the ROI, in four cohorts and in published methods'
own settings. Within-class constraints (concept erasure on whole-image features) keep performance.

**Selected method (retrospective, exploratory).**
- **T4** is the provisional full method: triplet training, LEACE on disc presence and natural-artifact flags, and a consistency penalty.
  It has the best ranking on BCN disc and hair and ties T2 on CBDebug.
- **C2** is the essential simple comparator: one balanced view per original.
- **X2-A** adds a small, consistent gain over C2 when only disc labels exist.
- **For balanced accuracy,** move T4's threshold to the training prevalence rather than retraining (X3 / balanced add nothing beyond this).

**Reproduce and improve.**
- 6 of 14 published methods reproduced (some with qualifications); 7 did not, and 1 is preliminary.
- On their own tests, the registered variants outperformed three reproduced methods (including CBDebug, P16 arm b 0.766 vs 0.498 on the
  identical 618-image tests) and not three others.
- The X-series arms are compared with the reproduced CBDebug only on an intersection of rows (closeout audit). That comparison does not
  replace the original benchmark.

**Outstanding limitations.**
- No independent validation set.
- HAM overlap; image-only grouping in CBDebug.
- Possible encoder-pretraining overlap.
- Transplanted hair.
- Multiclass (B1) kept separate and not improved.
- Clinical operating points not studied.
