# A73 exploratory amendment X1 (2026-12-19, author-authorised; frozen before any X1 fit or score)

**Status: exploratory.** Every X1 analysis reuses evaluation data that A73 am. 17 has already scored (PAD E5, BCN E2, HAM,
CBDebug). Results are marked "x" and support no confirmatory, fresh-test or clinical claim. Nothing registered before X1
(hypotheses, arms, settings, splits, results) is changed or rescored. Author's ceiling: US$25 cumulative including idle time. Gate before
every stage: spend + stage cost + other lane + max(US$1, 15 %) ≤ 25. Preflight and duplication audit: `PREFLIGHT.md`.

**Shared rules**

- **Data.** Splits, groups, presence vectors, placements, renders, masks and features are read through the am. 17 loaders, unchanged.
  New files go only to `/workspace/data/extensions/x1_followup/` (private) and `results/extensions/x1_followup/` (aggregate).
- **Frozen heads.**
  - A1–A6 use their locked (α, C) (`data.locked`). A7 and T0–T4 use their frozen am. 17 choices.
  - A head is refit with its scoring stage's thread count (A7 stage: 6 threads; A8 / A8-P3: 4).
  - A refit head must reproduce its saved scored predictions to < 1e-9 (A1, A3, A4, A7 against the A7 stage; T-heads against the A8 stage).
  - Otherwise the comparison is **unavailable**, reported as such, and no comparator is substituted.
- **Statistics.**
  - Paired grouped bootstrap, 10,000 draws, seed 20261215 (`boot.FoldBoot`), with shared draws for every arm of a dataset.
  - Groups: PAD patient; BCN lesion within split; HAM lesion; CBDebug image within split. Split means are equal-weighted, as registered.
  - The worst-position minimum is recomputed per arm inside every draw.
  - Reported:
    - point estimates;
    - paired differences;
    - 95 % intervals;
    - Bonferroni-adjusted intervals for the frozen families (k as stated) and two-sided bootstrap p (raw and × k, capped at 1);
    - valid and undefined draws;
    - images and groups.
  - An interval containing 0 is never read as equivalence.
- **Metrics.** AUROC; BACC, sensitivity and specificity at the registered threshold 0.5; clean → position mean |Δp|, flip rate and signed
  margin shift by class (`core.sensitivity_rows`).
- **Stopping.** A study (or a dataset within it) stops on any of:
  - leakage;
  - unauthorised data;
  - invalid geometry (render audit: any changed pixel outside the footprint);
  - failed reconstruction;
  - coverage below 50 % of the disc-present test rows of a dataset (A10 / A11);
  - the budget gate;
  - an unrecoverable implementation failure.
  The disposition is documented and independent work continues. No replacement experiment follows a disappointing result. No
  hypothesis is added after a result is seen.

## X1-P1A — A3 / A4 attribution (PAD E5, BCN E2)

- **Arms.**
  - **A3**: W + L, no erasure, locked (α, C). It is refit and must reproduce the A7 stage's saved A3 predictions to < 1e-9.
  - **A4**: reused from the P4 checkpoints, which were verified against the A7 stage.
  - **A4-noL**: the A3 architecture (W + L, no erasure) at A4's own locked (α, C). New, with no reference. Where A4's eligible flag set
    is empty, A4-noL = A4, which is checked.
  - **A1, A7, T1–T4**: reused from the P4 checkpoints.
- **Tests.**
  - clean;
  - reversed with the registered disc;
  - unseen square;
  - neutral disc;
  - no-change (disc-present reversed rows replaced as in P4.1 / P4.2).
- **Primary exploratory contrast (k = 2: PAD, BCN):** A4 − A3 on worst-position (min of inside / outside) reversed **square** AUROC.
- **Secondary family (k = 3 per dataset, worst-position reversed square AUROC):** A4 − A4-noL, A3 − A1, A7 − A3.
- **Descriptive:** the same contrasts per position and per test (disc, neutral, no-change, clean); location interaction
  (outside − inside) differences; BACC / sensitivity / specificity; shifts and flips.

## X1-P1B — triplet mechanism (PAD, BCN; HAM and CBDebug as extension)

- **Shared head.** Every arm uses the A8 head (`core.PairHead`), λ = 0 and no LEACE, unless named:
  - same frozen W features, training originals, splits and per-block standardisation (on the arm's own rows);
  - per-original total weight 1 and ||W||² / (2 C N_originals);
  - selection: C ∈ {0.3, 1, 3, 10, 30} on the mean of inside / outside training-environment validation AUROC, with the author's
    grid-failure rule (ties → smaller C);
  - threshold 0.5 for BACC.
- **Arms.**
  - **C0**: clean view only, each original once.
  - **C1**: T0 (saved).
  - **C2**: balanced single view. Within each training class, originals are ordered by sha1(image id) and given view = rank mod 3
    (0 clean, 1 inside, 2 outside); each original appears once.
  - **C3**: T1 (saved).
  - **C4**: T2 (saved).
  - **C5**: T3 (saved).
  - **C6**: T4 (saved).
  - **C7**: C2's view repeated three times at weight 1/3 each (exposure and numerical control; analytically equal to C2).
  - **C8**: not included. A position-randomised single-view baseline is operationally C2, and a multi-view, unmatched variant is not
    defined by existing cached views without new design choices.
- **Primary exploratory family (k = 5 per dataset; PAD, BCN)**, on worst-position reversed AUROC: C2 − C1, C3 − C2, C3 − C0, C5 − C3,
  C6 − C4.
- **Joint robustness-specificity family (k = 2 per dataset)**, from saved predictions with shared draws:
  - (T3 − T1 worst reversed gain) − (T3 − T1 clean gain);
  - (T4 − T2 worst reversed gain) − (T4 − T2 clean gain).
- **HAM, CBDebug:** the same rows, labelled extension.

## X1-P2 — A9 real-artifact transfer: **not run (blocked)**

No validated artifact pixel masks with documented provenance are on this machine (PREFLIGHT.md), and a download is not authorised. No
substitute is used.

## X1-P3 — A10 imperfect inference masks (PAD E5, BCN E2)

- **Images.** The registered clean and disc renders, unchanged. Only the lesion mask given to the lesion views (masked ‖ ring,
  v8feats) changes. It is perturbed on the 224 mask grid, with r_eq = sqrt(|M| / π) px.
- **Perturbations:**
  - **ero5**: keep p ∈ M with EDT_in(p) > 0.05 r_eq.
  - **ero10**: the same at 0.10 r_eq.
  - **dil5**: M ∪ {p : EDT_out(p) ≤ 0.05 r_eq}.
  - **dil10**: the same at 0.10 r_eq.
  - **tr10**: M shifted by round(0.10 r_eq) px in +x, zero-filled.
  - EDT is the Euclidean distance (scipy) to the nearest background (in) or mask (out) pixel.
  - **orig**: the saved, scored lesion features.
  - Invalid: an empty mask, or one that covers the whole grid.
- **Cohort.** Test images valid under every perturbation, matched across perturbations and arms. Exclusions are reported.
- **Arms.** A1, A3, A4, A7 are refit (reproduction < 1e-9) and applied with the perturbed lesion block. T1 and T4 are mask-independent
  controls (W only); their predictions are asserted identical across perturbations.
- **Measured:**
  - per image: IoU(M′, M), relative area change, actual disc overlap with M′ (inside and outside placements), invalid masks;
  - per arm × perturbation: inside / outside / worst reversed AUROC, BACC, clean AUROC, and change vs orig.
- **Frozen family (k = 16 per dataset):** Δ worst-position reversed AUROC (perturbation − orig) for 4 arms × 4 perturbations (ero5,
  ero10, dil5, dil10). tr10 is descriptive.
- **Pipeline identity check.** PAD clean features are re-extracted with the original masks and compared with the saved features.

## X1-P4 — A11 intermediate artifact overlap (PAD E5, BCN E2)

- **Overlap.** Disc footprint pixels inside the lesion mask / disc footprint pixels, on the 224 grid. The native-resolution overlap is
  also reported.
- **Levels and tolerance.**
  - Targets t ∈ {0, 0.25, 0.5, 0.75, 1}, tolerance ± 0.05.
  - The 0 and 1 endpoints are the registered outside and inside renders (audited ≤ 0.02 and ≥ 0.95).
- **Placement for 0.25 / 0.5 / 0.75 (geometry only):**
  - all integer (x, y) whose 27 px disc footprint lies inside the grid without touching its border;
  - minimise |overlap − t|, then the distance from the disc centre to the registered inside placement's centre, then y, then x;
  - the same disc size and appearance (P27.render geometry, black fill) on the same recipient.
- **Neutral control.** The same footprint in MEAN_RGB at each level; P4 neutral renders at the endpoints.
- **Cohort.** The disc-present reversed-test rows eligible at all five levels. Ineligible present rows are dropped from the reversed test
  at every level for every arm. Coverage is reported.
- **Arms.**
  - A1, A3, A4, A7 (refit; reproduction < 1e-9): each frozen position-specific head (inside-trained, outside-trained) is evaluated over
    all five levels, with no head switching. The lesion views use the original masks.
  - T1–T4: shared heads, refit at 4 threads (reproduction < 1e-9).
- **Reported:**
  - achieved overlap distribution;
  - AUROC, BACC and shifts vs overlap;
  - clean → level degradation;
  - grouped 95 % bands.
- **Frozen family (k = 4 per dataset):** on d(arm) = AUROC(level 0) − AUROC(level 1) of the inside-trained heads (reversed): A4 − A1,
  A7 − A1, T3 − T1, T4 − T2.
- Threshold-like behaviour is described, not tested.

## X1-P5 — B4 minority class: deferred

Not run unless every study above is terminal, a genuinely new training hypothesis is documented and the budget allows.

## Addendum A (2026-12-19 09:20 UTC, author-supplied donor data; appended before any A9 fit, render or score)

The author supplied a donor dataset at 09:14. It is downloaded once, read-only, to `/workspace/data/x1_donors/mendeley_j5ywpd2p27_v2/`
(zip sha256 `3516674e2527…`). Only its data are used; its code is not run. **X1-P2 (A9) is therefore unblocked and replaces "not run" above.**

- **Donor source.** Hossain et al., "A skin lesion hair mask dataset with fine-grained annotations", Mendeley Data v2,
  doi:10.17632/j5ywpd2p27.2, CC BY 4.0. It holds 500 CC0 ISIC 2018 dermoscopic images with manual binary hair masks.
- **Donor lesion masks.** These come from the ISIC 2018 Task 1 ground truth already on this machine. A donor without one is excluded.
- **Recipients.** BCN E2 (dermoscopic; modality-compatible) only.
  - PAD (smartphone) is excluded: dermoscopic hair is not taken to represent PAD artifacts.
  - HAM is excluded: its A1 / A3 / A4 heads exist only as saved am. 16 predictions (no verified refit path).
- **Donor eligibility (no outcome or test information used).**
  - Exclude: donor id among the BCN or HAM image ids, or in the ISIC 2019 metadata with a lesion id that BCN uses.
  - Exclude: perceptual hash (64-bit pHash, 8 × 8 DCT) within Hamming 8 of any BCN image.
  - Exclude: empty hair mask, or no lesion mask.
  - Patient overlap cannot be verified (no patient identifiers); it is not claimed.
- **Instance.**
  1. Donor image and masks are resized to a 224 grid, with nearest-neighbour masks.
  2. Hair pixels within 2 px (224 grid) of the donor lesion are removed, so no donor lesion tissue is transferred.
  3. Candidate windows are every 27 × 27 window (the disc's box) that does not intersect the dilated donor lesion.
  4. The instance is the window with the most hair pixels, ties → smallest (y, x).
  5. The donor is eligible if that window's hair fraction is ≥ 0.10.
  6. The transferred pixels are exactly the instance's hair pixels: opacity 1, no blending, no rotation or scaling beyond the 224 → native
     window resize. The donor window's native RGB is resized (bilinear) and the mask (nearest) to the recipient's native window.
- **Placement.**
  - The instance window is centred on the registered disc centre for inside and for outside: the same instance, size, orientation and
    pixel count, translated only.
  - Required on the 224 grid: inside ≥ 0.95 of the instance hair pixels in the recipient lesion mask; outside ≤ 0.02.
  - **Donor assignment:** eligible donors are ordered by sha1(recipient id + donor id). The recipient gets the first donor meeting both
    position requirements.
  - A recipient with none is excluded and reported. Coverage < 50 % of BCN disc-present test rows stops A9.
- **Variants on the disc-present reversed-test rows.**
  - real hair inside / outside;
  - matched neutral paste inside / outside (the same instance pixels in MEAN_RGB);
  - clean (existing);
  - the registered disc (existing synthetic baseline);
  - no-change check: rendering with an empty instance must equal the source bitwise (pixel audit; 0 changed pixels outside the
    instance for all renders).
  Ineligible present rows are dropped from the reversed test for every arm and variant.
- **Arms.**
  - A1, A3, A4, A7: refit at 6 threads, reproduction < 1e-9.
  - T1–T4: refit at 4 threads, reproduction < 1e-9.
  - The lesion views use the original masks. Features follow the P4 path (pdfeat W, v8feats lesion).
- **Primary exploratory family (k = 8):** for every arm, worst-position reversed real-hair AUROC, and arm − A1 for A3, A4, A7, and T2 − T1,
  T3 − T1, T4 − T2, T4 − A4 (worst position, real hair).
- **Descriptive:**
  - inside / outside AUROC, BACC, sensitivity, specificity;
  - outside − inside interaction;
  - hair − neutral paste;
  - hair − registered disc;
  - clean → hair shifts and flips by class.
- **Donor clustering.**
  - Intervals are lesion-grouped (registered).
  - In addition, for the shift / flip metrics, a donor-cluster bootstrap (10,000 draws, seed 20261215, donors resampled).
  - For the primary contrasts, a donor-block check: recomputed with each of 10 donor blocks (sha1(donor id) mod 10) removed; the range is
    reported.
  - Recipients per donor are reported.
- Natural-hair analyses (if any) are kept separate from this controlled transplantation.
