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

## Addendum B (2026-12-19 ~09:45 UTC, author request and approval of 09:20–09:40): X1-P6 cross-encoder generalisation (exploratory)

Frozen before any P6 extraction, fit or score. No P6 prediction exists. Earlier X1 / A73 results are unchanged: P6 refits nothing
from am. 17, and the PanDerm-L rows are the saved am. 17 A8 predictions, read as they are.

- **Encoders** (local weights only, no downloads; the author approved this list at about 09:40):

  | encoder | family | representation (one block; 8-view D4 mean) |
  |---|---|---|
  | DINOv2 ViT-L/14 | natural-image self-supervised ViT | v8feats `dino`: [CLS ‖ mean patch] averaged over the last 4 layers, 2,048-d |
  | ResNet-34 ImageNet (`smp-hub/resnet34.imagenet`) | supervised CNN | global average pool of layer 4, 512-d; DINOv2's ImageNet transform |
  | DermFM-Zero | dermatology vision-language | v17 / a3feat `dfz` extraction, pooled visual output (G), 1,024-d |
  | DermLIP PanDerm-B | dermatology vision-language (PanDerm-B trunk) | v8feats `dl` pool, 1,536-d |

  - Reference: PanDerm-L, the am. 17 A8 saved predictions (4 W blocks; not refit).
  - Images, renders, masks and placements are the registered ones. Whole view plus the v8 lesion-masked view (armv3.mask_image).
- **Cells.**
  - PAD E5: DINOv2-L, ResNet-34, DermFM-Zero. DermLIP on PAD is not repeated: am. 17 P4.3 is the prior result and is cited as is.
  - BCN E2 (rs0–rs4): DermLIP, DermFM-Zero, DINOv2-L, ResNet-34, in that order, each subject to the gate. BCN20000 is in the
    pretraining data of the dermatology encoders (Derm1M), so every BCN row of DermLIP and DermFM-Zero is marked
    "encoder may have seen these images".
- **Features.**
  - Cached features are reused where they exist:
    - DermFM-Zero BCN clean and both disc renders (`final/a3/dfz_bcn*`);
    - DermLIP BCN clean and 7,257 of the disc renders (`v8/feats/bcn_dl_*`, `bcnloc_*_new_dl_*`);
    - DINOv2-L BCN clean (`v8/feats/bcn_dino_*`).
  - Everything else is extracted on the GPU lane. Sources:
    - PAD: `final/loc/{clean,inside,outside}` PNGs plus the am. 17 `padx` extension renders;
    - BCN: the registered LOC renderer on the fly.
  - Every reused cache is checked by recomputing 16 seeded images with the same extractor: max |Δ| ≤ 2e-3 (fp16), or the cell stops.
    The first 20 renders must equal the registered renders bitwise.
  - Masked-view caches that are missing (DermFM-Zero BCN) are extracted last, only if the gate allows; otherwise the masking arms of that
    cell are reported as not run.
- **Arms** (heads trained independently per encoder; identical cohorts, splits, presence vectors, groups and validation sets):
  - Shared heads, A8 conventions:
    - C0 (clean only), T0, C2 (balanced single view, as Addendum P1B), T1, T2, T3, T4;
    - core.PairHead, per-original weight 1, ‖W‖²/(2 C N_originals), the A8 grids (C ∈ {0.3, 1, 3, 10, 30}; λ ∈ {0.01, 0.1, 1});
    - T2 / T4 erase the eligible triplet flags (core.leace_dxd);
    - selection by mean validation AUROC over the two positions under the author's grid-failure rule; threshold 0.5.
  - Position-specific heads:
    - M1, masking: the masked-view probe = core.A7 with erase off, on the encoder's masked block;
    - M2, masking + within-class LEACE: core.A7 with erase on.
    - Both use the A7 grid (α ∈ {0.5, 1} × C as above), the best validation AUROC at that position, and the training presence of the
      registered location task.
  - Choices are committed (choices_p6.json) and pushed before any P6 test prediction.
- **Endpoints.**
  - Clean AUROC, inside / outside / worst-position reversed AUROC;
  - BACC, sensitivity, specificity at 0.5;
  - clean → reversed shifts and flips.
- **Exploratory family:**
  - per cell, worst-position reversed AUROC for T1 − T0, T1 − C2, T3 − T1, T4 − T2;
  - Bonferroni over all cells run (k = 4 × cells).
- **Descriptive:**
  - M2 − M1, T4 − M2, C2 − T0, C0 − T0;
  - encoder × method interaction = (contrast)_encoder − (contrast)_PanDerm-L, with shared draws within a dataset (same test rows);
  - the cross-encoder median of each contrast.
- **Statistics.** As X1: 10,000 paired grouped draws, seed 20261215; PAD patients, BCN lesions within split; per-draw minimum for the
  worst position; split means equal-weighted.
- **Stop rules.**
  - A cell stops on: a failed cache check, a render mismatch, a material optimiser failure in every grid setting, or the budget gate.
  - It is reported as stopped, never replaced.
  - Negative transfer (contrasts < 0) is reported as found.
- **Deliverables:** `p6_cross_encoder.csv` (one summary table) and `p6_cross_encoder.png` (contrasts by encoder with 95 % CIs).

### Addendum B, implementation notes (appended 2026-12-19 ~10:05 UTC, before any P6 extraction, fit or score; before any A9 / A11 render, fit or score)

1. **P6 cache-check tolerance.** The cached features are float16 with values up to about 26 (DermLIP) and 15 (DINOv2), where one fp16
   step is 0.008–0.016. An absolute 2e-3 is therefore below the storage precision. The check is applied as
   max |Δ| / max(1, |cached|) ≤ 2e-3. This is the same bound for |x| ≤ 1 and fp16-relative above that.
2. **Addendum B timing.** Addendum B was committed at 09:39 UTC (f9c9665). The "~09:45" in its heading is approximate.
3. **PAD DermFM-Zero** is extracted from the registered E5 PNGs, as Addendum B states. The am. 3 cache `final/loc/feat_dfz_*` covers the
   E5 clean and present renders but not the 772 extension renders, so it is not used.
4. **A9 native window.** One fixed native size, round(27 · H/224) × round(27 · W/224), at both positions, so the transferred pixel set is
   identical inside and outside: translation only, as Addendum A requires. The 224-grid instance mask is resized to it with
   nearest-neighbour.
5. **A9 family.** Addendum A lists 7 contrasts under "k = 8". k = 8 is applied as frozen, which is conservative.
6. **A11 placement** runs inside the GPU lane's lock when the CPU lane is busy. It is label-free geometry and has no other change.

## Addendum C (2026-12-19 20:50 UTC): X1-P5 B4, frequency-based training margin (exploratory; registration frozen before any B4 fit on real data)

Authorisation: the author approved B4 execution under B4_AGENT.md (19 Dec), CPU only, at most 2 extra hours, within the US$25 ceiling.
On 19 Dec ~20:30 UTC the author also approved running the preflight and pushing this addendum while P6 scoring runs.
B4 **scoring** starts only after P6 scoring has finished or reached a documented terminal disposition.
Everything here is exploratory. It reuses data studied before, so no fresh-cohort claim, transfer claim or clinical claim is made.

**Previous outcomes seen.** PAD B0 BACC 0.636164 and B1 BACC 0.680648 (accuracy 0.751523) were known, as were the B2 / B3 offset results.
No B4 fit or score exists.

**Duplicate check.** No LDAM, true-class margin, Balanced Softmax or square-root reweighting has been fitted before on the six-class PAD
or seven-class HAM heads. `class_weight="balanced"` appears only in earlier binary location / shortcut probes. B2 and B3 fit prediction
offsets; B4 changes the training objective. Nothing is reused and nothing stops the study.

**Code.**
- `B4/b4_head.py` sha1 08e99854ab4d and `B4/test_b4.py` sha1 72b4e54663fc: the author's reference package, unchanged.
- `python -m unittest -v`: OK.
- Brief: B4_AGENT.md sha256 ca86fbb5669d.
- Driver: `x1.py` functions b4_pad_data, b4_ham_split, b4_fit_fold, b4_score, b4_rows, b4_draws, b4_boot, b4_ci, at the commit that adds
  this addendum.

**Cohorts and identities** (preflight, b4_preflight.json; no fit on real data).
- PAD-UFES-20, six classes: padgroup vF-img-PD folds.
  - 2,298 images, 1,373 patients, five disjoint outer folds, fold hash 9cc2d81c00ab.
  - Classes NEV / BCC / ACK / SEK / SCC / MEL; counts 244 / 845 / 730 / 235 / 192 / 52; every class is present in each fold's train, val
    and test.
  - Per-fold saved (α, C): (0.5, 1), (1, 0.3), (1, 0.3), (0.5, 3), (0.5, 1).
  - Saved B1 τ: 0.5, 0.5, 0.5, 0.5, 0.
  - Saved-decision parity: B0 0.636164, B1 0.680648, B1 accuracy 0.751523, all reproduced.
- HAM10000, seven classes: the original HAM_clean split.
  - Lesion-disjoint: zero lesion overlap between any two of train 8,207 / val 575 / test 1,232. One row lies outside all three splits and
    is unused.
  - No duplicate image ids; all 7 classes present in train, val and test; 1,232 test images from 1,154 lesions.
  - This choice was locked from identity checks alone, so the E6 rs0 fallback is not used.
  - (α, C) = (0.5, 10), frozen for HAM_clean (results/final/complete_rows/panderm_ham.csv), the same for all arms.
- DermNet is excluded from primary evidence, as the brief requires.
- Binary location labels are not used for either cohort.

**Features and heads.**
- Input: the exact matrix `m.m.features(m._t(blocks))` of the refitted vF-img-PD object, built from training-only transforms and not
  normalised again; one row per original training image.
- Arms (b4_head): ce, b4 (m[c] = 0.5 · (min n / n[c])^(1/4) on the true-class score only), uniform, sqrt_weight. There is no grid and
  no learned scale.
- Inference removes margins and weights. Raw argmax is recorded for each arm.
- Main decision: argmax(z − τ log π) with the **same B1 τ** for every head in a fold.
  - PAD: the fold's saved τ.
  - HAM: τ from {0, 0.5, 1} on the CE validation logits, maximum BACC subject to accuracy ≥ CE raw accuracy − 0.010, ties to the smaller
    τ.
  - There is no B4-specific search and no fallback.

**Analysis.**
- Primary family, k = 2: B4(τ) − CE(τ) pooled image-level BACC (macro recall over the fixed class set), in percentage points, one per
  cohort.
  - Intervals: ordinary 95 % and Bonferroni 97.5 % percentile intervals (quantiles 0.0125 / 0.9875).
- Bootstrap: 10,000 draws, seed 20261215, the b4_head.paired_bacc schedule.
  - PAD: patients drawn within held-out fold.
  - HAM: lesions drawn within the test set.
  - The same draws are used for every arm. Undefined and usable draws are reported; draws with a missing class are excluded from macro
    recall.
- Descriptive only:
  - raw B4 − B0, and the uniform and sqrt_weight controls;
  - accuracy, macro-F1, weighted F1, per-class recall and precision, worst recall, supports, confusion matrices;
  - paired accuracy changes vs B0 and B1;
  - log loss, multiclass Brier and calibration on raw probabilities, kept separate from adjusted decisions;
  - the PAD summary repeated without the 32 byte-identical images, without refitting.
- Consistent practical benefit is described only if B4 beats B1 in BACC on both cohorts, loses at most 1 pp of accuracy vs B0 on each,
  and keeps macro-F1 ≥ B1 on each. Intervals that include zero are called inconclusive. A PAD-only gain, or one matching the uniform
  margin, is stated as such. B1 stays the reference whatever the outcome.
- Secondary robustness: **not run, stated as "multiclass shortcut robustness untested".**
  - No cached clean / inside / outside views have been verified to match the six-class or seven-class vF-img-PD feature recipe, splits
    and labels.
  - Establishing that would need new extraction, which the brief does not allow.
  - The binary location tasks are not substituted.

**Stop rules.** Any of the following stops the affected cohort, recorded with a failed-attempt marker, with no retuning and no switch of
dataset:
- refit-vs-saved PAD test probability max |Δ| ≥ 1e-8 in any fold;
- non-finite values;
- a missing class;
- split leakage;
- non-convergence;
- the budget gate failing.

**Time.** Preflight estimate 0.52 h; synthetic fits were timed beside P6 scoring. The cap is 2 h, about US$0.37. One-time markers and
private checkpoints are used (PRIVX/markers, checkpoints/x1_b4).
