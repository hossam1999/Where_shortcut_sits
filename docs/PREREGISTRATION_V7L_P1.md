# Pre-registration: v7L method paper, phase P1 (matched controls, lesion-disjoint, clean validation)

Registered 2026-12-15, **before any P1 run, feature extraction or score**. Author's decision (2026-12-15) to prepare a method paper
around the final arm (v7L) against PanDerm (Yan et al., *Nature Medicine* 2025), following the planning branch
`v7l-q1-roadmap` (EXPERIMENTS.md, P0 and P1). This registration fixes what that plan left open. Amendment **A71** in
`docs/PREREGISTRATION_REPLICATION.md` points here. Nothing here changes any earlier result or verdict: the earlier v7L results
(round 7–8, P16, P23, P26, P27, A70) stay as they are, including their reversed-validation protocol, which is now disclosed in the
BMC manuscript.

## Why P1

The earlier v7L results leave four questions open (all confirmed in the repository on 2026-12-15):
1. **Lesion leak.** PanDerm's released BCN20000 split shares lesions between training and test (1,123 of 1,242 test images). On
   five lesion-disjoint re-splits, v7L vs the probe: weighted F1 +0.003 [−0.023, +0.032] (not improved), BACC / AUROC / AUPR better.
2. **Shift-aware tuning.** In the location tests, validation followed the reversed environment; v7L chose C on it while
   PanDerm's probe used fixed settings (`p26_panderm/location.py`, `p27_padufes/evaluate.py`).
3. **Unmatched controls.** v7 and v7L were never compared with the same artifact flags; two views without erasure and global
   (not within-class) erasure were never run.
4. **Image-level resampling.** The lesion-disjoint intervals resampled images, not lesions.

## Fixed elements (all experiments)

- **Data.** BCN20000 as released with PanDerm (`bcn20000.csv`, 12,413 images; labels = their 9 classes; `lesion_id` from the
  same file), images from the ISIC archive as in P26. CBDebug trap sets as in P16. No other dataset in P1.
- **Encoder.** PanDerm-Large, released weights `panderm_ll_data6_checkpoint-499.pth`, PanDerm code @ `fd7a807`, frozen. Hash of the
  weights file recorded before any feature is extracted.
- **Lesion masks.** The shared lesion U-Net masks used in P26 (`masks224`); no new mask model.
- **Artifact flags (BCN20000).** `results/replication/isic2019_artifacts/isic2019_artifact_flags.csv`: `mvig_in_roi`, `mvig_any`,
  `inkmark_in_roi` (missing = 0, as in P26), plus the synthetic `disc` flag in experiment E2.
- **Lesion-disjoint splits.** Exactly `p26_panderm/lesion_split.py`: `StratifiedGroupKFold(10, shuffle=True, random_state=0)`,
  groups = `lesion_id`; re-split k (k = 0–4): test = fold k, val = fold k+1, train = the rest.
- **Validation (new; primary).** Hyperparameters are chosen on validation data **without knowledge of the test shift**: E1 uses
  the natural (unaltered) validation fold; E2 uses validation images in the **training environment** (disc on 90 % of malignant,
  10 % of benign). Sensitivity (E2 only, reported beside, never used for a verdict): validation with the disc on 50 % of each class.
- **Heads.** Our arms: class-balanced logistic regression (`fastlr`, `wpow=1`), features standardised on training, C from the
  registered grid `armv3.CS`, chosen by mean(W-F1, BACC, AUROC) on validation (the v7L rule). PanDerm's probe: their
  `train_linear_probe` with their fixed settings (cost = D·C/100), training data only, as in P26.
- **Erasure eligibility.** Unchanged from `armv4.fit`: a flag is used only if every class has ≥ 3 training images with it and
  ≥ 3 without. For every arm × split, the flags actually used are recorded; an arm whose eraser used no flag is reported as such.
- **Code frozen at this commit:** `armv7.py` (v7), `armv7l.py` / `armv4.py` (v7L), `lesion_split.py`. The only new code is the
  global-LEACE eraser (below), the arm matrix runner and the lesion bootstrap, each with unit tests, committed before any fit.

## Arms (identical features, training images, validation rule and test images within each experiment)

| Arm | Input (PanDerm-Large) | Eraser | Question |
|---|---|---|---|
| R0 probe | Their LP feature (last-block CLS, their preprocessing), whole image | — | Published pipeline refitted |
| R1 balanced head | Same as R0 | — | How much is the head? |
| R2 mask only | Lesion-masked full frame (v7 pooling, D4) | none | Does removing context help? |
| R3 zoom only | ring_zoom crop (v7 pooling, D4) | none | Does magnification help? |
| R4 two views | [masked ‖ ring_zoom] (= v7 features) | none | Value of combining views |
| R5 v7 | Same as R4 | mask_cmc, mode (off / pooled / per-class) chosen on validation (`armv3.fit`) | The earlier solution |
| R6 global LEACE | Same as R4 | LEACE without class centring, shrinkage 0.1 | Does class conditioning add anything? |
| R7 v7L | Same as R4 | within-class LEACE (`armv4.leace`), shrinkage 0.1 | The candidate |

R5–R7 receive **the same flags** in every setting.

## E0 (P0) — checks before any fit (stop on failure; push before E1)

Manifest (image, lesion, diagnosis, split for the released split and each re-split); lesion overlap counts train/val/test (must be
0 for re-splits; 1,123 test images for the released split); class counts per fold; flag counts per class × fold and which flags
pass the eligibility rule; feature alignment (image-id order and SHA-256 of each feature file); a one-page evaluator table
(their `metrics.py` macro vs weighted AUROC / AUPR, W-F1, BACC) recomputing P26's probe numbers on the released split.

## E1 — natural 9-class task, five lesion-disjoint re-splits

Arms R0–R7 with the three ISIC flags. Each test fold scored once per arm. Metrics: W-F1 (PanDerm's headline metric), BACC,
weighted and macro AUROC and AUPR; per-class recall; reported per fold and averaged equally over folds.
- **Primary contrasts (family N, Bonferroni over 2, 97.5 % intervals):** N1 = R7 − R0 on W-F1; N2 = R7 − R5 on W-F1.
  "Improved" = the interval lies above 0. Secondary (descriptive, same intervals): the other metrics for N1 and N2;
  R7 − R4 (erasure), R7 − R6 (class conditioning), R4 − R1 (views), R1 − R0 (head).
- The released (leaky) split is also run for R0, R5, R7 and reported beside, never as a verdict.

## E2 — location test on lesion-disjoint folds (binary malignant vs benign)

Same five re-splits (lesions assigned before placement). Disc of 0.12 × image width, placed by
`wtss.synthetic.find_best_placements_for_mask` on the lesion mask: outside overlap ≤ 0.02, inside ≥ 0.95; only images feasible for
both (exclusions reported by class and lesion). Presence by `presence_vector` (seed 0): train = 90 % malignant / 10 % benign;
validation = training environment (primary); test = reversed (10 % / 90 %); plus the clean test (no disc) on the same images.
Arms: R0, R2 (masking alone), R4, and R5 and R7 each under two flag settings: **disc only** and **disc + three ISIC flags**.
- **Primary endpoint:** inside-lesion reversed-test AUROC, averaged equally over the five test folds.
- **Primary contrasts (family L, Bonferroni over 2, 97.5 % intervals):** L1 = R7 (disc + flags) − R0; L2 = R7 − R5 (both
  disc + flags). "Improved" = interval above 0.
- **Secondary (descriptive):** outside reversed AUROC; clean AUROC; clean-to-reversed loss; location interaction (inside minus
  outside benefit); W-F1, BACC; R7 disc-only vs disc + flags; the 50 %-validation sensitivity.
- **Guardrail:** clean-test AUROC is reported beside every stress-test result; a non-significant difference is never called
  equivalence.

## E3 — matched CBDebug comparison (descriptive)

P16's five trap splits, its split rule and PanDerm-Large features (the P16 v7L encoder). Arms R4, R5, R7 under **disc only** and
**disc + the seven trap-set flags**, on the original task and on the inside / outside location variants. Validation: the
original task keeps CBDebug's protocol (its validation comes from the trap-set test CSV, as published); the location variants use
validation in the training environment (primary) and P16's reversed validation (reported beside, to connect with P16). Crossed
split × image bootstrap (10,000). Reported: R7 − R5 under equal flags, and the change from adding flags within R5 and within R7.
No new verdict against CBDebug (P16 stands).

## E4 — natural artifact strata (descriptive, from E1 predictions)

BCN20000 test images of the five re-splits grouped before looking at errors: vignetting touching the lesion (`mvig_in_roi`),
vignetting elsewhere (`mvig_any` and not `mvig_in_roi`), none; missing flags kept separate. Per stratum: lesion and image counts,
class prevalence, per-class recall, mean recall over classes with ≥ 10 test images, and the paired difference in error rate
R7 − R0 with lesion-level intervals; the stratum × method interaction is estimated, not tested for a verdict. Sparse strata are
shown with counts and intervals only.

## Statistics

Paired **lesion-level** bootstrap within fixed folds: lesions are resampled with replacement within each test fold and every image
of a sampled lesion is kept together; the per-fold metric is computed on the resample and averaged equally over the five folds;
10,000 replicates, seed 20261215. E3 uses P16's crossed split × image bootstrap. Intervals condition on the fitted models (training
variability is not included; heads are deterministic). All per-image probabilities, fold and lesion ids, chosen C, eraser mode
and flags used are saved (`results/v7l_p1/`).

## Decision rules for the paper (fixed now)

| Outcome | Direction |
|---|---|
| N1 and L1 improved, and N2 or L2 improved | Lead with the method: v7L improves on PanDerm's probe on lesion-disjoint data and under artifact shift, beyond v7 |
| N1 / L1 improved, N2 and L2 not | Lead with the shared two-view representation; prefer the simpler v7; report v7L vs v7 as unresolved |
| Gains appear only with the extra flags (E2 / E3) | Quantify the label requirement; limit the claim to settings with artifact labels |
| L1 improved, N1 not | Claim robustness under artifact shift only; no claim of better ordinary accuracy |
| Neither N1 nor L1 improved | The method paper is not pursued; the BMC paper (location law and audit) is the publication |

## Budget and conduct

One GPU machine (≥ 24 GB), cap **US$6** for P1. Each test fold is scored once per arm; nothing is re-run after a test score is
seen except an engineering crash before scoring (logged). No change to arms, grids, flags, splits or endpoints after this
commit; any deviation is a dated amendment stating whether any P1 score had been seen.

---

## Part 2 (registered 2026-12-15, before any P1 run): first-time benchmarks and add-ons, so one machine rental covers P1

Same fixed elements, arms, heads, eligibility rule, shift-blind validation and lesion-level bootstrap as Part 1 unless stated.
Budget for Parts 1 and 2 together: **US$12** (replaces the US$6 of Part 1). Order on the machine: E0–E4 first; Part 2 only
after E0–E4 are pushed.

### E5 — PAD-UFES-20 location test with shift-blind validation (re-run of P27's location test)
P27's own split, masks, disc placements and presence (seed 0), but validation in the **training environment** (90 / 10)
instead of the reversed one; PanDerm's probe refitted with fixed settings as in P27. Arms R0, R2, R4, R5, R7 (disc only;
PAD-UFES-20 has no other artifact flags). Primary: inside reversed AUROC, R7 − R0; **patient-level** paired bootstrap
(PAD-UFES-20 `patient_id`), 10,000, seed 20261215. P27's earlier numbers stay as recorded; E5 is reported beside them.

### E6 — HAM10000, a first-time benchmark for v7 / v7L (PanDerm, *Nature Medicine* 2025, HAM10000 linear probe)
Target: PanDerm's HAM10000 linear-probe row (Supplementary Data Table 3: weighted F1 0.8252, accuracy 0.8306, as extracted by
search; **the machine reads the value from the supplementary PDF before any run and records it; if it differs, the PDF value is
the target and the difference is logged**). Data: HAM10000 with PanDerm's released split for it (if their repository ships one;
otherwise STOP E6 and report - no split is invented), images from the ISIC archive / Harvard Dataverse, official HAM10000 lesion
segmentations as lesion masks, `lesion_id` from the HAM10000 metadata, artifact flags from
`results/replication/isic2019_artifacts/isic2019_artifact_flags.csv` (HAM10000 images are part of ISIC 2019; missing = 0).
1. **Gate:** their code, their split, PanDerm-Large: weighted F1 within 0.05 of the target → reproduced (also reported at 0.03).
2. If reproduced: R0, R5, R7 on their split (reported) and R0–R7 on five lesion-disjoint re-splits built exactly as
   `lesion_split.py` (groups = HAM10000 `lesion_id`); primary H1 = R7 − R0 on weighted F1, lesion-disjoint, Bonferroni over 2 with
   H2 = R7 − R5; 97.5 % lesion-level intervals. If not reproduced: the same runs, descriptive only (no "improved").
3. Lesion overlap of their split is reported (as for BCN20000).

### E7 — DermLIP (Derm1M, ICCV 2025), a first-time competitor for v7 / v7L
Their repository (github.com/SiyuanYan1/Derm1M) and `script/linear_prob_benchmark.sh` define the full-shot (100 %) linear-probe
protocol, datasets and splits; the DermLIP weights are the released ones on Hugging Face (`HF_TOKEN` from the environment only).
1. The machine records the benchmark's dataset list and the published full-shot linear-probe values (paper or supplement table,
   page cited) **before any run**. Only datasets already prepared in P1 (HAM10000, PAD-UFES-20) or downloadable without an
   account are used; others are listed and skipped.
2. **Gate per dataset:** their script, their split, their metric, full-shot: within 0.05 of the published value → reproduced.
3. Comparison on each reproduced dataset: DermLIP's probe vs R7 (and R5) on their split; for HAM10000 also on the E6
   lesion-disjoint re-splits. Primary per dataset: R7 − DermLIP probe on the paper's headline metric, Holm over datasets;
   lesion- or patient-level bootstrap where ids exist, otherwise image-level (stated). Not reproduced → descriptive.

### E8 — label-free flags from MONET (*Nature Medicine* 2024) (exploratory)
MONET (github.com/suinleelab/MONET, released weights) scores every BCN20000 training image for the concepts that match our flags:
vignetting / dark corner (↔ `mvig_any`) and purple pen / ink (↔ `inkmark_in_roi`; MONET gives no location, so this is an
image-level stand-in). Rule fixed now: a MONET flag is 1 for the top-scoring training images, with the threshold set so that its
training prevalence equals the matching human flag's. R7 is re-fitted on the E1 and E2 folds with MONET flags instead of human
flags; reported R7(MONET) − R7(human) and R7(MONET) − R0 with lesion-level intervals; no verdict.

### E9 — annotation budget and practical metrics (descriptive, from cached features)
1. **Annotation budget:** R7 and R5 on E1 and E2 with artifact flags kept for nested random 5, 10, 25, 50 and 100 % of training
   images (flags of the rest set to 0 = unknown), three draws per fraction (seeds 0–2), same draws for both arms.
2. **Mask quality at inference:** E2 test images re-encoded with the lesion mask eroded and dilated by 10 % of the lesion's
   equivalent diameter; R7 and R2 trained as in E2, scored on the perturbed test masks; reported change in inside / outside
   reversed AUROC.
3. **Calibration and cost:** Brier score and ECE (15 bins) for R0, R5, R7 on E1 and E2; feature-extraction and inference time
   per image; peak GPU memory.

### Decision use
E5–E9 inform the paper's scope and limitations; only E6-H1 and E7 (where reproduced) can add "improved" claims, under their
own families. The decision table of Part 1 is unchanged and is applied to E1 / E2 only.

### Amendment 2026-12-15 (author; before any Part 2 score)
The order rule of Part 2 ("only after E0–E4 are pushed") is relaxed as recorded in A71 amendment 2: preparation and runs of
E5–E9 may run in parallel with E2–E4; E1–E4 keep GPU priority; nothing else changes.

### Amendment 2026-12-17 (author; trim of Part 2 before any E5 / E6 / E7 R-arm, E8 or E9 output exists)

The paper's model is now vF-img-PD (A73). Part 2 is changed as follows; nothing already scored is affected.
1. **Dropped:** E5, E6 and E7 for the R-arms (R0–R7). vF-img-PD and the competitors' own rows on the same data (A73 Amendment 3 and the
   Step 3 / location ablations) replace them. Already-saved competitor gate runs stay in `results/` as a record.
2. **E8 on vF-img-PD (reported):** MONET label-free flags, the registered rule (concept scores for vignetting / dark corner and purple
   pen / ink; thresholds set so each flag's training prevalence equals the matching human flag's), replacing the human ISIC flags in
   vF-img-PD's within-class LEACE on the BCN20000 lesion-disjoint folds: E1 natural task (W-F1 and the other E1 metrics) and E2
   location test (the disc flag stays, since it is known by construction). Reported: vF-img-PD(MONET flags) − vF-img-PD(human flags)
   and − the PanDerm-L probe, lesion-level intervals.
3. **E9 on vF-img-PD (reported):**
   - **Label budget:** on the PAD-UFES-20 E5 and BCN20000 E2 location tests, the artifact flags (disc and, for BCN, the ISIC flags) are
     kept for nested random 5, 10, 25, 50 and 100 % of training images (the rest set to 0 = unknown), three draws per fraction (seeds
     0–2); reversed AUROC inside / outside and clean AUROC per fraction. Answers how many artifact labels the erasure needs.
   - **Calibration:** Brier score and ECE (15 bins) for vF-img-PD and the PanDerm-L probe on the four Step 3 datasets and the PAD / BCN
     location tests, from saved predictions.
   - **Cost:** per-image time and peak GPU memory for each vF-img-PD component (PanDerm-L pass, per view; lesion segmenter; LEACE and
     head), on this machine, for a later efficiency study.
   - **Dropped:** the mask-erosion / dilation test (the ablation shows the lesion views add nothing to robustness: A5 ≈ A4).
4. **Kept:** the write-ups `docs/V_SERIES_RESULTS.md` and `docs/V7L_P1_RESULTS.md`, then "P1 MACHINE DONE".

