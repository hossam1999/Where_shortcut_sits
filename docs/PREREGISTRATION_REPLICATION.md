# Pre-registration: replicate three papers, compare our method on their tests, then the location test

Committed 2026-11-16, **before any of our methods (arms a, b, c) is run on any test set** of these papers. Phase-0 facts
(page and table numbers) are in `docs/REPLICATION_STATUS.md`; the plan is in `docs/REPLICATION_PLAN.md`. Anything decided
after a result is seen is labelled **exploratory** in every table and text. Amendments are allowed only if they are
stricter, or if they are forced by a fact we could not know now (data access, code that does not run). Each amendment is
dated and committed before the runs it affects.

## 0. Common rules

- **Same data and metric.** Every head-to-head number uses the paper's splits, images, backbone and metric. Their method
  and ours are scored on the identical test images (inner join on image id; the number of dropped images is reported).
- **Selection on validation only.** Every setting of ours (and every setting of theirs the paper leaves open) is chosen on
  the paper's validation split. The test set is scored once per setting. No setting is changed after a test result is seen.
- **Seeds.** P1: 10 training seeds (0–9). P2: 5 (0–4). P3: 5 (0–4), or 3 (0–2) if one training run of the slowest P3
  method takes more than 10 GPU hours on this machine. The P3 seed count is decided from a timing run of 1 seed and written
  into this file (as a dated amendment) **before** the full P3 runs. No seed is dropped. A failed run is rerun with the same seed;
  if it still fails, it is reported as failed.
- **Data split seeds are the papers' own** (P1 `np.random.seed(1234)` in their dataset code; P2 `np.random.default_rng(0)`;
  P3: the split we rebuild, fixed before any run, seed 20261116). Training seeds change only initialisation, data order and
  augmentation.
- **Predictions** (image_id, seed, method, test set, scores) are saved for every run under `$WTSS_DATA/replication/<paper>/`
  (never committed); summaries go to `results/replication/<paper>/`.
- **Software deviation (approved 2026-11-16).** Their code runs with torch/lightning/captum raised to CUDA 12.8 builds,
  because the pinned versions cannot run on this Blackwell GPU. Every code change is a `.patch` in `third_party/<paper>/`.

## 1. "Reproduced"

Our mean over seeds of the paper's own method, on the paper's metric and test, against the paper's number.

| paper | target (paper's own method) | reproduced if |
|---|---|---|
| P1 cardiomegaly | Masked 0.77 ± 0.09 AUROC (Table 1, with SPC) | \|ours − 0.77\| ≤ 0.09 (1 SD) |
| P1 pneumonia | ActDiff 0.68 ± 0.05 AUROC (Table 2, with VPC) | \|ours − 0.68\| ≤ 0.05 |
| P2 | RR-ClArC 0.76 accuracy, biased test (Table 1, ISIC 2019) | \|ours − 0.76\| ≤ 0.03 |
| P3 | ISNet 0.775 macro-F1 on the deceiving-bias test (Table 1, COVID-19) | \|ours − 0.775\| ≤ 0.03 |

- P3 reports ± 0.008, but this is a Bayesian SD over test images for one trained model, not a spread over seeds. We treat
  P3 as "no seed spread reported" and use 0.03. P2 reports no spread.
- Every other method of each paper is reported against its paper number with the same rule (P1: its own SD; P2, P3: 0.03).
  These are descriptive; only the targets above gate a verdict.
- **P3 test identity.** The 1,515 BIMCV COVID-19 images are not published as a list, so the P3 test is **rebuilt by P3's rule,
  not the identical image list** (`docs/REPLICATION_STATUS.md`). P3 verdicts are allowed only on this rebuilt test, and only if
  ISNet is reproduced on it. The proxy test (held-out BrixIA + CheXpert, run while BIMCV is not available) carries **no
  verdict**: it is labelled "not P3's test" everywhere.
- **If a paper's target is not reproduced**, we report the gap with numbers, and no "beaten" claim is made for that paper. The
  head-to-head table is still reported, labelled "against our (non-reproducing) run of their method".

## 2. "Beaten"

For each comparison below, "theirs" is **our run** of the paper's best method (same seeds, same test images), not the
paper's printed number.

Our arm beats theirs if both hold:
1. our mean over seeds is higher than theirs, on the paper's metric;
2. the paired difference (ours − theirs) has a 95% CI above 0, and its Holm-adjusted p < 0.05.

The CI and p come from a **crossed seed × image bootstrap** with 10,000 replicates, as in `src/wtss/stats_crossed.py`. Each
replicate resamples seeds (multinomial) and draws one Poisson(1) weight per test image, shared by every seed and both
methods. Seed i of ours is paired with seed i of theirs. Each replicate recomputes the metric per seed from the weighted
images (AUROC; accuracy; macro-F1) and averages the per-seed differences. The CI is the 2.5–97.5 percentiles. The p-value is
p = min(1, 2·min(P*(Δ ≤ 0), P*(Δ ≥ 0))). The same estimator is extended to accuracy and macro-F1 (unit-tested against the
AUROC version) before any run.

**Holm family: all 10 head-to-head comparisons across the three papers**, adjusted together at α = 0.05.

| # | paper / task | theirs (best in paper) | ours | metric |
|---|---|---|---|---|
| 1–3 | P1 cardiomegaly | Masked | a, b, c | AUROC, reversed test |
| 4–6 | P1 pneumonia | ActDiff | a, b, c | AUROC, reversed test |
| 7–9 | P2 | RR-ClArC | a, b, c | accuracy, biased test |
| 10 | P3 (original benchmark) | ISNet | c only | macro-F1, deceiving-bias test |

On P3's original benchmark, every training image carries its class's mark (artifact = label), so the within-class
difference does not exist and mask_cmc cannot be estimated. Arms a and b are therefore not run there; only U-MtE (arm c) is.

## 3. Our arms (fixed now)

The **artifact label** each arm uses at training time only:
- P1: hospital source (NIH = 0, PadChest = 1) for cardiomegaly; view (AP/PA) for pneumonia.
- P2: microscope inserted (yes/no).
- P3: corner mark present (90/10 variant and location test only).

None of our arms uses anything at test time except the image (and its ROI mask where the arm masks).

**a) mask_cmc on their backbone (same-backbone comparison).** For each seed, take their trained network:
- P1: the Masked ResNet-18 (both tasks), with its own input pipeline, so images are masked by their mask;
- P2: the Vanilla ResNet-50 (`resnet50d`), unmasked input, since that is what it was trained on and P2 has no masked method;
- P3: the U-Net lungs-only DenseNet-121 (90/10 variant and location test only).

Then:
1. Extract the penultimate features (global-average-pooled: 512 / 2048 / 1024-d) for train, validation and test.
2. Project out the within-class artifact mean differences: `cmc_directions` → `Projector` (`scripts/round8/candidates.py`),
   extended to K classes on 2026-11-16 with tests in `tests/test_round8.py`. The mode, pooled or per_class, is chosen on
   validation.
3. Refit the linear layer on the training set. The refit is a logistic regression, binary or multinomial; class-balanced
   weights; C ∈ {0.01, 0.1, 1, 10}; chosen on validation.

In P2, only class MEL has images with and without the artifact in training, so there is exactly one δ and the two modes coincide.

**b) Our frozen-encoder pipeline.**
- Encoder: DINOv2 ViT-B/14 @ 518 px, frozen, CLS token, L2-normalised.
- Input: ROI-masked images (P1 and P3 images are upsampled from their 224-px copies).
- ROI per task:
  - P1 cardiomegaly: PSPNet lungs ∪ heart (TorchXRayVision `chestx_det`, p > 0.5). Cardiomegaly evidence is the heart, which
    a lung-only mask removes.
  - P1 pneumonia: PSPNet lungs.
  - P2: lesion mask (HAM10000 manual; U-Net for BCN/MSK, as in E13).
  - P3: PSPNet lungs.
- Head: mask_cmc, with the same mode and C grid and validation rule as arm a.

**c) U-MtE** (`src/wtss/umte.py`), label-free:
- `UMtE("dino518").fit(train_images, train_rois)` with the same ROI as arm b;
- no artifact labels and no artifact examples;
- head: class-balanced logistic regression on `transform` features, C on validation.

**Validation rule per paper** (the same for their open settings and ours):
- **P1**: the paper's validation split. As in their code, it carries the reversed site/view link. The selection metric is
  AUROC. Their models select their epoch and settings on this split too.
- **P2**: the paper's validation split, scored twice: clean, and biased (microscope in every image, as the biased test). The
  selection metric is the mean of the two accuracies. It chooses λ ∈ {10, 50} and the layer (last 3 ResNet blocks) for RRR and
  RR-ClArC, which the paper leaves open, and our C and mode.
- **P3**: the paper's validation split with its marks (biased validation, as in the paper). The selection metric is macro-F1.

## 4. Metrics reported for every method

| paper | head-to-head metric | also |
|---|---|---|
| P1 | AUROC, reversed test | "clean": within-site (or within-view) AUROC on the reversed test, mean of the two strata, where the shortcut cannot help |
| P2 | accuracy, biased test | macro one-vs-rest AUROC (biased test); clean-test accuracy and macro AUROC |
| P3 | macro-F1, deceiving test | macro-F1 on biased and standard tests; macro one-vs-rest AUROC on all three; standard (mark-free) test = clean |

Mean ± SD over seeds is reported for every metric. A method that gains robustness while losing more than 0.03 in clean
performance against the standard model is flagged in the table ("buys robustness with diagnosis").

## 5. Phase 4: location test (the thesis question inside their setups)

In each setup the data, splits, backbones and methods stay identical. The same synthetic artifact (shape, size and opacity
fixed per setup) is placed at three positions relative to the ROI:
- outside: overlap ≤ 0.02;
- border: overlap in [0.40, 0.60];
- inside: overlap ≥ 0.95.

Placement uses `find_best_placements_for_mask` (`src/wtss/synthetic.py`) with targets 0, 0.5, 1.0. Only images where all
three positions are feasible are kept, so every position uses the same images. The number excluded and their label mix are
reported.

**Correlation.**
- Binary tasks: training 90/10 (artifact in 90% of positives, 10% of negatives). Tests: correlated 90/10, reversed 10/90, and
  clean (no artifact).
- Multi-class tasks: an attacked class (P2: MEL; P3: COVID-19) has the artifact in 90%, the other classes in 10%. Reversed:
  10% / 90%.
- Presence is set per image by `presence_vector` (stable hash of image id, label, seed and environment), independent of position.

| setup | base data | ROI | artifact | methods |
|---|---|---|---|---|
| P1 | cardiomegaly, P1's **No-SPC** split (site independent of label, so the tube is the only induced shortcut) | PSPNet lungs ∪ heart | radio-opaque tube `draw_tube`, 43 × 6 px at 224 px (= the 100 × 12 px at 518 px of our chest sweep, `TUBE_GEOMETRY`) | Standard, Masked (their circle), GradMask, ActDiff, RRR (masks for these = the ROI), ours a, b, c |
| P2 | ISIC 2019, P2's split | lesion mask | P2's operation (pixels set to black), as a **filled black disc** of diameter 0.12 × image width. The vignette itself cannot be moved inside a lesion; the disc keeps its colour and operation. | Vanilla, RRR, RR-ClArC, ours a, b, c |
| P3 | P3's data and split (proxy until BIMCV), marks moved | PSPNet lungs | P3's white mark (triangle; 10% of the image side), single mark type for the attacked class | DenseNet, U-Net lungs-only, ISNet, ours a, b, c |

P3 also runs a **90/10 variant of its original corner benchmark**: marks in the upper-left corner as in P3, but present
in 90% of the attacked class and 10% of the others, so that mask_cmc applies.

**Reported per position:**
- reversed-test AUROC (binary; attacked class one-vs-rest for P2/P3) and the paper's metric;
- each method's gain over standard training (reversed AUROC, paired, crossed bootstrap);
- the **crossover** = gain outside − gain inside, with a 95% CI;
- clean AUROC.

**Registered expectations** (tested with the crossed bootstrap, Holm over methods × setups within this phase):
- E-L1: for methods that act only outside the ROI (Masked, ISNet, U-Net lungs-only, RRR/GradMask with the ROI mask), the
  crossover is > 0 (CI above 0), and the gain inside is ≤ 0 or its CI includes 0.
- E-L2: for mask_cmc (arms a and b), the gain inside is > 0 (CI above 0) in every setup.
- E-L3: for U-MtE (arm c), the gain inside is > 0 (CI above 0) in every setup.

Each expectation is reported as supported, not supported, or contradicted, per setup, whatever the outcome.

## 6. What we will and will not claim

- "Beats X on P# by Δ [CI]" only if section 2 holds for that comparison, after Holm, and the paper's target is reproduced.
- Proxy-test (P3 before BIMCV) and exploratory results never support a "beats" or "reproduced" statement.
- A comparison that does not meet the rule is reported as "not beaten", with its numbers.

## Amendments

**A1 (2026-11-16, before any run; a fact from P1's code, found after the first commit).** P1's runner
(`scripts/run_seeds.sh`) uses the seeds **1234, 3232, 3221, 9856, 1290, 1987, 1111, 6400, 8888, 0451** (the last is
passed as the integer 451). `training.py` and `configuration.setup_dataset` pass this seed to the dataset, so **each P1 seed
draws its own balanced cohort and train/valid/test split** as well as its own initialisation. P1 therefore uses these 10
seeds, not 0–9, and the split is not fixed at 1234. Consequences:
- arms a, b and c are fitted and scored separately per seed, on that seed's split;
- the pairing of ours with theirs stays within seed (same split, same test images);
- in the crossed bootstrap, test images are shared across seeds only where the splits overlap. The estimator handles this
  already (one Poisson weight per image id).

Section 0's statement about "P1 `np.random.seed(1234)`" is replaced by this paragraph.

**A2 (2026-11-16, before any phase-4 run; reason: compute cost).** The full plan needs ~1,500–2,000 GPU-hours on this
machine (one 16 GB RTX 5060 Ti), about two-thirds of it in phase 4. By the author's decision, phases 2–3 stay exactly
as registered (all seeds, all methods, the papers' tests). Phase 4 (section 5) is reduced as follows:
- **Positions:** inside (overlap ≥ 0.95) and outside (overlap ≤ 0.02) only. The border position is dropped. The
  crossover (gain outside − gain inside) is unchanged. Images must be feasible at both remaining positions.
- **Seeds:** 3 per arm (P1: the first three of P1's list, 1234, 3232, 3221; P2 and P3: 0, 1, 2).
- **Methods per setup:**
  - standard training;
  - the paper's main method: P1 Masked; P2 RR-ClArC; P3 ISNet;
  - the paper's best other method among those we run, fixed from the papers' own tables and not from our results:
    - P1 GradMask (cardiomegaly Table 1: GradMask 0.74 > ActDiff 0.73 > RRR 0.57; the P1 location setup is cardiomegaly);
    - P2 RRR (the only other method of P2 that we run);
    - P3 U-Net lungs-only (Table 1 deceiving test 0.618; the best non-ISNet model there);
  - ours: arm a (mask_cmc on their backbone) and arm c (U-MtE). Arm b and the other paper methods are dropped from phase 4.
- **Unchanged:** the tests (correlated, reversed, clean), metrics, the crossed bootstrap, Holm within phase 4, and
  expectations E-L1 to E-L3 (applied to the methods that remain).
- After P1's phases 2–3 finish, real GPU-hours per run and a new total estimate are reported to the author. Work stops for
  the author's decision if the remaining total exceeds ~4 weeks.

**A3 (2026-11-16, before any affected run; reason: compute; author's decision).**
1. **Seeds.**
   - P2, P3 and all of phase 4: **1 training seed** (seed 0). P2 and P3 each report a single trained model, so this matches
     their protocol.
   - P1: **3 seeds**, the first three of P1's list (1234, 3232, 3221). P1's claim is a 10-seed mean with an SD up to 0.09, so one
     seed cannot test it. This replaces section 0's 10 seeds for P1's phases 2–3. Phase 4 uses 1 seed for every setup,
     P1 included (P1: seed 1234), which replaces A2's 3 seeds. (Wording corrected 2026-11-16, before any phase-4 run.)
   - Runs with seed 0 (P2, P3) and seed 1234 (P1) go first, so single-seed results exist early.
2. **Statistics with 1 seed** (P2, P3, phase 4): the same paired bootstrap, over test images only (one model run per method,
   the same images, 10,000 replicates, Poisson weight per image). **Training-seed variance is not included**, and every such
   table states it. "Beaten" there means "beaten for this training run". The Holm family and the "beaten" rule are otherwise
   unchanged.
3. **P1 verdicts** use the 3-seed mean, the registered "reproduced" rule (within the paper's SD) and the crossed seed × image
   bootstrap over the 3 seeds, with the note that the paper used 10 seeds.
4. The P3 seed-count rule in section 0 (5, or 3 if > 10 GPU-hours) is replaced by item 1.

**A4 (2026-11-16, before any affected run; reason: scope, the supervisor's actual request; author's decision).**
1. **Methods re-run in phases 2–3:** each paper's best method plus the standard baseline (to validate the setup).
   - P1: Standard, Masked, ActDiff, on both tasks, 3 seeds (A3).
   - P2: Vanilla and RR-ClArC, 1 seed.
   - P3: DenseNet and ISNet (item 2).
   - All other baselines (P1 GradMask, RRR, Adversarial; P2 RRR, P-ClArC, rP-ClArC; P3 U-Net lungs-only, RRR, GAIN, …) are
     **cited from the papers, not re-run**.
   - The exploratory P1 "Masked as described" runs are dropped as well.
   - The "reproduced" targets and the 10 head-to-head comparisons (section 2: ours vs P1 Masked, P1 ActDiff, P2 RR-ClArC,
     P3 ISNet) are unchanged.
2. **P3 original benchmark.** The released `COVIDIsNet.pt` (P3 README, Google Drive) is a pickled `IsDense` object with no
   metadata. Its name, unlike `FacesSyntheticBiasISNet.ckpt` and `ISNetDogsSyntheticBias.ckpt`, marks it as the COVID-19 model
   *without* synthetic marks (Table 2). It is therefore not the Table 1 model. We **train 1 ISNet and 1 DenseNet** on the
   synthetic-mark benchmark (seed 0). `COVIDIsNet.pt` is scored on the rebuilt o.o.d. test against Table 2 only, as a check that
   the rebuilt test matches P3's.
3. **Phase 4 only in two setups** (1 seed each); **no phase 4 for P2**.
   - **P1 cardiomegaly:** inside vs outside the lungs ∪ heart ROI. Methods: Standard, Masked, ActDiff, plus ours (arms a and c).
     This replaces A2's GradMask with ActDiff.
   - **P3:** P3's marks moved **inside the lungs**, compared with P3's original corner (outside) runs. Methods: DenseNet, ISNet,
     ours.
     - In P3's own design every training image carries its class's mark (artifact = label), so mask_cmc (arm a) cannot be
       estimated there; only U-MtE (arm c) applies.
     - **Whether the inside run keeps P3's design (all images marked, directly comparable with P3's Table 1) or uses the
       registered 90/10 presence (so that mask_cmc applies) is to be fixed by the author before the P3 phase-4 runs.**
   - The P3 90/10 corner variant and the border position are dropped.
4. **Our arms reuse trained networks and saved features.** Arm a uses each paper's re-run network: P1 Masked; P2 Vanilla;
   P3 the DenseNet, because the U-Net pipeline is not re-run (the registered U-Net lungs-only backbone is replaced by the
   DenseNet). Arms b and c use frozen DINOv2 features, extracted once per image set.
5. Order: P1 and P2 first (shortest first), then P3 once its data is available.

**A5 (2026-11-16, before any affected run; author's decisions).**
1. **P1 cardiomegaly "Masked" from the Standard run.** With their `load_config`, the loaded configs of
   `xray-seeds_resnet.yml` (Standard) and `xray-seeds_resnet_maskall.yml` (Masked) differ only in
   `dataset.test.XRayDataset.mask_all` (None vs True) and `experiment_name` (the output folder name). Every training key is
   identical (Adam lr 0.009992, same data, same seed; validation unmasked in both, so the same epoch is selected).
   - Cardiomegaly Masked is therefore **the Standard run's saved best model, scored on the test split built by their own
     dataset code with `mask_all=True`**. This saves 3 runs.
   - Their GPU training is not bit-deterministic, so a separate Masked run would differ from Standard only by GPU noise; using
     the same model makes the Masked − Standard comparison paired exactly.
   - **RSNA pneumonia is not shortened:** its Masked config uses lr 0.01 against Standard's 0.009996, so it is trained
     separately as written.
2. **P1 arm a input: ROI-masked images on every split** (train, validation, test), passed through their trained Masked
   network. This is our method's definition. Their literal pipeline (training features unmasked, test features masked) is
   reported as a side note only.
3. **P3 phase 4 (fixes the open point of A4 item 3): P3's own design**, with every image carrying its class's mark, moved
   inside the lungs. The comparison is P3's original corner (outside) result against our inside run. Only U-MtE (arm c)
   applies, because with artifact = label there is no within-class contrast for mask_cmc. A 90/10 inside+outside variant is
   added only if the measured ISNet time leaves room; that is decided after the ISNet timing test and recorded as a further
   amendment.

**A6 (2026-11-16, before any P3 result; author's decision).** Without this, mask_cmc is never compared with ISNet: P3's own
design has artifact = label, so mask_cmc cannot run there (A4, A5). Added: a **P3 90/10 variant at two positions**.
- **Design:** P3's data, split and test sets (the rebuilt o.o.d. test, plus the proxy until BIMCV is complete). P3's three
  class marks (triangle COVID-19, square normal, circle pneumonia; 10% of the image side).
- **Presence:** a mark is present on 90% of training and validation images of every class and absent from the other 10%,
  set per image by `presence_vector` (stable hash of image id, label, seed 0, environment), independent of position. A
  present mark is always the image's own class's mark, so the mark predicts the label, and mask_cmc can estimate within-class
  differences from the 10% of unmarked images.
- **Tests, as in P3:**
  - biased: the own-class mark on every test image;
  - standard: no mark;
  - deceiving: P3's swapped marks (circle on normal, triangle on pneumonia, square on COVID-19).
- **Positions:**
  - outside: P3's upper-left corner (overlap with the lungs ≤ 0.02);
  - inside: fully inside the lungs (overlap ≥ 0.95), placed with `find_best_placements_for_mask` on the P3 lung masks.
  - The same images are used at both positions.
- **Methods (seed 0):** DenseNet, ISNet, and ours: arm a (mask_cmc on their DenseNet trained in that condition, features of
  lung-masked images on every split, as in A5 item 2), arm b (DINOv2 + mask_cmc), arm c (U-MtE).
- **Metrics and rule:** macro-F1 on the deceiving test (P3's metric), plus macro one-vs-rest AUROC and the standard
  (clean) test. "Beaten" uses the image-only paired bootstrap of A3 (training-seed variance not included). These
  comparisons form their own Holm family (6 = arms a, b, c × 2 positions, each against ISNet), separate from section 2's 10.
- **Cost:** 2 ISNet (~11.3 h each) + 2 DenseNet (~3 h each), about +29 GPU-hours. New total for all remaining work: ~125 GPU-h.

**A7 (2026-11-16; port bug fix, not tuning).** The P1 port first used the repository's HEAD split code
(`activmask/datasets/xray.py` as changed in `81ecbd3`, 2021-02-03). That code was written after the published numbers:
arXiv v2, 2020-10-06, already has Tables 1–2 and N_train = 5,542. The file is restored from `32f7b7d` (2020-10-01), the
commit current at arXiv v2. It reproduces the paper's split sizes (cardiomegaly 5,542 / 2,770 / 2,776; RSNA
2,694 / 1,346 / 1,352) and its reversed validation and test (10/90). A full diff found no other behavioural change on the
training path (`docs/REPLICATION_STATUS.md`).
- **Superseded runs** (HEAD split code; archived in `$WTSS_DATA/replication/viviano/runs_superseded_head_splits/`, not
  used): RSNA Standard 1234, Masked 1234, ActDiff 1234, Standard 3232, Masked 3232 and ActDiff 3232 (last two stopped
  early); cardiomegaly Standard 1234 and ActDiff 1234.
- **Results seen before the fix:** RSNA seed 1234 Standard 0.355 and ActDiff 0.308 (their test AUROC at their selected
  epoch). This is stated here because these numbers were seen before the fix was made. The fix is a correction of our
  port to the authors' code that produced the published numbers; no setting was chosen to change a result.
- After the fix, P1 restarts from scratch with the registered seeds, methods and protocol, behind the author's gate.

**A8 (2026-11-16, before any corrected P1 result; author's decision).** A gate is placed after seed 1234 of P1 Standard and
ActDiff on both tasks; seeds 3232 and 3221 start only after it.
- **Bands:** paper ± 2 SD (Standard: cardiomegaly 0.70 ± 0.05, RSNA 0.20 ± 0.03; ActDiff: cardiomegaly 0.73 ± 0.03, RSNA
  0.68 ± 0.05).
- **Rule:** a result inside its band, or outside it by ≤ 0.03, passes, and all seeds then continue. If any result is further
  outside, P1 pauses for the author.
- The gate only decides whether to continue. The "reproduced" verdict stays the registered 3-seed-mean rule (section 1, A3).

**A9 (2026-11-16, before any P3 scoring; author's decision).** The rebuilt P3 test has 2,501 BIMCV COVID-19 images (1,631
patients) and 1,319 NIH pneumonia images (938 patients), against P3's 1,515 (1,145) and 1,295 (941). P3's class counts
(406 + 1,295 + 1,515 = 3,216) also disagree with its stated n = 3,126 (Supp. Note 10).
- *Settled by P3's main-text Table 4* (test confusion matrices, o.o.d. COVID-19): every one of the 8 models has row sums
  **370 normal / 1,295 pneumonia / 1,515 COVID-19, n = 3,180**. Recomputing per-class F1 from Table 4 reproduces Table 2
  (DenseNet-121 0.444 / 0.434 / 0.760, macro 0.546, exactly).
- So both "n = 3,126" and "406 normal" are wrong as descriptions of the evaluated test. 406 is the Montgomery + Shenzhen
  normal count *before* the age filter: 406 − 370 = 36, exactly the number of normals under 18 in our check. P3 therefore did
  remove minors from the normals, as its text says.
- (Note added 2026-11-16 at the author's request; the variants below are not changed by it.)
1. **Size-matched variant.** From our rebuilt sets, whole patients are drawn so that the class mix matches P3's counts:
   1,515 COVID-19 images from the 2,501 and 1,295 pneumonia images from the 1,319; the 406 normals are unchanged.
   - Rule: patients are taken in a random order (seed 20261117, numpy `default_rng`); a patient is added only if all of their
     images still fit within the target; drawing stops at the target or when no remaining patient fits. The count reached
     is reported.
   - Both variants are reported everywhere. The primary test stays as registered: the full rebuilt set, 2,501 + 1,319 + 406.
2. **Equivalence check with P3's released model.** `COVIDIsNet.pt` (P3 Table 2: macro-F1 0.773 on this o.o.d. test) is
   scored on both variants with P3's preprocessing.
   - If its macro-F1 is within 0.03 of 0.773 on a variant, the P3 head-to-head on that variant may carry "reproduced" /
     "beaten" verdicts (section 2 / A3 rules).
   - On a variant where it is not, the P3 head-to-head is descriptive only.
   - The P3 phase-4 comparisons (inside vs outside, A5/A6) are unaffected, since they compare our own runs on the same images.
3. The NIH pneumonia part follows the same rule. The 1,319 vs 1,295 gap is stated next to every P3 result.

**A10 (2026-11-16, before any P3 scoring; author's decision).** The 36 under-18 normals are dropped from both P3 test
variants, which then have **370 normals**, matching P3's evaluated test.
- **Evidence:**
  - P3 main-text Table 4 (test confusion matrices, o.o.d. COVID-19): the row sums are 370 normal / 1,295 pneumonia /
    1,515 COVID-19 in all 8 models.
  - Per-class F1 recomputed from Table 4 reproduces Table 2 (DenseNet-121 0.444 / 0.434 / 0.760, macro 0.546).
  - 406 − 370 = 36, the number of Montgomery + Shenzhen normals under 18.
- **Age rule:** the age is read from each image's clinical reading, taking the first number as years whatever its unit.
  - This is the only reading that gives 370: Montgomery 67 of 80, Shenzhen 303 of 326.
  - It keeps CHNCXR_0018 ("male 42", no unit).
  - It also counts one infant as an adult: CHNCXR_0202 ("female 64days"). Reading units literally would give 369. We follow
    P3's evaluated count and flag this image.
- **Final variants:**
  - primary: 2,501 COVID-19 + 1,319 pneumonia + 370 normal = 4,190;
  - size-matched: 1,515 + 1,295 + 370 = **3,180**, P3's evaluated total.
- **Equivalence check (A9) extended:** besides "macro-F1 within 0.03 of 0.773", `COVIDIsNet.pt`'s confusion matrix on each
  variant is reported next to P3's Table 4 ISNet matrix (normal 210 / 157 / 3; pneumonia 81 / 1,210 / 4; COVID-19
  93 / 156 / 1,266) and its Table 2 per-class F1 (0.555 / 0.858 / 0.907). The verdict gate stays the registered macro-F1 rule.

**A11 (2026-11-17, before any arm-a result; author's decision; evidence below).** P1's RSNA "Masked" path makes the
masked test image depend on the label.
- **Evidence (their code, as restored at `32f7b7d`; TorchXRayVision 0.0.18, the version they pin):**
  - `torchxrayvision/datasets.py` `RSNA_Pneumonia_Dataset.get_mask_dict` (lines 492–515) starts each mask as
    `np.zeros([size, size])` and sets only the pneumonia boxes to 1. Negatives have no box.
  - `activmask/datasets/xray.py` `JointXRayRSNADataset.__getitem__` takes `seg = sample["pathology_masks"][0]` (line 650)
    and, with `mask_all`, applies `img *= seg` (lines 669–671).
  - The Masked config sets `mask_all` on the test split (A5/YAML note).
  - Checked on seed 1234's test split: **all 200 negatives inspected have a 0-pixel mask and become the identical constant
    image** (one distinct value, 0.0). Positives keep only their boxes (3,396 of 50,176 pixels on average).
  - Example images (4 negatives, 4 positives): `$WTSS_DATA/replication/viviano/figures/rsna_masked_test_examples.png`,
    not committed (patient images).
- **Consequences:**
  1. **Arm a on RSNA** uses label-free PSPNet lung ROIs on every split (the same ROI as arm b), passed through their trained
     Masked network. This replaces "their mask" for RSNA only.
  2. **Their RSNA "Masked" result** (paper 0.56 ± 0.16; ours, seed 1234, 0.759) is reported as **"label-dependent at test
     time"** and is **not** the RSNA head-to-head target. The RSNA target becomes their best method whose test input does
     not depend on the label: **ActDiff (0.68 ± 0.05)**. The Holm family keeps its size: comparisons 4–6 of section 2 are
     against ActDiff, as already registered for RSNA pneumonia.
  3. **Cardiomegaly is unaffected:** the circle mask does not depend on the label, and Masked (0.77 ± 0.09) stays its target.

**A12 (2026-11-17; lean scope; author's decision; before any affected result).** Only each paper's best method and the
runs a "beat it" comparison needs are run (`docs/REPLICATION_PLAN.md`, "Lean scope"). Finished runs are kept and reported;
cancelled runs that never started are simply not run. Results already seen when this was recorded: the P1 seed-1234 gate
values (cardiomegaly Standard 0.627, RSNA Standard 0.186, RSNA ActDiff 0.708) and the P1 cardiomegaly seed-1234 arms
(arm b 0.869, arm c 0.593 test AUROC). Neither changes under A12.
- **P1 keep:** cardiomegaly Standard seeds 3232 and 3221 (Masked is scored from them, A5); RSNA ActDiff seeds 3232 and 3221.
  **Cancelled:** RSNA Standard and Masked seeds 3232/3221; cardiomegaly ActDiff (all seeds; the seed-1234 run in progress
  is stopped); ActDiff in the P1 location test.
- **P1 gate (A8)** checks only kept runs: cardiomegaly Standard, RSNA Standard (seed 1234, done) and RSNA ActDiff.
- **P1 location test (phase 4):** Standard with the tube inside vs outside the lungs + heart ROI, seed 1234 (2 runs);
  Masked is scored from them (A5); ours on top.
- **Our arm a sits on each paper's best network:** P1 cardiomegaly, the Standard/Masked model (unchanged); **P1 RSNA,
  the ActDiff model**, with the label-free PSPNet lung ROI on every split (replaces A11 item 1's Masked network); P2, the
  Vanilla network (RR-ClArC's base); P3, no network of theirs (DINOv2 + mask_cmc and U-MtE only, since the DenseNet runs
  are cancelled).
- **P2 keep:** Vanilla and RR-ClArC. P2 reports no λ or layer for RR-ClArC (Phase 0), so their grid (λ ∈ {10, 50} ×
  last 3 ResNet blocks) is run with the registered validation rule (section 3). **Cancelled:** RRR.
- **P3 keep:** ISNet on the original corner benchmark (1 run); ISNet with the marks inside the lungs in P3's design (all
  marked) and in the 90/10 variant (2 runs). **Cancelled:** DenseNet (all) and the 90/10 outside run; P3's Table 1 is
  the outside reference. Only U-MtE runs on the P3-design test (artifact = label); mask_cmc (arm b) and U-MtE run on the
  90/10 variant. A6's Holm family becomes 2 comparisons (arms b, c vs ISNet, 90/10 inside).
- Section 2's family of 10 is unchanged.

**A13 (2026-11-17; P4 Saab et al., MLHC 2022, ISIC only; author's decision; before any P4 result).**
1. **Scope:** ISIC only. The chest X-ray part is dropped (no SIIM access, unknown validation/test membership, no training
   tube labels); our own environment covers chest tubes via NIH.
2. **Data:** ISIC 2018 Task 1/2 training images and Task 1 lesion masks, joined to Bissoto's artifact and melanoma labels
   (github.com/alceubissoto/debiasing-skin @ f93c865, `trap-sets/` and `artefacts-annotation/isic_bias.csv`).
3. **Test:** the public release's 772-image test per split (Saab's `notebooks/isic_evaluation.ipynb` scores 772; the PDF's
   513 is reported as an inconsistency). We use the split triplet(s) their code/notebook uses and record which.
4. **Equivalence gate:** "reproduced"/"beaten" verdicts only if our reproduced Segmentation-ERM is within 0.03 of 0.727 **and**
   Binary-ERM within 0.03 of 0.359 robust AUROC (3-seed means). Otherwise P4 is descriptive only.
5. **Split as their code does:** 1,822 training images, including the 259 validation IDs. The validation-in-train overlap and
   any lesion or near-duplicate overlap between train and test are reported (thesis rules), without changing their split.
6. **Protocol:** their Appendix A.1 (150 epochs, Adam, the described augmentations; selection by validation AUROC for
   Binary-ERM and by validation Dice for the SE-ResNeXt50 U-Net), unless git history shows that the checked-in code (100
   epochs, no augmentation) produced Table 1. The choice is recorded. Port changes go in `third_party/saab/SOURCE.md` and a
   `.patch`.
7. **Runs:** Binary-ERM (reproduction check only) and Segmentation-ERM (their best method), 3 seeds each. Memory and speed
   are measured on this GPU first; if the paper's batch does not fit, the author is asked before gradient accumulation is used.
8. **Our arms, no new training:**
   - (a) features of their trained Segmentation-ERM encoder on lesion-masked images, mask_cmc, then a linear head. Every
     artifact flag that has all four artifact × diagnosis groups in training is used (e.g. hair); flags lacking a group
     (e.g. patches, with only 2 melanomas) are skipped. This rule is fixed now.
   - (b) DINOv2 + mask_cmc.
   - (c) U-MtE.

   ROI = ISIC 2018 Task 1 lesion masks (they exist for every image and do not depend on the label).
9. **P4 statistics:** robust AUROC (P4's metric), 3 seeds, crossed seed × image bootstrap; P4's head-to-heads (arms a, b, c vs
   Segmentation-ERM) form their own Holm family of 3.
10. **Location test:** one fixed artifact moved inside vs outside the lesion in their ISIC setup, Segmentation-ERM + ours,
   1 seed. Phase 5: a segmentation-supervised ERM arm on our ROI masks.
11. **Priority:** after the P1–P3 runs already queued; P4 fills free slots.

**A13 addendum (2026-11-17, before any P4 result; author's decision).** The equivalence gate (A13 item 4) gains a second
reference.
- **Reference values:** P4's evaluation notebook (`notebooks/isic_evaluation.ipynb`, saved outputs) scores its own
  checkpoints on the split-1 772-image trap test: Binary-ERM **0.310** (0.3098) and Segmentation-ERM **0.772** (0.7724).
  These checkpoints are not released as files: the notebook shows paths on the authors' machine, and the repository
  contains no weights. The reference values are therefore the notebook's printed scores (split 1, one model each), not
  checkpoints we re-score.
- **Gate:**
  - Binary-ERM passes if our 3-seed mean robust AUROC is within 0.03 of **either** the paper (0.359) **or** the notebook
    value (0.310);
  - Segmentation-ERM passes if it is within 0.03 of **either** the paper (0.727) **or** the notebook value (0.772);
  - verdicts require both to pass.
- **Reporting:** the paper, the notebook value and ours are reported side by side for both methods. For comparison with
  the notebook, our split-1 value is also shown on its own, since the notebook scores split 1 only.

**A14 (2026-11-17; only the experiments the claims need; author's decision; before any affected result).** Results seen when
this was recorded: P1 seed-1234 gate values and the P1 seed-1234 arms (cardiomegaly a/b/c; RSNA arm b 0.767). None
changes under A14.
1. **P1:** the remaining head-to-head seeds are cancelled (cardiomegaly Standard 3232/3221, RSNA ActDiff 3232/3221; none had
   started). Both P1 head-to-heads are **secondary** (global shortcut) and are reported as **"preliminary, 1 seed, no
   verdict"**. A3 item 3's 3-seed P1 verdict and section 2's comparisons 1–6 are therefore not computed; the Holm family
   of section 2 shrinks to P2 (3) + P3 (1) = 4 comparisons. **The P1 location test is kept** (Standard with the tube inside /
   outside; Masked scored from it, A5); it is P1's primary result.
2. **P4:** the P4 location test is cancelled; Saab's own overlap analysis (section 5.1) and phase 5 cover it.
3. **Phase 5:** one cohort, thyroid; Trap A, plus Trap B as the sanity check; 3 folds; arms = each paper's best method +
   ours. Other cohorts only if time remains after everything else, decided later as a new amendment.
4. Everything else is unchanged.

**A15 (2026-11-17, before any P1 location-test run; stricter clarification of section 5 / A12).** The P1 location test, in
P1's own pipeline (their code, Standard config, seed 1234):
- **Base data:** P1's balanced cardiomegaly split (No-SPC, `ratio = 0.5`: hospital independent of the label; their
  `JointDataset`, seed 1234), so the tube is the only induced shortcut. Images enter their network at 128 px, as coded.
- **Artifact:** our radio-opaque tube (`draw_tube` geometry, 43 × 6 px at 224 px = `TUBE_GEOMETRY`), drawn on the 224-px
  source image after their intensity normalisation and before their resize to 128 px. Intensities follow `draw_tube`
  (band: 0.35 × pixel + 0.65 × (pixel + 70/255 of the range); stripe at 245/255), mapped to their [−1024, 1024] scale.
- **Positions** (placement with `find_best_placements_for_mask` on the 224-px PSPNet lungs ∪ heart mask, p > 0.5):
  - inside: overlap with lungs ∪ heart ≥ 0.95;
  - **outside: overlap ≤ 0.02 with the union of lungs ∪ heart and P1's central circle** (their Masked mask: ellipse of
    radius 0.4 × side). "Outside" must also lie outside the mask of the method under test; otherwise Masked could never
    remove an "outside" tube and E-L1 could not be tested.

  Images where a position is infeasible are counted and reported, and keep their best placement (their split is not
  changed).
- **Presence** (stable hash of image, label, seed and environment): training 90% of positives / 10% of negatives; validation
  reversed (10/90), as P1's own design reverses validation; tests on P1's test split: correlated (90/10), reversed (10/90)
  and clean (none).
- **Methods:** Standard (their config), trained once per position (2 runs); Masked = the same model scored with test masking
  (A5); ours: arm a (mask_cmc on their network's circle-masked features, every split, artifact label = tube presence) and
  arm c (U-MtE, ROI = lungs ∪ heart).
- **Metric:** reversed-test AUROC (primary), each method's gain over Standard, the crossover (gain outside − gain inside) and
  clean AUROC (section 5). One seed: image-only bootstrap (A3).

**A16 (2026-11-17, before any arm result of the P1 location test; author's decision).** Results seen when this was recorded:
Standard and Masked, inside position (reversed AUROC 0.514 / 0.469; correlated 0.943 / 0.935; clean 0.866 / 0.837). None of
our arms has been computed for the location test.
- **All three of our arms** run at both positions of the P1 location test (A15):
  - a: mask_cmc on their trained Standard network's features of circle-masked images, every split;
  - b: DINOv2 ViT-B/14 @ 518 on lungs ∪ heart-masked images + mask_cmc (added back; A2/A12 had dropped it from phase 4);
  - c: U-MtE (ROI = lungs ∪ heart), label-free.
- For mask_cmc (arms a and b), the artifact label at training time is the pasted-tube indicator, known for every image.
  Mode and C are chosen on P1's validation split (reversed presence, A15) by AUROC.
- **Table:** reversed, correlated and clean AUROC per method and position; each method's gain over Standard; the crossover
  (gain outside − gain inside) with a 95% CI; and the paired difference vs Masked with a 95% CI. The bootstrap resamples
  test images only (one seed, A3); the test images are the same at both positions, so the crossover CI shares the image
  weights across positions. A column gives the share of tube pixels kept by P1's circle (inside 0.986, outside 0.000;
  `results/replication/viviano/location_tube_vs_circle.csv`).

**A17 (2026-11-18, POST HOC; author's decision; recorded before any epoch-100 model is scored).** Results seen when this
was recorded: the full registered P1 location table (A15/A16; `results/replication/viviano/location_1234.md`), including
the outside Standard result (correlated / reversed / clean 0.901 / 0.894 / 0.898). Their selection rule (`training.py`:
burn-in 5 epochs, then the lowest loss on P1's reversed validation split) kept epoch 11 inside and epoch 8 outside; outside,
the tube shortcut appeared only at epoch 11, so the kept outside model predates it (`docs/REPLICATION_STATUS.md`,
2026-11-17 22:20).
- **The registered table stays the primary result**, reported as is with this explanation; E-L1 to E-L3 are judged on it
  only.
- **Post-hoc sensitivity analysis, labelled "post hoc" on every number:** the same analysis on their saved
  `last_model_1234.pth.tar` (epoch 100, the model at the end of their training run) at **both** positions, so that the
  crossover compares models chosen by the same rule:
  - Standard (epoch 100) and Masked (= the epoch-100 model scored with test masking, A5);
  - arm a: mask_cmc on the epoch-100 network's features of circle-masked images (every split), mode and C chosen on P1's
    validation split by AUROC, exactly as registered for arm a;
  - arms b and c do not depend on their epoch selection; their registered predictions are reused unchanged.
- Same test images, presence, metrics, bootstrap (image-only, 10,000 replicates, shared weights across positions) and
  table layout as A16. No verdict and no Holm family membership: descriptive only. Output:
  `results/replication/viviano/location_1234_posthoc_last.{csv,md}`, scores
  `results/replication/viviano/scores/location_<position>_last_1234.csv.gz` and the arm-a file next to them.

**A18 (2026-11-18, after the P2 RR-ClArC result was seen; author's decision; standing rule "the paper wins over the code
unless git history shows the code produced the table").** Results seen when this was recorded: the six RR-ClArC
fine-tunes of section 3 (λ ∈ {10, 50} × 3 layers), selection λ = 10 / last_conv, test clean 0.840 / biased 0.338
(not reproduced; `results/replication/pahde/p2_reproduction.md`), and arm a (`arm_a.md`).
- **What was wrong.** Section 3 took λ ∈ {10, 50} from their config generator
  (`config_generator_mitigation_isic_attacked.py:92-105`), where the paper's other values are commented out, and says the
  paper leaves λ open. It does not: the paper tests λ ∈ {10¹, 5·10¹, …, 5·10¹²} (p. 31) and reports the chosen value,
  **λ = 5·10⁹ for RR-ClArC, ISIC2019, ResNet** (Tab. 12, p. 43). The paper also states the fine-tune learning rate:
  "the learning rate used during training (see Tab. 4) divided by 10" (p. 31), i.e. **1e-4** (Tab. 4, p. 24: Adam,
  0.001). Their code instead loads the Vanilla checkpoint's optimizer state, whose learning rate after their schedule is
  1e-5 (`utils/training_utils.py:13-16`). The repository has a single commit (4990898), so git history cannot show that
  the code produced the table; the paper wins.
- **Primary P2 RR-ClArC run (replaces section 3's grid for RR-ClArC):** our Vanilla's **weights only** (fresh Adam),
  **lr 1e-4, λ = 5·10⁹**, each of the 3 layers of their configs (identity_1, identity_2, last_conv), **10 epochs**
  (their configs; the paper is silent), all other settings from their configs. The layer is chosen on P2's validation
  split by the mean of clean and biased accuracy (section 3), and the gate (section 1, |biased − 0.76| ≤ 0.03) is applied
  to this run.
- **Reported alongside:** the six section-3 runs (their code path: λ ∈ {10, 50}, effective lr 1e-5 from the loaded
  optimizer state), with that explanation; not a verdict.
- Implementation: no file of theirs is edited. A copy of our Vanilla checkpoint with `model_state_dict` only makes their
  `get_optimizer` build a fresh Adam at the configured lr; the CAV activations of section 3 (same Vanilla) are reused.

**A19 (2026-11-18, before any A18 RR-ClArC model is scored; author's decision).** Results seen when this was recorded: the
section-3 RR-ClArC runs and arm a (as in A18); no A18 model has been scored. **Arm a'** = mask_cmc on top of the selected
A18 RR-ClArC network (their best model + our method):
- **identical to arm a except for the network**: the selected A18 RR-ClArC model (layer chosen on validation, A18) instead
  of our Vanilla. Input **unmasked**, as arm a (their dataset images as the network was trained: train "as trained",
  validation and test clean and biased); penultimate (global-average-pooled, 2048-d) features; the within-class artifact
  mean difference projected out (one δ, MEL; pooled and per_class coincide); class-balanced multinomial logistic
  regression refit on the training set; C ∈ {0.01, 0.1, 1, 10} chosen by the mean of clean and biased validation
  accuracy (section 3). Test scored once.
- **Head-to-head vs RR-ClArC** (the same selected A18 model) on P2's clean and biased tests: paired image-only bootstrap
  (10,000 replicates; one seed, A3), Δ = arm a' − RR-ClArC with its 95% CI. Also reported against our Vanilla.
- Note (write-up): arm a's selected C = 0.01 is the smallest value of the registered grid; any wider grid is post hoc
  only (sensitivity, no verdict). The same applies to arm a'.

**A20 (2026-11-18, before any arm-d run or result; author's decision; details in `docs/REPLICATION_PLAN.md`, "Arm d",
commit 112c75e).** **Disclosure:** arm d was added after, and because of, arm b's P2 clean result (clean 0.685 vs our
Vanilla 0.839; `results/replication/pahde/arm_b.md`): arm b keeps a frozen encoder, every competitor trains its network on
the task. Results seen when this was recorded: all registered P1 and P2 results and the P1 location test (registered and
A17 post hoc); no P3 or P4 head-to-head result.
- **Arm d = trained small encoder + mask_cmc.** torchvision ResNet-18, ImageNet weights, trained end-to-end on
  **ROI-masked images** (the same ROIs as arm b: P1 cardiomegaly and P1 location test lungs ∪ heart; P1 RSNA lungs;
  P2 lesion; P3 lungs; P4 lesion; phase 5 the cohort ROI), outside the ROI filled as in arm b.
- **One fixed recipe for every paper, nothing tuned on any test:** standard ERM on the paper's label task
  (cross-entropy; BCE where the paper is multi-label), the paper's input resolution and its own training augmentation,
  Adam lr 1e-4, batch 64, at most 50 epochs, early stopping on the paper's validation metric with patience 5 (the
  checkpoint with the best validation value is kept), seed 1234, mixed precision. Per paper: P1 128 px (their resize),
  validation AUROC; P2 224 px, their `isic_augmentation`, validation = mean of clean and biased accuracy (section 3);
  P3 224 px, their augmentation (P3 Supp. 5.1), validation macro-F1 on their biased validation; P4 512 px, their
  augmentation, validation AUROC; phase 5 as fixed in `docs/PREREGISTRATION_PHASE5.md`.
- **Head:** penultimate (512-d) features → mask_cmc with the same artifact labels and validation-chosen mode as arm a →
  linear head refit on the training set (class-balanced logistic regression, C ∈ {0.01, 0.1, 1, 10}, chosen by the
  paper's validation metric), on CPU. Test scored once.
- **Where:** the their-environment head-to-heads where mask_cmc applies (P1 cardiomegaly and RSNA, seed-1234 split;
  P2; P3 90/10 inside variant; P4 split 1), the P1 location test (inside and outside; A16 table layout), and phase 5
  (Trap A, 4 cohorts × 3 folds; Trap B thyroid), added to the phase-5 timing test and `PREREGISTRATION_PHASE5.md`.
- **Success rules:** the same as the other arms (sections 2, 5, 6); one seed, image-only bootstrap, stated in every
  table. Where a comparison has no verdict (P1 original tests A14, P2 A18 decision), arm d is descriptive too.
- **Scheduling:** after the registered critical-path runs; a ResNet-18 job may pair with ISNet only if the measured total
  throughput rises; checkpoint every epoch and resume.

**A21 (2026-11-18, before any arm-d result and before any phase-5 run; author's decision).** Results seen when this was
recorded: as in A20 (no arm-d run yet), plus the P2 arms a, a', b, c, which all chose C = 0.01, the smallest value of the
registered grid.
- **Arm d (A20), on P1–P4 and the P1 location test:** the mask_cmc / linear-head C grid is **{0.001, 0.003, 0.01, 0.03,
  0.1, 1, 10}** (replacing A20's {0.01, 0.1, 1, 10}), chosen on validation only; every table reports whether the
  chosen C is at an edge of this grid.
- **Phase 5:** the same widened grid for every arm that fits a mask_cmc or linear head, chosen on validation only, with the
  edge reported; fixed in `docs/PREREGISTRATION_PHASE5.md` before any phase-5 result.
- **Unchanged:** P2 arms a, a', b, c (and every other already-registered arm) keep the registered grid
  {0.01, 0.1, 1, 10}; their edge choice stays reported as is (any wider grid there is post hoc only).

**A20 correction (2026-11-18, before any arm-d run or result; author).** Arm d uses the resolution **their** network sees
for each task: P1 cardiomegaly 128 px (`JointDataset` default `new_size=128`), **P1 RSNA 224 px** (A20 wrongly said 128 for
all of P1; STATUS (d): RSNA images are built at 224 × 224), P1 location test 128 px (cardiomegaly pipeline), P2 224 px,
P3 224 px, P4 512 px (their loader resizes every image to 512 × 512 for Seg-ERM). **Phase 5:** arm d uses the same input
resolution, augmentation and early-stopping rule as the other phase-5 arms in `src/wtss/experiments/finetune.py`, so the
comparison stays identical; this is registered in `docs/PREREGISTRATION_PHASE5.md`, not as a separate choice (A20's own
recipe applies to P1–P4 and the P1 location test only).

**A20 encoder change (2026-11-18, before any arm-d run or result; author; plan commit b46bd26).** Arm d's encoder is
**torchvision EfficientNet-B0** (`efficientnet_b0`, IMAGENET1K_V1; 5.3 M parameters, 0.39 GFLOPs at 224 px), replacing
ResNet-18, so that it is smaller than every competitor in both parameters and compute (P3 DenseNet-121, 8.0 M, is the
smallest competitor by parameters). Penultimate features = the 1,280-d global-average-pooled output before the classifier.
Everything else in A20 (with its correction) and A21 is unchanged. Disclosure: a ResNet-18 P2 job had been launched at
13:46 UTC; it was stopped by PID while still waiting in the GPU launcher (empty log, no training step, no output) and its
directory was removed.

**A24 (2026-11-19, before any P3 inside-run result exists; author's decision; numbers A22–A23 are unused: A22 was proposed
and declined on 2026-11-18, not recorded).** Results seen when this was recorded: the A9 check (0.223 / 0.260), the corner
ISNet on the rebuilt test (0.427 / 0.385 / 0.387 primary), arms b, c, d on the P3 90/10 inside variant (rebuilt test). No
ISNet inside run has been scored.
- **Secondary, in-distribution evaluation** for every P3 location / 90-10 comparison (ISNet inside, ISNet 90/10 inside,
  arms b, c, d): the P3 **cohort-validation images** rendered in the biased / standard / deceiving conditions of each run's
  design (the run's mark position and presence rule; standard = no mark; deceiving = P3's swapped shapes), macro-F1, with
  the same image-only bootstrap as the primary results.
- **Labelled secondary everywhere:** these images were used for epoch and model selection (P3's validation split).
- The **rebuilt external test stays the registered primary test** and is reported unchanged.

**A27 (2026-11-18 12:20 UTC by machine 2's clock, before any machine-2 result; author's decision).** A second GPU machine
("machine 2") runs the P4 Segmentation-ERM runs, P5 and phase 5; machine 1 keeps P3 (the ISNet chain) and the exploratory
track. Results seen when this was recorded: everything in git at commit e562452 (P4 Binary-ERM splits 1–3, P4 arms b, c on
splits 1–3, P4 arm d split 1; no P4 Segmentation-ERM result).
- **Machine 2:** 1× NVIDIA GeForce RTX 5070 Ti, 16 GB (16,303 MiB), compute capability 12.0 (Blackwell), driver 595.91.07
  (max CUDA 13.2); Intel Xeon E5-2680 v4, 28 logical cores; 62 GB RAM; 288 GB container disk. **No persistent volume:**
  data, checkpoints and environments are lost if the instance is recycled or destroyed (only git survives).
- **Identical code, recipes and seeds:** the same repository commits and third-party commits (`third_party/*/SOURCE.md`),
  the same patches, torch 2.11.0+cu128 / torchvision 0.26.0 in every environment, the same scripts and command lines as
  on machine 1. Environments: ours (Python 3.12, `requirements.txt`), saab (Python 3.10; smp 0.3.4, albumentations 1.3.1),
  pahde (Python 3.11, their `requirements.txt` without `fast-slic`, which fails to build and is imported only by their
  SHAP/SpRAy analysis scripts, not by training, activation collection or RR-ClArC; ISNet's code runs in this
  environment, as on machine 1), r2r (Python 3.11, their `requirements.txt`). Exact package lists are committed with the
  first results (`docs/ENVIRONMENT_MACHINE2.md`).
- **P4 Segmentation-ERM split 1 restarts from scratch on machine 2.** Its epoch-66 checkpoint stays on machine 1 and is not
  used; splits 2 and 3 also run here. Different GPU and cuDNN kernels mean bitwise-different trajectories from machine 1;
  this is a hardware difference, not a recipe change. Every P4 Segmentation-ERM result, P4 arm a, the arm-d split-1
  paired comparison with Segmentation-ERM, and the P4 gate (A13 and addendum) come from machine 2.
- **Machine 1 keeps P3.** Machine 2 runs nothing for P3.
- Every STATUS entry from machine 2 is labelled "machine 2"; times are machine 2's UTC clock (it reads about 17 h behind
  the timestamps of machine 1's latest heartbeat commit, so cross-machine ordering is by git history, not by timestamp).

**A28 (2026-11-18 ~14:00 UTC by machine 2's clock; P6 added as a SECONDARY paper; author's decision; before any P6
correction run or arm result).** Results seen when this was recorded: P6 step 1 only — the released Vanilla ISIC
checkpoints scored with their code reproduce Table 1 for all three architectures (test accuracy, clean / biased: VGG-16
0.764 / 0.349 vs 0.762 / 0.349; ResNet-18 0.816 / 0.557 vs 0.818 / 0.568; EfficientNet-B0 0.839 / 0.625 vs 0.842 / 0.629;
`results/replication/rrclarc/step1.md`). P5 is dropped (step 1 failed); SpurBreast (MICCAI 2025) was examined and dropped
(dataset paper with no method to beat; its strong spurious splits are perfectly confounded with the label, so mask_cmc
cannot be estimated).
- **P6 = Dreyer, Pahde, Anders, Samek, Lapuschkin, "From Hope to Safety: Unlearning Biases of Deep Models via Gradient
  Penalization in Latent Space", AAAI 2024** (code `github.com/frederikpahde/rrclarc` @ a3e2d15; checkpoints from the Google
  Drive folder in its README). ISIC 2019, 8 classes, 80/10/10 split (`default_rng(0)`), synthetic **LSB** artifact (a text
  message written into the lowest 3 / 3 / 2 bits of every pixel) in a fraction of MEL images.
- **Secondary, like P1:** the LSB artifact is invisible and covers the whole image, so it is not a localized artifact and
  says nothing about inside vs outside the ROI. P6 shows only whether our constraint also removes a whole-image shortcut
  that a concept-level method targets. Its comparisons form their own Holm family, separate from the primary families.
- **Their best method: RR-ClArC.** Targets (Table 1, biased-test accuracy): VGG-16 0.570, ResNet-18 0.712,
  EfficientNet-B0 0.756 (clean 0.743 / 0.785 / 0.787). **Reproduced if |ours − published| ≤ 0.03 on biased accuracy**, per
  architecture; clean accuracy reported beside it.
- **Settings: the paper wins over the code** (standing rule). Paper Sec. 4.3 and App. A.3: fine-tune 10 epochs from the
  Vanilla checkpoint, cross-entropy, lr 1e-4, SGD (VGG-16, ResNet-18) / Adam (EfficientNet-B0), CAV at the last
  convolutional layer (`features.28` / `last_conv` / `last_conv`) with layers up to it frozen (their `Freeze` callback), gradient
  target = logits weighted by a random ±1 vector (their `all_logits_random`), `l2_mean`, `cavs_max`, `signal` direction, CAV on
  the training set; **λ as chosen in their Table A.3: VGG-16 5·10⁸, ResNet-18 10¹¹, EfficientNet-B0 5·10⁹.** Their released
  generator's grid stops at 10⁷ and does not contain these values (recorded discrepancy, as in P2); no grid is run.
  Artifact rate of the fine-tune data: the paper's p-bias (Table A.1) **8.0 % / 12.5 % / 8.0 %** of MEL (their correction
  configs say 10 %; recorded). One run per architecture (the paper states no seeds). Batch 64 (their local config).
- **Tests:** their clean and biased (trigger in every image of every class) test sets, each scored once; accuracy (paper's
  metric) and macro-F1.
- **Our arms** (artifact label at training time only = LSB inserted yes/no):
  - **a)** mask_cmc on their **Vanilla** network of each architecture: penultimate global-average-pooled features of the
    unmasked images as their network sees them, within-class artifact mean differences projected out (only MEL has both
    groups, so one δ), class-balanced multinomial logistic regression refit on the training set;
  - **a′)** the same on **our reproduced RR-ClArC** network of each architecture (A19 practice);
  - **b)** DINOv2 ViT-B/14, frozen, **at 224 px on the unmasked 224-px images** (224 = 16 × 14, so no resampling destroys the
    bit-level trigger before the encoder; P2's 518-px lesion-masked view would resample it away and test nothing), CLS token,
    L2-normalised, + the same mask_cmc head;
  - not run: arm c (U-MtE's generic overlays do not model a bit-level trigger) and arm d (their own EfficientNet-B0 Vanilla
    is already a trained small encoder; arm a on it fills that role).
  - Head grid: C ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 1, 10} (A21), chosen on validation; edge choices reported.
- **Validation rule:** their validation split scored clean and biased; selection metric = mean of the two accuracies (as P2,
  section 3). It chooses only our C (RR-ClArC has no open setting left).
- **"Beaten":** section 2 with one run per architecture (image-only paired bootstrap, 10,000 replicates; Holm over the
  P6 family = 3 arms × 3 architectures), on biased accuracy against **our** RR-ClArC of the same architecture; clean accuracy
  reported, with the registered clean-drop margin (0.01) flagged. If RR-ClArC is not reproduced for an architecture, that
  architecture's comparisons are descriptive (section 1).

**A29 (2026-11-18 by machine 2's clock; renumbering and priority only; author's decision; before any P7 correction run and
before any result of the new P6).** The paper registered in A28 (Dreyer, Pahde et al., RR-ClArC, AAAI 2024) is renamed
**P7**; everything in A28 stands for P7 unchanged. **P6** is now **EPVT (Yan et al., MICCAI 2023) with its journal version PLDG
(IEEE TMI 2025)**; its step 1 (read both papers, obtain their processed data, reproduce their ERM and EPVT once) runs now, and
its registration follows as **A30** (A28 is taken) only if EPVT reproduces. Priority on machine 2: P4 > P6 > P7. P6 runs
beside P4 only if a measured pairing does not slow P4; otherwise after P4 split 3. Results seen: as in A28, plus the P7
step-1 table (`results/replication/rrclarc/step1.md`, unchanged).

**A31 (2026-11-18 21:35 UTC by machine 2's clock; P4 port-error fix, not tuning; author's rule "fix a port error, re-score the
test once"; A30 stays reserved for P6).** Results seen when this was recorded: the P4 gate (Seg-ERM 0.609 / 0.611 / 0.676, mean
0.632; fail), arm a (0.485 mean), arm d split 1 vs Seg-ERM. Evidence: `docs/REPLICATION_STATUS.md` 21:35 entry, item 3.
- **Fix:** the 512-px cache is rebuilt as their `src/data/isic.py` does it: `imageio.imread` → `PIL.Image` →
  `torchvision.transforms.Resize([512, 512])` (PIL bilinear with antialiasing) for images; the same for Task 1 masks, then
  `ToTensor() > 0.5`. Stored in a new cache (`cache512_pil`); the cv2 cache and all runs on it are kept and reported as run.
- **Rerun:** Segmentation-ERM splits 1–3 with the unchanged registered protocol (A13 / Appendix A.1, `--grad_ckpt`, batch 16,
  fp32, 150 epochs, best validation Dice) on the fixed cache; **each test scored once**; the P4 gate (A13 + addendum) is
  decided on these three runs. Binary-ERM was trained on the same cv2 cache (machine 1): it passed the gate and is **not**
  rerun; this is stated next to the gate. Arm a is rerun on the fixed Seg-ERM encoders (same head, same grid). Arm d (machine
  1, cv2 cache) stays as run and is compared descriptively.
- **Not changed** (checked, not port errors): model selection, epochs, augmentation, learning rate, loss, scoring, test set.
- **Scheduling:** the three reruns follow the P6 bias-1 step-1 runs already in progress (≈ 7.6 GPU-h: two splits paired, then
  the third); P6 continues after them (P4 keeps priority).

**A32 (2026-11-19 by machine 2's clock; P8 = DISC registered; author's decision; before any P8 run and before any of our arms
is scored on trap sets 4 or 5).**
- **Paper:** Wu, Yuksekgonul, Zhang, Zou, "Discover and Cure: Concept-aware Mitigation of Spurious Correlation", ICML 2023
  (code github.com/Wuyxin/DISC @ d9865a8; `third_party/disc/SOURCE.md`). Benchmark: Bissoto et al. (2020) ISIC 2018 trap sets
  1–5 (train 1,822 / val 259 / test 772 each; artifact–label correlations reversed in each test).
- **Data identity (checked before registration):** DISC's released ISIC archive = our P4 data image for image (2,594 / 2,594
  JPEG files with identical MD5; trap-set CSVs 2–5 byte-identical, set 1 identical image ids, labels and artifact flags,
  only `.jpg` vs `.png` in `image`).
- **Disclosure — results seen before this amendment:** on trap sets 1–3 of this benchmark, P4 Binary-ERM (0.355 / 0.361 / 0.374),
  P4 Segmentation-ERM (cv2 cache: 0.609 / 0.611 / 0.676) and our arms: a (on Seg-ERM, 0.528 / 0.481 / 0.445), b (DINOv2 +
  mask_cmc, mean 0.658), c (U-MtE, mean 0.605), d (EfficientNet-B0 + mask_cmc, set 1 only, 0.666); and the published DISC
  (55.1) and CBDebug (58.0) numbers. Nothing on sets 4–5 has been seen. **Our arms are re-run UNCHANGED** — the registered P4
  settings (A13 item 8 flag rule: flags with ≥ 3 training images in each artifact × diagnosis group; lesion ROI = ISIC 2018
  Task 1 masks; outside = mean colour; validation-only selection of mode and C) — under DISC's protocol on **all five trap sets,
  including 4 and 5**, on the A31 (PIL-resized) 512-px cache:
  - **b** DINOv2 ViT-B/14 @ 518, lesion-masked, mask_cmc, C ∈ {0.01, 0.1, 1, 10} (as registered for b);
  - **d** EfficientNet-B0 on lesion-masked 512-px images (A20 recipe with its correction, A21 grid), retrained per trap set;
  - **a** mask_cmc on the reproduced **DISC** ResNet-50 of each trap set (penultimate 2,048-d features of lesion-masked images
    through their eval transform; same head and grid as P4 arm a);
  - **c** U-MtE (label-free), as P4.
- **Their protocol:** `scripts/isic.sh` as released (ERM: ResNet-50, lr 1e-3, batch 16, wd 1e-5, 100 epochs; DISC: lr 5e-4,
  ERM initialisation, color + texture concepts from their released concept bank, 3 clusters); `--seed` = trap-set id; per run
  the test AUROC at the epoch with the highest validation AUROC (their `run_expt.py`). **Aggregation: the mean over trap sets
  1–5 of the per-set AUROC** (DISC p. 6: "average AUROC … across the train-test splits, as standard in Bissoto et al. (2020)";
  Bissoto 2020 Table 3: 5 fixed splits, mean ± SD). One run per trap set; DISC's "repeated three times" cannot be mapped
  onto their code (seed = trap-set id) and is recorded as an ambiguity.
- **Gate:** reproduced if |ERM − 0.364| ≤ 0.03 **and** |DISC − 0.551| ≤ 0.03 (5-set means). Verdicts only if both pass;
  otherwise P8 is descriptive.
- **Head-to-head:** arms **b and d (primary)**, a and c (secondary) vs **our reproduced DISC**, on DISC's metric (5-set mean
  AUROC), paired on the same test images of each set. **Image-only bootstrap**: 10,000 replicates, one Poisson(1) weight per
  image id shared across the trap sets in which it appears and across both methods; trap sets fixed (not resampled); per-set
  AUROC recomputed and averaged. "Beaten" = section 2 (higher mean, 95 % CI of the paired difference above 0, Holm-adjusted
  p < 0.05); Holm family = the 4 P8 comparisons. Per-set results reported beside the mean.
- **Published rows (descriptive, not reproduced):** DISC Table 1 baselines (ERM 36.4 … LISA 38.0) and **CBDebug (Enouen &
  Galhotra, ICLR 2026) 58.0 ± 11.6** on the same benchmark, labelled "published number only — not reproduced: released code
  has no ISIC experiment (R4)"; no claim is made against it.

**A30 (machine 1, 2026-11-20, before any re-score; port bug in our P3 arm code, recorded like A7; author's correctness
check).** The author asked for a correctness check because arm c on the P3 corner benchmark was below chance on validation
(macro-F1 0.284). **Bug:** `scripts/replication/armd_train.py`, `P3.dataset()` built P3's `Data` with the **full**
cohort image and lung-mask arrays but the split's ids, labels and marks; P3's own trainer (`p3_train.py`) replaces the arrays
with the split's subset after building `Data`, our adapter did not. Training and validation images were therefore
misaligned with their labels (verified: 201 of 201 sampled training and 204 of 205 validation images differed from their
own cohort image; the test sets were aligned because there the subset is the whole array). **Affected (all our P3 arms):**
arm d on the 90/10 inside variant (registered result and the post-hoc per_class row), arms b and c on the 90/10 inside
variant, arm c on the corner benchmark. **Not affected:** every ISNet run (P3's own code), the A9 check, the A24 ISNet
evaluations, all non-P3 results. **Fix:** pass the split's subset arrays (`gray[idx]`, `roi[idx]`), with an alignment
assertion. **Re-scoring:** arm c on the corner benchmark is re-extracted and re-scored once (authorised); the other affected
results are marked invalid and wait for the author's decision. The invalid results files are kept, labelled.
**A33 (2026-11-19 by machine 2's clock; P6 port-error fix, not tuning; author's diagnosis rule; recorded before any rerun; A30 is now machine 1's P3 entry, so a P6 registration, if ever made, takes the next free number).**
Results seen: P6 bias 1 split 1 with the wrong step count: ERM 0.690, EPVT 0.654 (targets 0.653 / 0.746); P8 not yet gated.
- **Error:** our P6 step count assumed DomainBed's 20 % per-domain holdout; their trainer trains on each whole domain and
  defines an epoch as `int(min domain size / 26)` steps (`train_epvt.py:129–163, 310`). Evidence that this is their meaning:
  their README's 1,501 steps at bias 0 = 60 epochs × 25 + 1 (the paper's 60 epochs). Domains, backbone, preprocessing and data:
  no port error (STATUS 09:10, items a and c).
- **Fix:** 100 epochs = 100 × int(min |domain| / 26) + 1 steps (bias 1, split 1: 1,301), early stopping patience 22 in the same
  unit, everything else unchanged (A29 decisions; activation checkpointing; README hyper-parameters).
- **Rerun:** ERM and EPVT at bias 1, split 1, seed 0, **once**, after P8's gate; same scorer (5 domains, as their test script).
  Gate unchanged (within 0.03 of the digitised 65.3 / 74.6). If EPVT still fails, P6 is final "not reproduced" (no further
  reruns; the 5-seed run applies only if no port error had been found) and an email to the authors is drafted.

**A34 (2026-11-19 by machine 2's clock; P6 follow-up, following their stated protocol, not tuning; author's decision; recorded
before the A33 rerun result and before any multi-seed run).** Results seen: pre-A33 P6 bias 1 (ERM 0.690, EPVT 0.654).
- **Gate unchanged:** within 0.03 of the digitised bias-1 values (ERM 0.653, EPVT 0.746); no change after seeing results.
- **If the A33 rerun (seed 0) misses the gate:** run **their stated protocol — five random seeds** (EPVT p. 6 / PLDG p. 6:
  "report the ROC-AUC with five random seeds"; trap-set results are means): ERM and EPVT at bias 1, split 1, **seeds 0–4**
  (`--seed s`, `hparams_seed` 0; seed 0 = the A33 run, seeds 1–4 new), A33 step count, everything else as A33. **Gate on the
  5-seed means** (same 0.03). Each test scored once per run.
- **Queue:** after P8's gate and our P8 arms (A32), before P7.
- **If the 5-seed means still miss:** P6 is final **"not reproduced"**; an email to the authors is drafted
  (`docs/EMAIL_DRAFT_YAN_EPVT.md`, not sent). If they pass, the P6 registration (our arms vs EPVT; PLDG vs arm c) is written as
  a new amendment before any of our arms is scored.

**A35 (2026-11-19 ~10:20 UTC by machine 2's clock; P8 correction of a factual statement in A32 plus two environment ports,
not tuning; recorded before any DISC run has trained and before any P8 test AUROC has been computed or any of our arms run).**
Seen before this amendment: ERM trap set 1 finished (100 epochs); its log was opened while diagnosing the DISC start failures
(the first epoch's lines only); its selected-epoch test AUROC has not been computed.
- **Correction (their split):** A32 said "train 1,822 / val 259 / test 772". DISC's `ISICDataset` hard-codes `id_val=True`
  (`disc/dataset/isic_dataset.py:41–61`; no command-line flag): **validation = 20 % of each trap set's test CSV, test = the
  other 80 %** (`train_test_split(…, test_size=0.8, random_state=0)`), **train = the full train CSV**; Bissoto's validation CSV
  is unused. Trap set 1: train 1,822, **val 154, test 618** (logged by both runs). DISC's and ERM's published numbers come from
  this code, so the **gate is unchanged** (0.364 / 0.551, ± 0.03, 5-set means).
- **Our arms follow the same split (A32 "under DISC's protocol", paired on the same test images):** fit on the 1,822 training
  images; every validation-only choice (arm b/a/c mode and C, arm d early stopping and the A21 grid) on DISC's 154-image
  validation split of that trap set; each arm scored **once** on the same 618-image test as DISC. The A32 bootstrap is over
  these test images (one Poisson(1) weight per image id, shared across trap sets and methods). The validation images come from
  the test distribution for every method alike, which is DISC's protocol. Nothing else in A32 changes.
- **Environment ports (torch 1.11 → 2.11; `third_party/disc/torch2_port.patch`):** (1) `torch.load(…, weights_only=False)` at
  the five sites that load pickled whole models / tensors (torch ≥ 2.6 defaults to weights-only; DISC trap set 1 failed at
  start, 09:25); (2) the concept-image preprocessing (`concept_bank.py`) built a fork `Pool` after CUDA initialisation and
  deadlocked under torch 2.11 (10:10, 0 % CPU); replaced by the same `process_func` mapped sequentially over the same chunks
  in the same order (deterministic eval transform, identical tensors; the parent's random state is untouched either way).
- **Addendum (author, 2026-11-19 ~10:45, A35 accepted; before any P8 scoring): our arms are evaluated under BOTH selection
  rules, registered now.** Gate unchanged.
  - **Primary — DISC's protocol:** the same 154 / 618 split per trap set; our arms fit on the 1,822 training images, select
    (mode, C; arm d: early stopping and the A21 grid) on the 154 validation images, and are scored once on the 618 (equal
    information with DISC and ERM). This is the head-to-head of A32 (bootstrap, Holm family of 4).
  - **Secondary (robustness) — held-out Bissoto validation (author, 2026-11-19 ~11:00, replaces the A13 fit-on-1,822 rule
    for P8 before any P8 arm is run):** our arms fit on the **1,563 training images that are not in Bissoto's 259
    validation set**, select (mode, C; arm d: early stopping and the A21 grid) on those **259** (now truly held out; no
    test-distribution data), and are scored once on the same 618. Reason: the 259 are inside the 1,822 in all five trap sets
    (checked: 259 / 259 overlap, none with the test), so selection on them after fitting on all 1,822 is uninformative. (This
    is the train-minus-validation split of DISC's own `id_val=False` branch.) The mask_cmc flag rule (≥ 3 training images per
    artifact × diagnosis group) is applied on the 1,563 under this rule. Reported beside the primary, paired against the same
    DISC runs, outside the Holm family; no "beaten" claim rests on it. Primary unchanged.
  - The write-up states that **DISC's protocol selects on test-distribution images** (its validation split is drawn from the
    trap-set test CSV, artifact–label correlation reversed like the test), for DISC, ERM and the primary arm results alike.
- **Third environment port (10:26):** `iterator.next()` (removed in torch 2) → `next(iterator)` at four sites; `np.int` →
  `int` in `mixup.py` (cut-mix only, not used here). Same patch file. DISC trap set 1 restarted ~10:27 and trains.

**A36 (2026-11-19 ~14:00 UTC by machine 2's clock; P6 domain mixup follows the paper, author's decision under the standing
rule "paper wins over code"; recorded before any A34 run; not tuning).** Results seen: A33 bias 1 split 1 seed 0 — ERM 0.662,
EPVT 0.655 (released code), and the P6 fidelity audit (`docs/P6_EPVT_AUDIT.md`, item d6).
- **Difference:** EPVT paper Eq. 3 (p. 5): L_mixup = λ·CE(G(x_mix), y_i) + (1 − λ)·CE(G(x_mix), y_j), x_mix = λx_i^k +
  (1 − λ)x_j^q, with y_i, y_j "the corresponding labels". Their released `DoPrompt_group_decompose.forward_prompt`
  (`domainbed/algorithms.py:2106–2109` @ 8d46593) builds x_i, x_j, y_i, y_j from **four separate** `random_pairs_of_minibatches`
  calls (four independent domain permutations), so the mixed images are trained against other images' labels in 988 / 1,000
  steps (audit check) — label noise. No log or repository history shows which version produced their figures.
- **Change (one pairing per step, used for all four tensors):** `pairs = random_pairs_of_minibatches(minibatches)` once, then
  x_i, x_j, y_i, y_j from `pairs` (`third_party/epvt/mixup_eq3.patch`). Nothing else changes (λ ~ Beta(0.2, 0.2), prompts,
  adapter, losses, optimisers, A33 step count, patience 22, scorer).
- **A34 under A36:** EPVT seeds **0–4 are all new runs** with the changed mixup (A33's EPVT seed-0 run does not count); ERM
  seeds as planned (ERM has no mixup): seed 0 = the A33 ERM run, seeds 1–4 new. **Gate unchanged:** 5-seed means within 0.03
  of ERM 0.653 / EPVT 0.746. Queue unchanged: after the P8 gate and our P8 arms, before P7. If the means still miss, P6 is
  final "not reproduced" and `docs/EMAIL_DRAFT_YAN_EPVT.md` (not sent) cites the audit table and this mixup line.

**A37 (2026-11-19 ~14:40 UTC by machine 2's clock; P8 port/usage error fix, not tuning; recorded before any further P8
result; the P8 gate has not been computed).** Results seen: ERM trap sets 1–3 (0.531 / 0.222 / 0.350, reported 13:40) and
DISC trap set 1's per-epoch log.
- **Error:** DISC's `ISICDataset` (`disc/dataset/isic_dataset.py:94–119`) caches the transformed images once at
  `<root_dir>/features/feature_mat.npy` — the path does not contain the trap-set id — and later runs load the cache in its
  row order while taking image names, labels and hair flags from their own trap set's CSVs. Their `scripts/isic.sh` uses one
  `--root_dir` for every GROUP. The cache was built by our first run (ERM trap set 1, 08:54), so every later trap set
  trained and was tested on trap-set-1 images in trap-set-1 order with its own labels: only 3–21 % of rows show the right
  image (sets 2–5; checked). **ERM 2 and ERM 3 (finished) and DISC 2 and DISC 3 (running) are invalid**; ERM 1 and DISC 1 are
  valid (the cache is in set 1's order). The cache also makes `--augment_data` a no-op once built without it (not used here).
- **Fix:** one data root per trap set (`$WTSS_DATA/disc/isic_set<k>/`: symlinks to the same images and trap-set CSVs; each
  builds its own cache; set 1 reuses the existing set-1 cache), so each set trains and is tested on its own split, as the
  paper describes. Nothing else changes (their code, commands, transforms — including the hue jitter their eval transform
  bakes into the cache once). DISC's concept caches for sets 2–3 (computed from the invalid ERM models) are set aside.
- **Reruns:** ERM 2, ERM 3 (from scratch), then DISC 2, DISC 3; ERM/DISC 4–5 as planned. Invalid folders kept, renamed
  `invalid_sharedcache_…_x`; their pushed results moved to `results/replication/disc/runs/invalid_sharedcache/`. Gate unchanged.
- **Reporting:** a user following their README with one data root gets the same mix-up for every trap set after the first;
  whether their published numbers were affected cannot be known. Stated in the write-up and in any email to the authors.
- **Decision (author, 2026-11-19 ~15:10, option A; recorded before any rerun result is read):** A37 stands. The original
  ERM 2/3 are a data-misalignment port error (like A30) → **invalid**, reported separately, never used; the rerun ERM 2/3
  count for the gate and DISC 2/3 start from them. (The author's earlier "originals count" rule was for accidental reruns and
  does not apply to a documented bug.) The 13:40 "ERM mean 0.368" report is superseded.
- **Hypothesis (author), pre-specified reading:** DISC's released code writes the converted images to one cache file shared
  across trap sets, so the published numbers for sets 2–5 may have been produced with the same misalignment (our misaligned
  ERM mean over sets 1–3, 0.368, matched the paper's 0.364). **If the corrected ERM 5-set mean misses 0.364 by > 0.03, the
  gate is reported as failed, stating that the published numbers may carry this bug of their released code; if it lands
  within 0.03, the match stands.**
- **Verification (author):** before each P8 run (DISC 1–5, ERM 4–5; and the ERM 2–4 reruns' caches as soon as built), a
  row-by-row check confirms that the run's cache belongs to its own trap set (`scripts/replication/p8_cache_check.py`: each
  cached row's per-pixel max channel — invariant to the hue jitter their eval transform bakes in — against a fresh 224-px
  resize of the image its CSV row names; every row must match). A run whose cache fails is not started (or is stopped).
- **A35 correction (found 2026-11-20 ~04:50, machine 2; factual; WRITTEN HERE LATE, at ~15:25 — the 04:50 commit meant to
  record it was dropped by a failed command chain of mine; the P8 arms, scored at 05:22, already used the corrected rows, and
  the gate is computed from their own logs and is unaffected).** DISC's `ISICDataset` lists the rows after train as
  [train_test_split's 20 % part, its 80 % part] but labels them [test (618), val (154)] (`isic_dataset.py:77–89`), so
  **their test = the 154-image 20 % part + the first 464 images of the 80 % part, and their val = the last 154 images of the
  80 % part** — not the 20 % / 80 % parts as written in A35. Verified before any arm was scored: ERM trap set 1's best model
  on these rows gives test 0.5315 (logged 0.5313) and val 0.5473 (logged best 0.5471); `p8_arms.py` asserts the logged test
  AUROC of every ERM and DISC run from these rows (|Δ| ≤ 2·10⁻⁴). Our arms use exactly these rows (primary: fit 1,822 / val
  their 154 / test their 618; secondary: fit 1,563 / val Bissoto's 259 / the same 618).

**A38 (2026-11-20 ~15:20 UTC by machine 2's clock; reproduction tolerance widened; author's decision; recorded before any P6
or P4 arm comparison is scored).** **The tolerance was changed after the first gate results were known, for every paper
alike**; this is stated here and in the write-up.
- **Rule:** every reproduction gate of P2–P8 uses |ours − published| ≤ **0.05** instead of 0.03 (P1 keeps its ±1 SD rule).
  All other parts of each gate (which numbers, how they combine) are unchanged. No result changes.
- **Re-evaluation with unrounded values:** `results/replication/GATES_TOLERANCE.{md,csv}` (`scripts/replication/gates_tolerance.py`;
  paper / method / ours / published / gap / passes at 0.03 / passes at 0.05). At 0.05: **P6 reproduced** (ERM gap 0.014727;
  EPVT gap **0.049712** — inside 0.05 by less than the ±≈0.005 digitisation uncertainty of the published figure, stated with
  that caveat); **P7 reproduced on all three architectures** (VGG-16 gap 0.038614); P2, P3, P4 (Seg-ERM gap 0.080227), P5 and
  P8 (ERM 0.143410, DISC 0.061582) remain not reproduced.
- **Consequences:** (i) **P6:** the head-to-head of our arms vs our EPVT run is registered (A39) before any arm is scored;
  (ii) **P7 VGG-16** is re-labelled from descriptive to verdict-bearing under the unchanged success rule (a clean-accuracy
  drop > 0.01 vs RR-ClArC = not beaten): both VGG-16 arms are **not beaten** (clean −0.015 / −0.078); (iii) **P4** gets a
  second-tier (descriptive) comparison (A40) vs our A31 Seg-ERM run, registered before it is run; (iv) **P8** table gains the
  descriptive row CBDebug (ICLR 2026) 0.580 ± 0.116, "not reproduced: no ISIC code released".

**A39 (2026-11-20 ~15:45 UTC by machine 2's clock; P6 head-to-head registered; author's instruction under A38; before any P6
arm is computed or scored).** Results seen: P6 ERM / EPVT at bias 1 (A33, A34), the audit; no arm of ours on P6 data.
- **Status:** P6 is reproduced at bias 1 under A38 (EPVT gap 0.049712, within the digitisation uncertainty — caveat stated).
  **Bias 0.9 is also primary (author):** ERM and EPVT (A36 mixup) at bias 0.9, split 1, seeds 0–4, the A33 step rule (100
  epochs in their unit, patience 22), scored once on `test_bias_0.9_1`; gate |5-seed mean − digitised| ≤ 0.05 (ERM 0.762,
  EPVT 0.792). If bias 0.9 fails, its comparisons are second-tier (descriptive).
- **Data:** Bissoto's ISIC 2019 trap set, bias b ∈ {1, 0.9}, split 1: fit on the EPVT training images of that trap set (the
  grouped `train_bias_b_1.csv`), select on `val_bias_b_1`, score once on `test_bias_b_1`; binary melanoma; metric AUROC.
- **Lesion ROI (all arms):** as P2 (section 3, `p2_lesion_rois.py`): HAM10000 manual mask, else ISIC 2018 Task 1 mask, else
  the lesion U-Net prediction (`scripts/data/train_lesion_unet.py`, the thesis recipe). Machine 1's masks were lost with
  machine 1, so the U-Net is retrained on machine 2 with that script, unchanged, **before any arm is computed**; the ROI
  source table is reported. Outside the ROI = mean colour (arm b's masking).
- **Arms** (artifact flags = Bissoto's annotations with ≥ 3 fit images in each artifact × diagnosis group, A13 item 8; heads
  class-balanced logistic regression, mask_cmc mode and C by validation AUROC; edges reported):
  - **a** mask_cmc on **our EPVT run**: the 768-d input of EPVT's classifier in its own `predict()` (prompted pass) on
    lesion-masked images through their eval transform (Resize 224, ImageNet normalisation); one head per EPVT seed (0–4);
    C ∈ {0.01, 0.1, 1, 10};
  - **b** DINOv2 ViT-B/14 @ 518, lesion-masked, mask_cmc, C ∈ {0.01, 0.1, 1, 10} (registered);
  - **c** U-MtE (label-free), C ∈ {0.01, 0.1, 1, 10} (registered);
  - **d** EfficientNet-B0 trained on lesion-masked 224-px images (A20 recipe: Adam 1e-4, batch 64, ≤ 50 epochs, early
    stopping on validation AUROC, patience 5, seed 1234; EPVT's training augmentation), mask_cmc on the A21 grid; one encoder
    per bias level.
- **Comparison:** each arm vs **our EPVT** (5 seeds) on test AUROC: crossed bootstrap (`wtss.replication_stats.paired_bootstrap`:
  seed clusters resampled, one Poisson(1) weight per image shared by seeds and methods, 10,000 replicates); arm a pairs seed
  by seed, arms b, c, d (one run) are paired with every EPVT seed. **Holm family = 8** (arms a, b, c, d × bias 1, 0.9).
  "Beaten" = section 2 (higher mean, 95 % CI of the difference above 0, Holm p < 0.05). ERM reported beside.
- **Order:** after phase 5 (author's GPU order): lesion U-Net + ROIs → bias-0.9 ERM/EPVT runs → arm features / arm d →
  heads → comparison, each pushed as it exists.

**A40 (2026-11-20 ~15:45 UTC by machine 2's clock; P4 second-tier comparison registered; author's instruction under A38;
before it is run).** P4 stays not reproduced (Seg-ERM gap 0.080227 at 0.05). **Second tier (descriptive), as P8:** our arms
vs **our A31 Segmentation-ERM run of their official code** (`seg_pil_split1–3`), Bissoto trap sets 1–3, the same 772 test
images; no claim against the published 0.727.
- **Disclosure — results seen:** arm a on the A31 Seg-ERM (p4_arm_a_seg_pil.md, 2026-11-19): 0.530 / 0.570 / 0.554, mean
  0.552 vs Seg-ERM 0.647; arms b / c (machine 1, pre-A31 cache) means 0.658 / 0.605; arm d split 1 (machine 1) 0.666.
- **Arms (registered P4 settings, A13 item 8; on the A31 PIL cache):** a (mask_cmc on the Seg-ERM encoder, as computed),
  b (DINOv2 @ 518 lesion-masked, mask_cmc), c (U-MtE), d (EfficientNet-B0 on lesion-masked 512-px images, A20/A21; one encoder
  per trap set, re-run on machine 2 for sets 1–3). Fit on the 1,822 training images, selection on Bissoto's 259 validation
  images (inside training, as A13 notes), scored once on the 772 test images.
- **Statistics:** 3-set mean robust AUROC, arm vs Seg-ERM; image-only bootstrap with one Poisson weight per image shared
  across the three trap sets and both methods, sets fixed (A32's estimator); Holm over the 4 arm comparisons; descriptive.

**A41 (2026-11-20 ~17:35 UTC by machine 2's clock; P6 artifact flags binarised; factual specification of A39, not tuning;
recorded before any P6 arm head is fitted or scored).** A39's flag rule ("Bissoto's annotations, ≥ 3 fit images per artifact ×
diagnosis group") assumed binary flags, as in ISIC 2018 (P4, P8). In Bissoto's ISIC 2019 trap sets the flag columns are
**inferred artifact probabilities** (0–1); the first heads run failed before fitting anything (no column has values exactly
0/1). **Binarisation: Bissoto's own rule, > 0.6 → 1** (`artifact-generalization-skin` `data/skin_dataset.py:41–43`). Used flags
(≥ 3 per group) at bias 1 and 0.9: dark_corner, hair, gel_border, gel_bubble, ruler, ink, vasc (patches fails: 1 melanoma),
as in P4 / P8. Arm d's encoder is unaffected (flags enter only the heads).

**A42 (2026-11-20 ~18:30 UTC by machine 2's clock; P6 reported clean check; author's decision; recorded before any clean
score is computed, after the interim bias-1 comparison was seen).** **A39's verdict rule is unchanged: no clean condition is
added after the bias-1 results were seen** (A39 and section 2 register none for P6; the write-up states this).
- **Reported (non-verdict) clean check:** AUROC on Bissoto's **`test_bias_0_1`** (bias 0: artifacts not correlated with the
  label), for each arm and each EPVT seed **trained at bias b ∈ {1, 0.9}**, each scored once (arms: the same fitted heads /
  encoders as A39, applied to these images; EPVT: `p6_epvt_score.py`). Reported beside the A39 verdict with the flag
  **"within EPVT − 0.01 (the margin used for P2 / P7 / phase 5): yes / no"** (arm's clean AUROC vs EPVT's 5-seed mean at the
  same bias; arm a seed-matched means). It does not change any verdict.

**A43 (2026-11-21 ~09:30 UTC by machine 2's clock; P1 made formal; author's decision; recorded before any new P1 run).**
- **Reinstated:** the originally registered P1 seeds **3232 and 3221** (section 1, A3), **reversing A14 item 1 for P1 only**.
  Reason (author): P1 is a primary comparison and A14 left it preliminary. **Scope:** cardiomegaly Standard (Masked scored from
  it, A5) and RSNA ActDiff (the runs A12 kept), their code and protocol unchanged (A7 split code, A11 RSNA Masked caveat, A12
  arm a on each paper's best network). The P1 location test (A15–A17) is **not** in scope unless the author confirms it.
- **Disclosure — results seen before this amendment:** all seed-1234 P1 results: cardiomegaly Standard 0.627, Masked 0.829,
  arms a 0.866 / b 0.869 / c 0.593 / d (`results/replication/armd/p1_cardio.md`); RSNA Standard 0.186, Masked 0.759 (A11), ActDiff
  0.708, arms a 0.610 / b 0.767 / c 0.378 / d (`p1_rsna.md`); the P1 location test (A16, A17); and every other result of the
  programme (P2–P8, phase 5).
- **Verdict rule (as registered):** "reproduced" on the 3-seed mean, ±1 SD of the paper (cardiomegaly Masked 0.77 ± 0.09, RSNA
  ActDiff 0.68 ± 0.05; A38 leaves P1's rule unchanged); head-to-heads with the crossed seed × image bootstrap (section 2),
  Holm as registered; tier and verdict reported.
- **Open point (to be settled by the author before any training):** P1 ran on machine 1, which was released without a backup.
  **Seed 1234's trained networks are gone, and so are most of its per-image test scores** (git holds only the aggregated
  tables `preliminary_{xray,rsna}_1234.csv`, RSNA arm a's and arm d's per-image scores, and the location-test scores). The
  registered check "re-score seed 1234 within 0.005" is therefore impossible, and seed 1234 cannot enter a crossed bootstrap
  without being re-run. The choice is recorded as an addendum to A43 before any P1 training starts.
- **Addendum (author, 2026-11-21 ~09:15; replaces A43's scope above; recorded before any P1 run).** **Scope = ONLY the P1
  location test** (A15–A17): Standard with the tube **inside** and **outside** the lungs + heart, **seeds 3232 and 3221** (4 runs;
  Masked scored from each, A5), and our **arms a, b, c, d** on each seed's network / split as registered (A16, A20). The P1
  original-test head-to-heads stay **preliminary** (A14 unchanged for them); RSNA is not rebuilt.
  - **Seed 1234 is not re-run:** its committed per-image location scores (`results/replication/viviano/scores/
    location_{inside,outside}_*1234.csv.gz`, incl. arms a–d) are the seed-1234 results. **Disclosure:** seed 1234 ran on
    machine 1 (different GPU and software build); its full location results (A16 registered table, A17 post-hoc epoch-100
    table) were seen.
  - **Rebuild check (before any training):** the rebuilt seed-1234 location test split (image ids, labels, tube flags, row
    order) must match the committed seed-1234 files exactly; otherwise P1 stops and is reported.
  - **Formal analysis on 3 seeds** (committed 1234 + new 3232, 3221): the A16 table per position (reversed, correlated, clean
    AUROC; gain over Standard; paired difference vs Masked; crossover = gain outside − gain inside) on 3-seed means, with the
    crossed seed × image bootstrap (section 2; one Poisson weight per image, shared by seeds, methods and positions); Holm as
    registered for the location test; tier and verdict reported (E-L1 to E-L3 judged on the registered epoch-selection table,
    A17 unchanged).

**A44 (2026-11-28; P6b = PLDG registered; author's instruction "we need to reproduce and beat it"; recorded before any PLDG
run).** PLDG (Yan et al., *Prompt-Driven Latent Domain Generalization for Medical Image Classification*, IEEE TMI 44(1):348–360,
2025; arXiv 2401.03002) is added as **P6b**, an extension of P6 on the same trap sets.
- **Why it was not run before:** both papers were read in full on 2026-11-18 (`third_party/epvt/SOURCE.md`). PLDG's own text
  states that EPVT is more robust than PLDG on the trap sets ("EPVT exhibits greater robustness than our PLDG"; PLDG Fig. 8), so
  EPVT was taken as the stronger comparator. PLDG is now run so that the claim is tested against it directly.
- **Disclosure — results seen before this amendment:** every P6 result: ERM and EPVT at bias 1 and 0.9 (5 seeds), the arms'
  test AUROC on the same test sets (bias 1: a 0.758, b 0.782, c 0.625, d 0.718; bias 0.9: a 0.795, b 0.806, c 0.687, d 0.754),
  the A42 clean check, and every other result of the programme. **Arms b, c and d are not re-run:** their committed per-image
  scores (`results/replication/epvt/arms/scores_test_bias1*.csv.gz`) are reused unchanged, because they do not depend on the
  competitor. Only arm a (which uses PLDG's own network) is new.
- **Code:** github.com/SiyuanYan1/PLDG @ `1dd999924e72e98b277fcbbd145e69db07993e13` (pinned 2026-11-18). Skin trainer
  `domainbed/scripts/train_latent_epvt.py`, algorithm `Latent_EPVT`, dataset `DG_Dataset` (label-free: 4 pseudo-domains from
  clustering at epochs 0 and 10, as released). Port only: paths to environment variables and the trap-set split (as P6's
  `paths_port.patch`, `EPVT_SPLIT` = `<bias>_1`), the domain-folder names, activation checkpointing if memory requires it (P6
  check repeated: identical loss and gradients). Patches in `third_party/pldg/`.
- **Recipe — the paper wins over the code (standing rule, as P6):** ViT-B/16 ImageNet, AdamW lr 5e-6, weight decay 1e-2, batch
  130, prompt length 4 (PLDG skin), 100 epochs, early stopping patience 22 on `val_bias_<b>_1` ROC-AUC, best-validation
  checkpoint scored once on `test_bias_<b>_1`; the paper's training augmentation (the released trainer builds its training set
  with `split='val'`, i.e. no augmentation; the paper describes flips, crop, rotation and colour jitter: EPVT's training
  transform is used). **Epoch unit:** before any run, the machine reports how the released PLDG code defines an epoch and how
  many steps 100 epochs is; the author confirms the reading before training (as A33 for EPVT).
- **Runs:** bias 1 and bias 0.9, Bissoto split 1, seeds 0–4 (10 runs). Bias 1 first, seed 0 timed; if the 10 runs would exceed
  ≈ 15 GPU-hours, the author is asked before continuing.
- **Target and gate:** PLDG publishes its trap-set result only as a figure, as differences from ERM (Fig. 8 labels): bias 1
  +6.13, bias 0.9 +2.43. With the digitised ERM values (65.3, 76.2; ±≈0.5), the targets are **PLDG 0.714 (bias 1) and 0.786
  (bias 0.9)**. Gate per bias: |5-seed mean − target| ≤ **0.05** (A38, the programme's tolerance for every paper since
  2026-11-20; registered here before any PLDG result). The gap is also reported against 0.03 (the original tolerance), as for
  EPVT. Our ERM runs (A34, A39) are reported beside as the check that the benchmark matches the figure.
- **Comparison (as A39):** arms a, b, c, d vs **our PLDG** (5 seeds) on test AUROC; crossed seed × image bootstrap
  (`wtss.replication_stats.paired_bootstrap`, 10,000 replicates; arm a paired seed by seed, arms b, c, d paired with every PLDG
  seed); **Holm family = 8** (4 arms × 2 bias levels); "beaten" = section 2 (higher mean, Holm-adjusted 95 % CI of the
  difference above 0). Arm a: mask_cmc on the 768-d input of PLDG's classifier (prompted pass) on lesion-masked images, one
  head per PLDG seed, C ∈ {0.01, 0.1, 1, 10} chosen on validation AUROC; lesion ROIs as A39 (rebuilt with the unchanged lesion
  U-Net script if not present; the ROI source table must match `results/replication/epvt/arms/roi_sources.csv`).
  **If a bias level fails the gate,** its comparisons are second-tier (descriptive, vs our run of the official code).
- **Reported, not part of the verdict (as A42):** each method's AUROC on the bias-0 test with the bias-1 and bias-0.9 models.
- **Outside scope:** PLDG's out-of-distribution datasets (Derm7pt, PAD-UFES-20, PH2); not registered here.

**A45 (2026-11-29; addendum to A44, P6b = PLDG; author's instruction; recorded before any PLDG run).** PLDG uses no artifact
labels; arms a, b and d use them (training only). Reported with every PLDG verdict: (i) the **information-matched comparison**
is **arm c (U-MtE, label-free) vs PLDG**, inside the same Holm family of 8; (ii) a win by a labelled arm is stated as using
information PLDG does not use. Arm c's test AUROC on these test sets is already known (0.625 / 0.687, below PLDG's published
0.714 / 0.786); a loss of arm c is reported as such.

**A46 (2026-11-29; P8 = DISC, faithfulness gate; author's instruction "try to make DISC a formal win"; recorded before any run
described here).** Under A37 DISC failed its gate (ERM 0.507 vs 0.364, DISC 0.489 vs 0.551, correct one-cache-per-set data). The
pre-specified A37 reading is that the published numbers come from the released code's shared image cache. That reading is now
tested directly; the tolerance (0.05, A38) and the comparison are not changed.
- **Disclosure — seen before this amendment:** every P8 result, including the second-tier comparison (arm b 0.736 vs DISC 0.489,
  +0.247 [+0.204, +0.290]; arms a, c, d) and the invalid shared-cache runs ERM sets 2–3 (0.222, 0.350; ERM 1–3 mean 0.368).
- **Faithfulness run (their released pipeline, bug included):** DISC's code at `d9865a8` with `torch2_port.patch` only, **one
  shared `--root_dir` for all five trap sets in their `scripts/isic.sh` order**, so the cache is built by the first run, exactly
  as their script does. ERM and DISC, trap sets 1–5, one run each (their single-run protocol), their commands, scored as A35.
  The cache-building order is reported (which run built it).
- **Faithfulness gate:** both 5-set means within 0.05 of the published values (ERM 0.364, DISC 0.551); the gap is also reported
  against 0.03. **If it passes:** the published numbers are reproduced from the released code, and they are shown to depend on the
  shared-cache bug. DISC is then **tier 1 with that caveat**, and the existing correct-cache comparison (A37 runs, A32/A35 rule,
  Holm over 4, unchanged numbers) carries a formal verdict. **If it fails:** P8 stays second-tier; nothing else changes.
- **Not done:** no new comparison, no re-run of our arms, no change of tolerance or metric. The verdict rule is the A32 one.
  The decision to run this check was taken after the comparison results were known; this is stated with the verdict.

**A47 (2026-11-29; P9 = SilverLining registered; author's instruction; recorded before any SilverLining run).** Unnikrishnan,
Brudno and McIntosh, *SilverLining: Data-First Mitigation of Spatial and Spectral Shortcuts Without Introducing New
Confounders*, WACV 2026. Code: github.com/theidentity/SilverLining_WACV2026 (commit pinned and recorded by the machine before any
run). Seen before this amendment: the paper and its code only; no run of ours on its data.
- **Benchmark (theirs, `dataloaders/pnu_dataset.py`, unchanged):** PneumoniaMNIST; settings `pnu_spatial` (a white "R" top-left
  for class 0, "L" top-right for class 1, font = image side / 10), `pnu_spectral` (brightness ×1.1 for class 0, ×0.9 for class
  1), `pnu_both`; shortcut on 95 % of training images; validation and counter-shortcut test: 50 % with the opposite-class
  shortcut, 50 % clean. Metric: counter-shortcut test AUROC; 3 seeds, as the paper.
- **Image size and recipe:** before any run, the machine reports which PneumoniaMNIST resolution, patch size and training
  settings the released code and paper use (`PNU_DIR` is empty in the release); the author confirms before training.
- **Reproduction gate (A38 tolerance 0.05, 3-seed means; Table 1):** SilverLining (Spatial) on `pnu_spatial` 0.93, (Spectral) on
  `pnu_spectral` 0.97, (Both) on `pnu_both` 0.94; ERM 0.02 / 0.70 / 0.02 reported beside as the benchmark check. Each setting
  passes or fails on its own.
- **Comparison (per setting that passes):** each arm vs **the best SilverLining variant of our runs in that setting** (3 seeds);
  crossed seed × image bootstrap (section 2), Holm over all arm × setting comparisons; "beaten" = section 2.
- **Arms:** lung ROI = TorchXRayVision PSPNet lungs on the full-resolution image (as P1); a visual check of 40 images is reported
  (paediatric radiographs). Artifact flags from the dataset's own bias label: marker (bias 1 or 3) and brightness (2 or 3); with
  two flags, mask_cmc projects out the within-class mean differences of both. **a** mask_cmc on SilverLining's own trained
  classifier features (best variant per setting); **b** DINOv2 ViT-B/14 @ 518 on lung-masked images + mask_cmc; **c** U-MtE
  (label-free; the information-matched comparison, since SilverLining needs no shortcut labels); **d** EfficientNet-B0 trained on
  lung-masked images (A20 recipe) + mask_cmc. Heads and C as A39 (validation only).
- **Location variant (their benchmark, marker moved; confirmatory for the thesis, as the P1/P3 location tests):** `pnu_spatial`
  with the same letters drawn at the centroid of the PSPNet lung mask (left lung for "R", right lung for "L"), everything else
  unchanged. Run: ERM, the three SilverLining variants, ROI masking alone, arms a–d; 3 seeds. Reported: counter-shortcut AUROC
  per method and the crossover [method(corner) − method(inside)]. Formal comparisons (arms vs best SilverLining variant) only if
  the `pnu_spatial` gate passed; otherwise descriptive.

**A48 (2026-11-29; P10 = Ada-ABC, drain benchmark registered; author's instruction; recorded before any Ada-ABC run).** Luo et
al., *Mitigating medical dataset bias by learning adaptive agreement from a biased council*, Medical Image Analysis 105 (2025)
103629; code github.com/LLYXC/Ada-ABC (commit pinned by the machine). Seen before this amendment: the paper (Tables 1–4) and the
code; no run of ours on this split. **Scope: DbP only** (SbP, SeXbP and OL3I carry global biases without location).
- **Data:** NIH ChestX-ray14 images listed in `dataset/csv/DbP-case1/{train,valid,test}.csv` (1,550 / 300 / 600). The released
  CSVs lack the `drain` column their loader reads; drain labels per the paper come from Oakden-Rayner et al. (2020). Before any
  training the machine reconstructs the drain column (Oakden-Rayner labels if obtainable; otherwise NEATX, zenodo 14944064) and
  must reproduce Table 1 exactly: train pneumothorax with drain 500 / without 50 / healthy 1,000 (no drain); validation 50 / 50 /
  200; test 100 / 100 / 400. If any count differs, stop and report (the authors are then asked for the column).
- **Recipe (paper over `run.sh` where they differ):** DenseNet-121 from TorchXRayVision weights (their README's sigmoid edit),
  Adam 1e-4, 50 epochs, **batch 64 (paper)**, λ = 1, 4 heads (Table 4), GCE q = 0.7, best overall validation AUROC; seeds 1, 2, 3.
- **Gate (A38, 3-seed means, AUROC in %):** Ada-ABC w/o-drain 76.93 and overall 82.60, each within 5.0 points; ERM 75.43 /
  81.46 reported beside as the benchmark check. Primary metric: **w/o-drain AUROC** (pneumothorax without drain vs healthy, the
  bias-conflicting set); secondary: overall AUROC.
- **Arms:** lung ROI = TorchXRayVision PSPNet lungs (as P1). **a** mask_cmc on Ada-ABC's DenseNet features (per seed); **b**
  DINOv2 ViT-B/14 @ 518, lung-masked, mask_cmc; **c** U-MtE (label-free: the information-matched comparison); **d**
  EfficientNet-B0 trained on lung-masked images (A20) + mask_cmc. Drain flags from the reconstructed column, training split
  only; heads and C on validation only.
- **Comparison:** each arm vs **our Ada-ABC** (3 seeds) on w/o-drain AUROC, crossed seed × image bootstrap, Holm over 4;
  overall AUROC reported with its own Holm family. If the gate fails: second-tier (descriptive). Published PBBL (78.53 w/o drain)
  and DFA (85.13 overall) are reported beside as descriptive references (not run).
- **Location check (reported, no verdict):** ROI masking alone vs ERM on the same backbone as arm b. The thesis predicts little or
  no gain, because the drain lies inside the lung ROI.

**A49 (2026-11-29; decisions on the machine's first report for A44-A48 (commit 59a30a6); author's decisions; recorded before
any training run or test scoring of P6b, P8-faithfulness, P9 or P10).** Seen: the first report only (data counts, code
reading, smoke and timing tests); no validation or test result of any of these items.
- **P6b PLDG compute:** approved up to ≈ 146 GPU-hours (5.3 s/step on an RTX 4060 Ti; 100 epochs = 9,501 steps of 130; patience
  22 per-epoch validations, the paper's). Order: bias 1 seeds 0-4, then bias 0.9 seeds 0-4. Seeds and epochs unchanged.
- **P6b clustering:** **as registered in A44, the released code** (pseudo-domain clustering at epochs 0 and 10). The paper's
  single clustering at epoch 5 (p. 9) is recorded as a paper-code discrepancy and is not run. A44 named the released version
  explicitly, so the registered contract takes precedence over the standing "paper wins" rule for this item.
- **P6b augmentation:** the released trainer already applies EPVT's training transform (correction of the 2026-11-18 note in
  `third_party/epvt/SOURCE.md`); no change is needed.
- **P9 SilverLining settings (paper wins over code, from the supplement, Table 4 and section B):** patch size 14, spectral K =
  1/256, β = 0.95, 20 epochs. Not stated in the paper, so taken from the code: AdamW lr 1e-3, batch 64, ResNet-18 from scratch.
  **Seeds 10, 11, 12** (the code default and the next two).
- **P9 metric (clarifies A47):** "counter-shortcut AUC" is the AUROC on the counter-shortcut half of the test set only (the half
  carrying the opposite-class shortcut), as the released evaluation computes it; the clean half is reported beside.
- **P9 validation (corrects A47's wording):** the released code puts the same-class shortcut on validation images (not the
  opposite-class one, as A47 said). The released split is used. **Selection for every method, ours included, is the code's
  criterion: AUROC on the clean validation images.**
- **P8 DISC faithfulness order (A46):** their `scripts/isic.sh` cannot run top to bottom (DISC set 1 needs ERM set 1, which the
  file never runs). Chosen before any faithfulness run, from the A37 hypothesis (a cache built by trap set 1, which produced the
  ERM 0.368 that matched the published 0.364): **ERM trap sets 1→5, then DISC 1→5, one shared --root_dir; ERM set 1 builds the
  cache.** All ten runs are new; the earlier invalid shared-cache runs are not reused.
- **P10 Ada-ABC:** stopped under A48's own rule. NEATX covers none of the 2,450 DbP images, and the Oakden-Rayner labels are not
  public (and cover only NIH's test list). The authors are asked for the drain column; nothing is trained until it arrives and
  reproduces Table 1 exactly.
- **Checkpoints:** kept on the machine until each item's arm-a features and per-image scores are committed; no off-machine copy.

**A50 (2026-11-29; order and PLDG deferral; author's decision for compute cost; recorded before any training run or test scoring
of P6b, P8-faithfulness, P9 or P10).**
- **Order:** P9 SilverLining first, then P8 DISC faithfulness. P10 Ada-ABC stays stopped until the drain column arrives (A48,
  A49). **P6b PLDG is deferred:** its runs (≈ 60–146 GPU-hours) start only if the author decides so after P9 and P8.
- **If P6b is not run,** PLDG is reported as **"published value, not reproduced" (descriptive)**, like the CBDebug row in P8:
  our arms' committed per-image test scores (`results/replication/epvt/arms/scores_test_bias1*.csv.gz`, unchanged) against the
  values derived from PLDG Fig. 8 (bias 1: 0.714; bias 0.9: 0.786; ±≈0.005 digitisation). Reported per arm: test AUROC with a
  95 % image-bootstrap CI (10,000 replicates) and whether the CI lies above the published value. Supporting evidence that the
  benchmark matches theirs: our ERM reproduces the ERM curve PLDG reprints (bias 1: 0.668 vs 0.653; bias 0.9: 0.762 vs 0.762).
  No verdict ("beaten") is claimed, because PLDG itself is not reproduced; arm c (label-free) is named as the information-matched
  comparison (A45).
- **If P6b is run later,** A44, A45 and A49 apply unchanged.

**A51 (2026-11-29; P9 lung ROI and open points; author's decision; recorded before any P9 arm, U-MtE, "ROI masking alone" or
location-variant run, and before any P9 test score was read).** Seen: the 40-image PSPNet lung-mask contact sheet and the mask
failure counts; SilverLining's own runs (which use no lung ROI) are in progress and are unaffected.
- **Problem:** per-image PSPNet lung masks omit opacified lung in several pneumonia images and are empty in 83 training, 9
  validation and 1 test image, so the mask shape depends on the diagnosis (a label leak through the ROI, as A11 for P1 RSNA).
- **Primary lung ROI (all masked arms, arm c U-MtE, "ROI masking alone", the location variant): a fixed population template** =
  the pixel-wise mean of the PSPNet lung masks over the NORMAL (class 0) training images, thresholded at 0.5, dilated by 3 % of the
  image side. The same region for every image, so it carries no label information. The template image and its area fraction are
  reported.
- **Secondary analysis (labelled as such, no verdict):** the same arms with per-image PSPNet masks; an empty mask falls back to
  the whole image.
- **Location variant:** the letters are drawn at the template's left and right lung centroids for every image: "R" (class 0) on
  the image-left lung (the patient's right), "L" (class 1) on the image-right lung. No fallback is needed. The loader and renderer
  pixel match is re-verified.
- **Open points settled (as the machine proposed in STATUS before any P9 test score):** (1) the best SilverLining variant per
  setting is the one with the highest 3-seed mean clean-validation AUROC, never chosen on test; (2) arm a's inputs are the best
  variant's cleaned images, template-masked, as P6's arm a; (3) superseded by the template (no empty masks); (4) in `pnu_both`,
  marker and brightness always co-occur and form one artifact flag; (6) "ROI masking alone" = DINOv2 ViT-B/14 + a linear head on
  template-masked vs unmasked images, reported on the counter-shortcut-half AUROC.

**A52 (2026-11-30; P9 paper-version cleaning added; author's decision; recorded AFTER two seeds of the released-code version
were scored and BEFORE any paper-version run).** Seen before this amendment: pnu_spatial counter-shortcut-half test AUROC of the
released-code runs, seed 10 (SilverLining Spatial 0.091, Spectral 0.000, Both 0.009; ERM 0.0003) and seed 11 (Spatial 0.001,
ERM 0.0000); the cleaned-image statistics below. No other P9 test result.
- **Finding (machine 3, from the code and the paper):** the paper's cleaning (Eq. 6 and 13–14, p. 4) averages the debiaser's
  attention over all images of each class, takes the top-k patches per class, and masks the union of the two classes' patch sets
  **identically on every image** (patch 14, K = 1/128: at most 4 of 256 patches; consistent with the supplement's "0.78 % of
  patches"). The released code (`engine/slvr_utils.py:8–42, 115–122`) takes the top-2 patches **per image**, masks the union of
  those positions across every shortcut image in the batch, and **masks only test images whose ground-truth bias label marks a
  shortcut** (test-time use of bias labels). Measured: 39–43 % of each shortcut test image greyed out (range 32–65 %); clean
  images untouched.
- **Decision:** the standing rule "the paper wins over the code" applies; it was not applied in A47/A49 only because the
  difference was not known. **Both versions are reported:**
  1. **Released code (A47/A49, unchanged, runs continue):** its gate is computed and reported. If it fails, it is labelled
     "released code: not reproduced", with the paper–code difference and the test-time label use stated.
  2. **Paper version (new):** cleaning per Eq. 6/13–14 (class-mean attention, top-k per class with K as A49, the union masked
     identically on all train, validation and test images, no bias labels at test time); everything else as A47/A49/A51
     (settings, seeds 10/11/12, metric, selection on clean-validation AUROC, gate values 0.93 / 0.97 / 0.94 within 0.05, also
     reported against 0.03). All three settings and the location variant.
- **Verdicts follow the paper version.** If its gate passes for a setting, SilverLining counts as reproduced (paper form) for that
  setting and our arms are compared formally with its best variant (A47 rule, Holm over all arm × setting comparisons). If it
  fails, that setting is second-tier (descriptive) against the better of the two versions.
- **Disclosure, stated with every P9 result:** the decision was taken after two released-code seeds were seen; the change can
  only favour the competitor (it removes the code's destructive masking); the released code uses test-time bias labels.
- **Scope and order:** the paper-version runs (≈ 30–40 GPU-hours) are queued after the registered released-code runs; P8 DISC
  faithfulness continues beside them as now. The authors are asked which version produced Table 1
  (`docs/EMAIL_DRAFT_SILVERLINING.md`); a reply is recorded but does not change this rule.

**A53 (2026-11-30; P6b PLDG un-deferred on a separate machine with a budget cap; author's decision; recorded before any PLDG
training run).** Seen before this amendment: the A50 published-value comparison (our arms vs PLDG's published values) and every
P6 result; no PLDG run of ours.
- **Machine 4 (separate from machine 3):** one RTX 3090 24 GB. PLDG runs **without activation checkpointing** if batch 130 fits
  in fp32 (the authors used 24 GB RTX 3090s); otherwise with checkpointing as P6 (identity check repeated).
- **Order and cap:** bias 1 seeds 0–4 first, then bias 0.9 seeds 0–4, everything else as A44, A45 and A49 (clustering as
  released). **Budget cap: US$10 of machine time, bandwidth included.** Seed 0 is timed first; if the projected cost of the
  remaining bias-1 seeds would exceed the cap, the author is asked before continuing.
- **If the cap stops the programme before bias 0.9 is complete:** bias 1 is analysed as registered (gate on its 5-seed mean,
  arms a–d vs our PLDG, crossed bootstrap). Bias 0.9 keeps the A50 descriptive published-value comparison, and the Holm family
  shrinks to the comparisons actually run (4 instead of 8), stated with the verdict. A partially completed bias 0.9 (fewer than 5
  seeds) is reported as such and carries no verdict.
- **If the cap is not reached,** A44 runs complete and the Holm family of 8 applies. The A50 descriptive comparison stays reported
  beside the formal one.

**A54 (2026-11-30; P6b machine 4 runs unattended; author's pre-decisions replacing A53's "ask the author" points; recorded before
any PLDG run).** No PLDG result has been seen.
- **No questions before 08:00 UTC (10:00 Egypt).** Every stop point is decided here; the machine records each decision in STATUS
  and continues. If a step cannot be done as written, it records why in STATUS, skips only that step and continues with every
  step that does not depend on it.
- **Memory:** batch 130 fp32 without activation checkpointing if it fits; otherwise with checkpointing after the identity check
  (as P6). If the identity check fails, checkpointing is not used and the run is reported as blocked.
- **Budget:** bias-1 seeds 0–4 are always completed (hard limit US$12 including bandwidth). Bias-0.9 seeds then start only while
  the cumulative spend plus the measured cost of one more run stays ≤ US$10. Partial bias 0.9 follows A53.
- **Gate and comparison:** the gate is computed and written to STATUS and `results/replication/pldg/gate.md`, then the
  comparison runs without waiting, with the verdict rule fixed in A44/A53 (pass → formal; fail → second-tier, descriptive).
- **Speed (engineering only; no change to the mathematics, numerics or recipe):** DataLoader workers sized to the CPU,
  pinned memory, persistent workers and prefetching; data download and environment set-up in parallel; arm-a feature
  extraction for finished seeds runs beside the next training run only if that run's step time stays within 10 % of its solo
  speed. **Not allowed:** mixed precision, TF32, changed batch size, image size, augmentation, epochs, patience or any other
  setting. Step time with and without each change is recorded.

**A55 (2026-11-30; P6b budget and PLDG fidelity findings; author's decisions, sent to machine 4 before any bias-0.9 run and before
the bias-1 gate).** Seen before this amendment: bias 1 seed 0 (test AUROC 0.606 on `test_bias_1_1`; 0.909 on `test_bias_0_1`; best
validation 0.956 at epoch 35) and machine 4's fidelity check (`scripts/replication/p6b_pldg_mixup_check.py`).
- **Budget:** the A53/A54 cap is raised from US$10 to **US$14** (bandwidth included) so that bias 0.9 can complete 5 seeds. Same
  rule otherwise: a bias-0.9 seed starts only while cumulative spend plus the measured cost of one more run ≤ US$14; bias-1 seeds
  are always completed.
- **Fidelity check (findings only; registered runs unchanged):** PLDG's mixup pairs images and labels correctly (0 of 130,000
  mismatched rows over 1,000 steps; EPVT's released code: 988 of 1,000 steps). Two paper–code differences are recorded for PLDG
  and **not** changed: (a) domain prompts are assigned in loader order while the mixed images are reordered
  (`domainbed/algorithms.py:3510–3514, 3543–3561, 3568`), so in effect each image gets a random domain prompt; (b) leftover images
  of the larger pseudo-domain are mixed with themselves (`lib/misc.py:203–206`, `algorithms.py:3558–3559`), whereas the paper says
  every image is mixed. No prompt-fix or mix-every-image version is run: the paper does not say which domain prompt a mixed image
  receives, so any fix would be our interpretation, and EPVT kept the same flaw and reproduced.
- **EPVT disclosure (verdict unchanged):** EPVT's released code has the same prompt–domain mismatch
  (`algorithms.py:2083–2089, 2105–2110`; prompt not x_i's domain in 79.9 % of rows, neither image's in 59.2 %). A36 fixed only the
  labels; our reproduced EPVT runs carry this mismatch. It was found after the P6 verdict, which stands as registered, and is
  added to `docs/P6_EPVT_AUDIT.md` and section P6 of `docs/REPLICATION_RESULTS.md`.

**A56 (2026-11-30; P6b: what happens if the bias-1 gate fails; author's decision; recorded before the bias-1 gate is computed).**
Seen: bias 1 seed 0 only (0.606), the A55 fidelity findings; seeds 1–4 are running and unscored.
- **If the bias-1 gate passes:** continue to bias 0.9 under the US$14 rule (A55), as registered.
- **If it fails:** no bias-0.9 run starts. Machine 4 runs a **fixed diagnostic checklist** (findings only; no setting is tuned):
  1. **Port check:** a diff of our PLDG tree against `1dd9999` shows only the registered port changes (paths, split, folder names).
  2. **Data and scoring:** the trap-set images and labels, the eval transform, the best-validation checkpoint and the scorer are
     the ones registered; the per-epoch validation and test curves of every seed are plotted (test curve descriptive only).
  3. **Pseudo-domains:** the cluster sizes at epochs 0 and 10 for each seed, and their agreement with Bissoto's artifact domains
     (adjusted Rand index); a degenerate clustering (one cluster > 80 %) is reported.
  4. **Seed spread:** the five seeds' test AUROC and whether any seed reaches the target.
  5. **Shared components:** the parts PLDG shares with EPVT (backbone, data loader, augmentation, scorer) behave as in our
     reproduced EPVT runs (same transform outputs on fixed images; same ERM path).
  6. **Known open points:** which Bissoto split PLDG's figure uses (not stated; split 1 assumed, as for EPVT) and the A55
     paper–code differences, listed without action.
- **What a finding permits:**
  - **A port or pipeline error of ours** (items 1, 2, 5): fix it, re-run the five bias-1 seeds unchanged otherwise, recompute the
    gate; disclosed. This corrects our mistake, so the new gate replaces the old one.
  - **A paper–code difference with an unambiguous paper version** (not the A55 items, which are ambiguous): one disclosed
    paper-version re-run of the five bias-1 seeds, reported beside the registered runs, as A52 did for SilverLining.
  - **Anything else, or nothing found:** stop. P6b is "not reproduced" at bias 1; bias 0.9 keeps the A50 descriptive comparison;
    the bias-1 comparison is second-tier (Holm over the 4 comparisons run). The authors are asked about the gap.
- **Never permitted:** changing hyperparameters, splits, seeds, epochs, patience, selection or the tolerance; adding seeds; trying
  other Bissoto splits. Every re-run stays within the US$14 cap; if a permitted re-run would exceed it, the author is asked.

**A57 (2026-11-30; P9 moved to a larger machine and extended with a released-defaults run and diagnostics; author's decision;
recorded AFTER released-code results with the paper's settings were seen, BEFORE any A52 paper-version run, any released-defaults
run and any P9 arm).** Seen: released-algorithm runs with the paper's settings (A49): pnu_spatial (SilverLining Spatial 0.091 /
0.001, …), pnu_spectral seeds 10–11 (gated variant 0.585 / 0.582), and the 1-epoch smoke result (0.743). No arm or location result.
- **Why:** A49 applied the paper's settings (patch 14, K spectral 1/256, β 0.95, 20 epochs) to the released cleaning algorithm.
  The released code's own defaults are patch 7, K spectral 1/128, alpha 0.5, 15 epochs. That combination of released algorithm
  and paper settings may never have been run by the authors; the patch size alone changes how much the released cleaning masks
  (≈ 40 % at patch 14). Patch 7 does not fit in 16–20 GB at the code's batch 64.
- **Machine 3:** finishes the SilverLining run in progress (no partial run is discarded), then runs P8 DISC faithfulness
  (A46/A49) to its gate and verdict, pushes and stops. It starts no further P9 work.
- **Machine 5 (≥ 48 GB GPU) does all remaining P9 work:**
  1. **Released defaults (new, faithful-to-code run, like A46 for DISC):** the released code exactly at its own defaults (patch 7,
     K spectral 1/128, alpha 0.5, 15 epochs, batch 64, everything else as released; only `port.patch`), all three variants ×
     three settings × seeds 10/11/12, same metric and gate values (0.93 / 0.97 / 0.94 within 0.05; also vs 0.03).
  2. **Diagnostics (findings only):** the debiaser's own counter-shortcut AUROC (expected near 0 if it learned the shortcut); its
     attention maps on 20 shortcut images per setting (does it peak on the "R"/"L" patches?); a synthetic patch-index test (a mark
     in a known patch is reported at that index); a line-by-line list of every change in `port.patch` with a statement that none
     touches the method; the clean-validation AUROC per epoch and the selected epoch of every run.
  3. **The remaining A49 runs** (released algorithm, paper settings) not finished on machine 3, so that that configuration is
     complete; **the A52 paper-version runs; the location variant; arms a–d; comparisons**, all as registered (A47, A49, A51,
     A52), with the lung template rebuilt and checked against the committed `results/replication/silverlining/lung_template*`.
- **Verdict rule (extends A52; it can only favour SilverLining):** per setting, SilverLining counts as reproduced if any of its
  three configurations passes the gate (released defaults, released algorithm with paper settings, paper version). Our arms are
  then compared formally with the passing configuration (if several pass, the one with the highest 3-seed mean clean-validation
  AUROC), Holm as A47. If none passes, the setting is second-tier, compared descriptively with the best of the three. Every
  configuration is reported.
- **Disclosure, stated with every P9 result:** this extension was decided after seeing released-algorithm results with the paper's
  settings; every added configuration can only favour SilverLining.
- **A57 addendum (2026-11-30, author; operational, before the run in progress was scored):** machine 3 finishes the SilverLining
  run in progress only if it will end within about one hour; otherwise it stops it **unscored** (no test pass, no result) and
  moves to P8 at once. Any stopped run is re-run from the start on machine 5 and listed in STATUS.

**A58 (2026-11-30; P6b exploratory test of the recovered trap protocol; author's decision; recorded AFTER bias-1 seeds 0–3 of
the registered runs (0.606, 0.562, 0.614, 0.573) and machine 4's gap investigation
(`results/replication/pldg/gap_investigation.md`), BEFORE any run described here).**
- **Status: exploratory.** It never replaces the registered P6b result (A44/A53–A56), carries no verdict and no gate, and is
  reported beside the registered runs as a test of one hypothesis: that PLDG's Fig. 8 came from the authors' unreleased trap-set
  trainer, whose protocol survives in the repository's bytecode (`trap_train_ept.py`, Feb 2023).
- **Protocol (recovered from that bytecode; everything else exactly as the registered P6b runs, i.e. PLDG's released method
  code, A44/A49 settings):** (1) epoch = EPVT's unit, `int(min over artifact domains |env| / 26)` = 13 steps at bias 1, so 100
  epochs = 1,300 steps; (2) class-balanced sampling (`make_weights_for_balanced_classes`) over the pooled training set, batch
  130; (3) validation on `val_bias_1_1` once per epoch in that unit, patience 22, best-validation checkpoint (`>=`), hard stop at
  epoch 105; (4) clustering at epochs 0 and 10 counted in that unit, as released. Bias 1, Bissoto split 1, seeds 0–4, scored once
  on `test_bias_1_1` and on `test_bias_0_1`.
- **One shot:** no other protocol variant, setting, seed or split is tried. Reported: the five seeds, their mean, and its
  distance from 0.714. Reading fixed in advance: a mean within 0.05 of 0.714 is reported as evidence that the gap comes from the
  unreleased protocol; otherwise the gap is reported as unexplained (grid-search selection or other unreleased code).
- **Budget:** within the A55 cap (US$14). Runs after the registered seed 4, the gate, the A56 checklist, arm a and the comparison.
- **Authors:** asked on 2026-11-30 which script and settings produced Fig. 8 (`docs/EMAIL_DRAFT_YAN_PLDG.md`).

**A59 (2026-12-01; stop runs whose outcome is settled, futility rule, machine-5 order; author's decision; recorded after P8
faithfulness sets 1–2 and the P9 released-algorithm/paper-settings results were seen, before any further P8 set is scored and before
any machine-5 run).**
- **P8 DISC faithfulness: stopped after trap sets 1–2.** DISC scored 0.344 and 0.189 (sets 1, 2); a 5-set mean ≥ 0.501 would need
  sets 3–5 to average ≥ 0.657, above every DISC trap-set result seen on this benchmark (0.45–0.53 with the correct cache; published
  mean 0.551). Sets 3–5 in progress are stopped **unscored**. Reported: ERM 5-set mean 0.405 (within 0.05 of the published 0.364:
  the shared-cache bug explains the published ERM value) and DISC sets 1–2; the faithfulness gate is **failed (decided by
  futility after 2 of 5 sets)**. P8 stays second-tier (A37/A46); the descriptive comparison stands. The authors are asked about
  the cache order, the code and concept bank behind Table 1, and their ISIC logs (`docs/P8_DISC_GAP_AUDIT.md`;
  `docs/EMAIL_DRAFT_WU_DISC.md`). No set-5-cache or "Owl" variant is run.
- **Futility rule for every remaining reproduction attempt** (P9 configurations; A58): after the **first seed** of a configuration
  in a setting, if its score on the gated metric is **more than 0.25 below the published value**, that configuration is declared
  failed for that setting ("failed by futility after 1 seed") and its remaining seeds are skipped. Otherwise all registered seeds
  run and the gate is computed as registered.
- **Machine-5 order (replaces the order in `docs/GPU_PROMPT_MACHINE5_SILVERLINING.md`):**
  1. Released defaults (A57 item 1): seed 10 of pnu_spatial, pnu_spectral and pnu_both (gated variant per setting: Spatial,
     Spectral, Both); futility rule; complete to seeds 10/11/12 only the settings that survive, then the other two variants of
     those settings (needed for "best variant").
  2. Diagnostics (A57 item 2): debiaser counter-shortcut AUROC, attention maps, patch-index test, port review, per-epoch
     clean-validation AUROC (cheap; all run).
  3. A52 paper version: **pnu_spatial is not run** (its class-mean patch union covers 52 / 52 / 0 % of the "R" and 11 / 0 / 0 % of
     the "L" across seeds, measured on the masks before any paper-version training, so it cannot remove the shortcut); pnu_spectral
     and pnu_both: seed 10 first, futility rule.
  4. A49 configuration (released algorithm, paper settings): already failed on pnu_spatial and pnu_spectral; pnu_both seed 10
     with the futility rule; the missing pnu_spectral "Both" seed 12 is not run (its setting's gate already failed).
  5. Location variant and arms a–d (thesis evidence, run in any case): ERM, "ROI masking alone", arms a–d, and the SilverLining
     configuration with the highest 3-seed mean clean-validation AUROC on pnu_spatial (or, if none completed three seeds, the
     best single-seed one, labelled as such); 3 seeds.
  6. Gates and comparisons per A57; every skipped run is listed with its reason.

**A60 (2026-12-01; P9 machine 5 runs unattended overnight; author's pre-decisions; recorded before machine 5 is rented and
before any machine-5 run).** No machine-5 result exists. Machine: RTX 6000 Ada 48 GB (vast.ai, US$0.579/h plus bandwidth).
- **No questions before 08:00 UTC (10:00 Egypt).** Every stop point is decided here or in A57/A59; the machine records each
  decision in STATUS and continues. If a step cannot be done as written, it records why, skips only that step and continues with
  every step that does not depend on it. Open questions are collected for the final report.
- **Pre-decided stop points:** (1) lung template differs from the committed one → record both, use the **committed** template for
  every template-dependent run (it is the one registered under A51) and flag it; (2) the released code does not fit in 48 GB at
  patch 7, batch 64 → that configuration is "blocked (memory)", no batch, precision or patch change, continue with the next step;
  (3) SilverLining's pinned stack (torch 2.3.0, torchvision 0.18.0, Python 3.12) cannot be installed → use the nearest torch 2.x
  build that installs on this GPU, record the exact versions as a deviation, continue; (4) a run crashes → one restart from the
  start (never from a partial checkpoint unless the released code resumes by itself); a second crash → "failed (crash)", logged,
  continue; (5) a test set is never scored twice.
- **Budget: hard cap US$15** (bandwidth included; spend = elapsed rental hours × hourly rate + bandwidth). After the first full
  run the machine measures the cost per run and keeps a projection in STATUS. **Protected:** item 5 of the A59 order (location
  variant, ERM, "ROI masking alone", arms a–d and one SilverLining configuration, 3 seeds) and the diagnostics always run. Items
  1, 3 and 4 run in the A59 order only while spend + their projected cost + the projected cost of the protected runs stays ≤ US$15;
  any run skipped for budget is listed as "skipped (budget, A60)". At US$15 everything stops, results are pushed and the
  machine reports.
- **Speed (engineering only, as A54):** DataLoader workers sized to the CPU, pinned memory, persistent workers, prefetching;
  environment set-up and data download in parallel; independent jobs side by side only if each job's step time stays within
  10 % of solo. **Not allowed:** mixed precision, TF32 changes, batch size, patch size, image size, epochs or any other setting.
- **Disclosure:** none needed beyond A57/A59; these are operational rules and can only reduce what is run.

**A61 (2026-12-01; P6b A58 stopped early; author's decision; recorded after A58 seed 0 (0.577 on `test_bias_1_1`) was seen and
before seed 1 is scored).**
- **Decision:** A58 seed 1 (running, due ≈ 12:00 UTC) is finished and scored once as registered; **seeds 2–4 are not run**.
- **Why:** A58 is exploratory and carries no gate (A58). Its pre-set reading ("within 0.05 of 0.714") would need seeds 1–4 to
  average ≈ 0.686, above every PLDG model trained in this programme (ten registered and A58 runs, 0.562–0.619). The author stops
  it to free the machine; the futility rule (A59) did not trigger (seed 0 is 0.137 below the target, not 0.25), so this is a
  discretionary stop, not a futility stop.
- **Reporting:** "A58 stopped by the author after 2 of 5 seeds (A61)"; both seeds reported with their mean and distance from
  0.714; **no reading is applied** (the A58 reading was defined for five seeds). The registered P6b result (A56: not
  reproduced) is unchanged.

**A62 (2026-12-01; P11 = Kina & Petersen, "Prevalence calibration as shortcut mitigation", MICCAI 2026 MLMI workshop; author's
decision; recorded before any P11 data download, feature extraction, training or score).** Screen: `docs/CANDIDATE_SCREEN.md`.
Seen: the paper (arXiv 2609.07922v1; accepted version as reported by the author) and the code at
`github.com/Amineki6/calibration` @ `f88bddb`. No P11 run of any kind.
- **Target (tier 1 if the gate passes):** Table 1, CheXpert, frozen MedImageInsight, **DCSM without recalibration**
  (`method=dataset_score_matching`, fairness selection, no `*`): aligned AUROC 0.773 ± 0.003, **misaligned AUROC 0.890 ± 0.017**,
  fairness score 0.828 ± 0.007 (N = 10). Post-hoc recalibration is not a target: it needs the drain label at inference, and on the
  fully misaligned test set the drain label determines the class.
- **Benchmark check (not a gate):** ERM* (`method=standard`, BCE selection, frozen MedImageInsight): 0.898 / 0.642 / 0.749.
- **Gate:** 10-run mean misaligned AUROC within **0.05** of 0.890 (also reported vs 0.03). Aligned AUROC and fairness score are
  reported against their published values beside it (no gate).
- **Data:** CheXpert-v1.0-small (the version the code's paths name), obtained from the Kaggle mirror `ashery/chexpert`; the
  author obtained Stanford AIMI access on 2026-12-01 and accepts its research-use agreement; **AUTHOR CONFIRMATION REQUIRED:** that
  the agreement permits processing on rented cloud GPUs. Integrity before any run: every path in the repository's `csv_data/`
  resolves; the test loader (`dataset.py:192-218`) rebuilds pure 50-image aligned / misaligned sets; image sizes match the small
  version. Any failure stops P11 before training. Their CSVs and our per-image scores of the 100 test images are not images and
  may be committed; no image is committed.
- **Encoder:** the code's own source (`model.py`: a local clone of the `lion-ai` MedImageInsights repository); file hashes are
  recorded and compared with Microsoft's official release where reachable; a difference is recorded before any run, and the code's
  source is still used.
- **Protocol (paper wins over code where they differ):** their code unchanged except a paths-only port patch; train / val =
  `train_drain_shortcut.csv` / `val_drain_shortcut.csv` (2,307 / 577; `balance_val=false`, the code's default and the paper's sizes);
  2-layer head, AdamW lr 1e-4, weight decay 0.005, **75 epochs** (paper; code default 150), batch 64, EMA 0.9 (code); features
  extracted once into a fresh, P11-only cache; **50 Optuna trials** with `GPSampler` on validation only (DCSM λ in [0.1, 1e4],
  log), DCSM selected on the fairness score, ERM* on BCE; then **10 final runs** (seeds 42-51, the code's rule). Test sets are
  scored once per final run and never used for any choice. If the code also scores test during Optuna trials, those scores are
  recorded as such and never read.
- **Futility (A59):** if final run 1's misaligned AUROC is below 0.640 (more than 0.25 under 0.890), DCSM is "failed by futility
  after 1 run" and runs 2-10 are skipped.
- **Uncertainty:** each test set has 50 images (25 per cell), so image sampling dominates; every mean is reported with a crossed
  run × image bootstrap CI (10,000), as in A39.
- **Our arms (information-matched: DCSM uses the drain labels in training and in validation selection, as arms a, b, d do; A45):**
  a = mask_cmc on the frozen MedImageInsight features; b = DINOv2 ViT-B/14 @ 518 + mask_cmc; d = EfficientNet-B0 trained on masked
  images (A20 recipe) + mask_cmc; c = U-MtE (label-free; reported, not the information-matched comparison here); plus ERM and
  "ROI masking alone" (DINOv2 + logistic head, masked vs unmasked), as P9 (`scripts/replication/p9_arms.py`). Group flag = `Drain`.
  Selection for every head: the fairness score on the validation split (the competitor's own criterion). 10 seeds per arm.
- **Lung ROI (as A51):** primary = a fixed population template (mean torchxrayvision PSPNet lung mask over the training images with
  Pneumothorax = 0 and Drain = 0, > 0.5, dilated by 3 % of the side), the same region for every image; secondary (no verdict) =
  per-image PSPNet masks, empty -> whole image. A drain inside the lungs stays inside this ROI; that is the point of the test.
- **Comparison:** misaligned AUROC is primary; arms a, b, d vs DCSM, crossed run × image bootstrap, Holm over 3. **"Beaten"** = the
  Holm-adjusted CI of the misaligned-AUROC difference excludes 0 **and** the arm's fairness-score mean is not below DCSM's. Aligned
  AUROC reported beside. Gate failed → second-tier, descriptive, same table.
- **Drain location (finding, not a gate):** the share of drain pixels inside the lung template, measured on author-traced drains
  in about 40 drain-positive images (tracings kept off the repository; only summary numbers committed).
- **Budget:** US$5 including bandwidth (estimate: a few GPU-hours; frozen encoder, ≈ 3,000 images).
- **A62 addendum (2026-12-01, author; before any P11 run):** before training, the machine searches for trained P11 models released
  by the authors (their repository, README, issues and releases; the paper and its supplement; Hugging Face; the authors' pages).
  None were found at screening. If any are found, each is scored once on the two test sets as a **descriptive check only**; the
  gate is always computed from our own re-runs of their method (A62), never from a released checkpoint.

**A63 (2026-12-01; P12 = one further target chosen by the machine under rules fixed here; author's decision; recorded before any
P12 search result, download or run).** The author delegates the choice of ONE target to machine 4 (RTX 4000 Ada 20 GB; about
14 GB free disk; ISIC 2019 / HAM10000 / ISIC 2018 / Bissoto trap sets and 4,700 CheXpert-small images already on it; Kaggle CLI).
- **Eligible:** peer-reviewed 2022-2026 method for shortcut / spurious-correlation / artifact mitigation evaluated on medical
  images; released training code for the targeted table; a target number in a TABLE with seeds or SD; data obtainable without a
  new agreement by the author (already on the machine, or an open licence such as CC BY / CC0 / MIT); fits the disk; 5 seeds
  within the budget. **Excluded:** every paper in `docs/CANDIDATE_SCREEN.md` and `docs/AGENT_PROMPT_PAPER_MINING.md`'s done /
  screened lists (P1-P11, LADDER, Evidential Alignment, LVLM-VA, ASM, SLIM, TIE, ...), credentialed data (PhysioNet, data-use
  committees), Kaggle competition data, purchases, and any paper with a published or public independent reproduction (checked:
  ML Reproducibility Challenge / ReScience, GitHub issues and forks reporting reproduced numbers).
- **Ranking:** the scorecard of `docs/AGENT_PROMPT_PAPER_MINING.md` (relevance to the inside / outside-ROI claim first, then
  reproducibility risk, venue, benchmark fit, compute, label use). Preference for benchmarks whose data are already on the machine.
  The screen (every paper considered, with its reason) is written to `docs/CANDIDATE_SCREEN.md` before the choice.
- **Registration before anything else:** the machine writes the target-specific registration as **A63-P12** (target table and
  number, gate metric, protocol as written in the paper, where paper and code differ the paper wins unless the paper names the
  code version, seeds, ROI, arms, comparison), commits and pushes it **before any P12 download, environment build, run or score**.
  Nothing in A63-P12 may be changed after any P12 number is seen; a later correction is a new, dated, disclosed amendment.
- **Fixed rules (as A38 / A39 / A45 / A59 / A62):** gate within 0.05 of the published value (also vs 0.03); 5 seeds unless the
  paper states another number; futility after the first seed (> 0.25 below); arms a-d with an information-matched comparison
  (label-free competitor → arm c; competitor using artifact / group labels → arms a, b, d); label-independent ROI only (a fixed
  template as A51 if per-image masks could depend on the label; arms needing an ROI are "not applicable" if none exists);
  crossed seed x image bootstrap; Holm over the arms compared; **"beaten" = Holm-adjusted CI of the primary-metric difference
  above 0** (plus the paper's own secondary metric not worse, if it has one); gate failed → second-tier, descriptive.
- **No target is a valid outcome:** if no candidate meets every eligibility rule, nothing is registered or run; the screen is
  pushed and the machine stops.
- **Budget:** US$5 for P12 including idle and search time (US$0.221/h). Screening ≤ 3 h of machine time.

**A63-P12 (2026-12-01 ~21:20 UTC by machine 4's clock; P12 = Bissoto et al., ECCV 2022 Workshops; registered by machine 4 under
A63 BEFORE any P12 download, environment build, run or score).** Screen: `docs/CANDIDATE_SCREEN.md` ("2026-12-01, P12").
Seen before this registration: the paper (arXiv 2208.09756v1, full text), its code (read, not run), and every earlier result of the
programme on the same trap test set `test_bias_1_1` (P6: ERM, EPVT, arms a–d; P4/P6 used the same trap sets). No P12 number.
- **Paper:** A. Bissoto, C. Barata, E. Valle, S. Avila, "Artifact-Based Domain Generalization of Skin Lesion Models", ECCV 2022
  Workshops (ISIC Skin Image Analysis), LNCS, doi 10.1007/978-3-031-25069-9_10. **Code:** github.com/alceubissoto/artifact-
  generalization-skin @ `54b20fbcd53524616f64bb5b9237eebc2cb270b8` (HEAD, 2022-10-21; trap-set CSVs and the inferred artifact
  annotations `isic_inferred_wocarcinoma.csv` included).
- **Primary target (gate): Table 3, "GroupDRO (Ours)", ROC AUC 0.68** on the strong trap test (training bias = 1) — the row the
  released code produces end to end (artifact-based environments + GroupDRO, ResNet-50). **Gate: |mean over runs − 0.68| ≤ 0.05**
  (also reported vs 0.03). **Secondary (reported, separate check, no effect on the arms' verdict): Table 3, "Full Pipeline (Ours)",
  0.74** = the same trained models tested on NoiseCrop images; NoiseCrop is NOT released and is implemented from §3.3 (below).
  ERM (0.58) is not re-run (budget); it is not part of A63.
- **Runs:** 10 (paper §4.2: "average of 10 runs … Each run has a different training/validation partition and random seed"; Table
  3's values are taken to be the bias-1 points of those curves — inferred, not printed next to the table). Run k = Bissoto trap set
  bias 1, split k (`trap_sets/{train,val,test}_bias_1_k.csv`, k = 1…10), `cfg.seed = k` (`run.sh`).
- **Protocol (paper; where it is silent, `run.sh`'s GroupDRO command, whose ARGUMENTS are used — its `exp_name` string disagrees and
  is ignored):** ResNet-50 ImageNet-pretrained (`torchvision`, `train_from_scratch=False`); SGD momentum 0.9 (`train.py:155-158`),
  **lr 1e-4, weight decay 0.01, batch 128** (grid values not printed in the paper → code), GroupDRO (`robust=True`,
  `reweight_groups=True`, `alpha=0.01`, `gamma=0.1`, `generalization_adjustment=0`, `robust_step_size=0.01` default); groups = class ×
  combination of the 7 inferred artifacts binarised > 0.6 (`data/skin_dataset.py`); up to 100 epochs, **early stopping patience 22**
  on validation AUC, best-validation checkpoint (`train.py:248, 267-270`); their transforms (train: flips, RandomResizedCrop(224,
  0.75–1), rotation 45, ColorJitter(hue 0.1); validation and test use the same random transform; **test = 50 augmented replicas per
  image**); mixed precision as in their own code (`torch.cuda.amp`). **Gate metric = their code's test AUC** (`train.py:336-341`:
  AUC over all replica predictions); beside it, the AUROC of the per-image mean of the 50 replica probabilities. Port: paths only
  (`/artifact-generalization-skin/…`, `.jpeg` → our ISIC 2019 mirror), the OOD block (`train.py:277-324`; PH2, Derm7pt, PAD-UFES
  not on the machine, not part of the target) skipped; per-image test probabilities written (logging only).
- **NoiseCrop (secondary; our implementation of §3.3):** lesion mask = A39 ROI (HAM10000 manual → ISIC 2018 Task 1 manual → our
  lesion U-Net, label-independent; the paper's segmentation model [10] differs) → convex hull → background (outside the hull)
  replaced by uniform noise U{0..255} per RGB channel (seeded by image id) → square crop centred on the hull's bounding box with
  side = max(width, height) (aspect ratio kept; area outside the image filled with noise) → their test transform, 50 replicas,
  the same best checkpoints.
- **Futility (A59):** if run 1 (split 1) has gate-metric AUC < 0.43 (0.25 below 0.68), P12 stops ("failed by futility after 1 run").
- **Arms (GroupDRO uses artifact/group labels → arms a, b, d are the information-matched comparison, A45; arm c reported):** on each
  split k, as A39/A41 (lesion ROI as A39; flags = Bissoto's artifacts > 0.6 with ≥ 3 fit images per flag × class; heads class-balanced
  logistic regression, mask_cmc mode and C chosen on validation AUROC of `val_bias_1_k`, C ∈ {0.01, 0.1, 1, 10}; arm d's grid A21):
  **a** = mask_cmc on the 2,048-d penultimate features (input of `fc`) of run k's GroupDRO network on lesion-masked images, deterministic
  transform (Resize 224 × 224, ImageNet normalisation); **b** = DINOv2 ViT-B/14 @ 518 lesion-masked + mask_cmc; **c** = U-MtE (label-free);
  **d** = EfficientNet-B0 trained on lesion-masked images (A20 recipe, seed 1234, one encoder per split) + mask_cmc; plus ERM (DINOv2
  unmasked + logistic) and "ROI masking alone" (DINOv2 masked + logistic). Each test set scored once per split.
- **Comparison:** primary metric = test AUROC on `test_bias_1_k` (per image: the competitor's mean of 50 replica probabilities; the
  arms' single deterministic score); arms a, b, d vs GroupDRO, paired by split; crossed split × image bootstrap (10,000; one Poisson
  weight per image id shared by every split and method); **Holm over 3; "beaten" = Holm-adjusted CI of the AUROC difference above 0**
  (the paper has no secondary metric). Gate failed → second-tier (descriptive). Full Pipeline reported beside (descriptive).
- **Budget:** US$5 for all of P12 (A63), spend clock from 21:07:05 UTC 2026-12-01. Before each run k ≥ 2: if spend + one measured run
  + ≈ US$0.8 reserved for the arms would exceed US$5, no further run starts; a gate on fewer than 10 runs is reported as partial
  (no verdict).

**A63-P12 withdrawn (2026-12-01 ~21:45 UTC by machine 4's clock; author's instruction "Focus on papers after 2024 and not xray",
received after A63-P12 was pushed; recorded BEFORE any P12 number exists).** Run 1 (split 1) had been started at 21:40 UTC and was
stopped before its first epoch ended (no validation or test value was computed or read). The A63-P12 target (Bissoto et al., ECCV
2022 Workshops) is a 2022 paper, so it no longer meets the author's added restriction; it is withdrawn, not changed. The screen
continues with papers published in 2025 or 2026 on non-X-ray medical images; a new target, if any, is registered as A63-P12b
before any download, build, run or score. The 512-px image copy and the port of A63-P12 stay on disk unused (rebuildable).

**A64 (2026-12-03; P12b: eligibility widened to papers WITHOUT released code, re-implemented from the paper; author's decision;
recorded after the A63 screen found no eligible target and before any P12b registration, download, run or score).** No P12 or
P12b number exists. **Disclosure:** the eligibility rule was widened after a screen found no target; it changes which paper may
be chosen, never how a chosen paper is judged.
- **Eligible (replaces A63's first bullet for P12b):** published **2025 or later** at a **strong venue** = MICCAI (main track),
  IPMI, Medical Image Analysis, IEEE TMI, Nature / Nature Communications / Nature Machine Intelligence / npj Digital Medicine,
  Lancet Digital Health, NeurIPS, ICML, ICLR, CVPR, ICCV, ECCV, AAAI (no workshops, no preprints); a mitigation method for
  shortcuts / spurious correlations / artifacts on **non-X-ray** medical images (author's restriction of 2026-12-01); a TABLE
  number with seeds or SD; data under an open licence or already on the machine, fitting its disk; not excluded by A63.
  **Released code is no longer required.**
- **Re-implementation (when no training code is released):** eligible only if the paper (main text + supplement) specifies the
  method fully: loss / algorithm equations, architecture and initialisation, optimiser, learning rate, batch size, epochs or
  steps, model selection, data splits (or a reproducible rule) and preprocessing. Every detail the paper does not state is listed
  in the registration with the value chosen **before any run** (rule: the value of the code base the paper says it builds on,
  else the most common default, never a value chosen by trying); more than 3 unstated details that could plausibly move the
  target → not eligible. Released partial code (e.g. a model file) is used where it exists.
- **Implementation checks before the gate:** unit tests of the loss / algorithm against the paper's equations (and a toy case
  with a known answer where possible); the paper's own baseline row (ERM or equivalent) is re-run with the same pipeline as a
  **benchmark check**: if it misses its published value by more than 0.05, the pipeline does not match the paper → P12b is
  reported as "not reproducible from the paper (benchmark check failed)", second-tier, and the comparison is descriptive.
- **Wording of outcomes:** gate passed → "reproduced from the paper (our re-implementation)", formal comparison exactly as
  A63; gate failed with the benchmark check passed → "our re-implementation did not reach the published value" (never "the
  paper does not reproduce"), second-tier. Our re-implementation is released with the code.
- **Preference order:** released training code > partial code > paper only, at equal relevance.
- **Unchanged from A63:** registration (as A63-P12b) committed and pushed before any download, build, run or score; gate 0.05
  (also 0.03); seeds as the paper states, else 5; futility (A59); information-matched arms; label-independent ROI (A51); crossed
  bootstrap; Holm; "beaten"; "no target" is a valid outcome.
- **Budget:** US$8 for P12b including search, implementation and idle time (re-implementation takes machine time). Screening
  ≤ 3 h; implementation and checks ≤ 8 h, else stop and report.

**A65 (2026-12-03; P12c: stepwise loosening of the A64 eligibility rules; author's decision; recorded after the A64 screen found
no eligible target and before any P12c search, registration, download, run or score).** No P12 / P12b / P12c number exists.
**Disclosure:** eligibility was loosened after two screens found no target; the step at which the target was found is reported
with every P12c result. Loosening changes which paper may be chosen, never how it is judged (A63 / A64 gate, checks, wording,
"beaten" and budget unchanged).
- **Steps, applied in order; the search stops at the first step that yields an eligible paper; within a step, the A63 ranking:**
  1. the seeds / SD requirement is dropped (a single published table number is gated as A63 / A64; our run-to-run spread is
     reported beside it);
  2. + X-ray allowed (artifact or device shortcuts only, e.g. drains, tubes, markers, text; not demographic attributes);
  3. + 2024 allowed;
  4. + any peer-reviewed journal or main-track conference (still no workshops, no preprints).
- **Never loosened:** peer review; an artifact / acquisition shortcut (not demographic); a TABLE number; open data that fit the
  machine; at most 3 unstated details for a re-implementation (A64); papers excluded by A63 stay excluded unless they were
  rejected only for a rule loosened here, in which case they are re-screened at the step that admits them.
- **Ranking addition:** a method that uses information our arms cannot use (e.g. oracle clean images or pixel artifact masks)
  ranks below one that does not, because no information-matched comparison exists for it.
- **Budget:** the remaining A64 allowance (US$8 for P12b + P12c together).
- **A65 addendum (2026-12-03, author; before any P12c search or result):** X-ray stays EXCLUDED (the author's restriction of
  2026-12-01 is not loosened). Step 2 is removed; the steps are now: 1 = seeds / SD not required; 2 = + 2024; 3 = + any
  peer-reviewed journal or main-track conference. X-ray joins the "never loosened" list.

**A63-P12c (2026-12-03 ~16:25 UTC by machine 4's clock; P12c = Pahde et al., ICLR 2025, found at A65 STEP 1 (seeds / SD not
required); registered by machine 4 under A63 + A64 + A65 BEFORE any P12c download, environment build, run or score).** Screen:
`docs/CANDIDATE_SCREEN.md` ("2026-12-03, P12b (A64)": no eligible target; "2026-12-03, P12c (A65)", step 1). Seen before this
registration: the paper (arXiv 2202.03482v3, full text), its code at the commit below (read, not run), the file names in the authors'
released-model folder (no file downloaded). No P12c number. **Disclosure (A65):** found at step 1, i.e. the published cell is one
model with no seed spread; row 32's earlier rejection is overturned by A65 step 1 as argued in the screen (author may overrule).
- **Paper:** F. Pahde, M. Dreyer, L. Weber, M. Weckbecker, C. J. Anders, T. Wiegand, W. Samek, S. Lapuschkin, "Navigating Neural
  Space: Revisiting Concept Activation Vectors to Overcome Directional Divergence", ICLR 2025. **Code:** github.com/frederikpahde/
  pattern-cav @ `4b6ac068199f56b80d15b92ee189ff657f86c7d9` → `third_party/pattern_cav/` (SOURCE.md, paths-only `port.patch`,
  plus the registered deviations below as separate, listed hunks). **Released models:** the README's Google Drive folder
  (`19C7Ancvz_JjuyPr90qP0xhHWRj5br25A`): `checkpoint_{vgg16,resnet18,efficientnet_b0}_isic_attacked_ch_time.pth` (2024-02-02) =
  their Vanilla models of the controlled ISIC 2019 experiment; SHA-256 recorded on download.
- **Targets (gate), Table 1 / Table 8, ISIC 2019 (controlled, timestamp artifact), RR-ClArC with pattern-CAV ("Pattern (ours)"),
  accuracy on the BIASED test set:** **EfficientNet-B0 0.72** (Tables 1, 8), **VGG-16 0.69** (Tables 1, 8), **ResNet-18 0.66**
  (Table 8). Gate per architecture: **|mean over the 5 runs − published| ≤ 0.05** (also reported vs 0.03). Clean-test accuracy
  reported beside (published 0.85 / 0.80 / 0.83). ResNet-50 and ViT (Table 1) have no released checkpoint and are not run.
- **Benchmark check (A64; before any correction run):** each released Vanilla checkpoint scored once with their evaluation code
  on the clean and the biased test sets; published Vanilla (Table 8) EfficientNet-B0 0.87 / 0.55, VGG-16 0.82 / 0.28, ResNet-18
  0.84 / 0.43 (clean / biased). |ours − published| > 0.05 on either → that architecture is "not reproducible from the paper
  (benchmark check failed)", second-tier, its comparison descriptive.
- **Data:** ISIC 2019 Training Input + Ground Truth from the README's S3 links (CC BY-NC 4.0; 25,331 images, 8 classes + empty
  UNK); their loader `datasets/isic/isic_attacked.py`, their split `do_train_val_test_split` (`default_rng(0)`, 80 / 10 / 10);
  timestamp in `p_artifact = 0.01` of MEL images (`np.random.seed(0)` draw, as their code); **biased test = their
  `evaluate_by_subset_attacked` (`p_artifact = 1.0`, all classes); clean test = no artifact.** Preflight before any score: image
  count 25,331; split sizes; test identity (image ids) saved; the share of MEL training images with the artifact (≈ 1 %); a
  contact sheet of 20 attacked images (timestamp rendered at a corner); checkpoint keys load without missing / unexpected keys.
  Any failure stops P12c before scoring. Speed engineering only: a cache of the exact output of their first
  `T.Resize((224, 224))` (PIL bilinear) per image, verified pixel-identical to their loader on 50 images before use.
- **Protocol (paper wins over code; where the paper is silent, the code at the commit):** RR-ClArC fine-tuning of each released
  Vanilla model for **10 epochs** (D.7) with **lr = the initial training lr / 10** (D.7 + Table 4, ISIC controlled): VGG-16
  5·10⁻⁴, ResNet-18 5·10⁻⁵, EfficientNet-B0 5·10⁻⁵; **λ from Table 7 (Pattern, ISIC controlled): VGG-16 10⁷, ResNet-18 10⁶,
  EfficientNet-B0 10⁹** (no grid is run); CAV = `signal` (pattern-CAV, Eq. 3), `cavs_max`, `cav_scope` = MEL, criterion
  `all_logits_random`, `l2_mean`, layers up to the CAV layer frozen (their `Freeze`); correction data = the training split with
  `p_artifact = 0.01`; checkpoint after the last epoch; their evaluation code; accuracy over the 8 classes (their `compute_metrics`).
  **Unstated in the paper (values from the code base, A64 rule; none tuned):** (1) the CAV layer, "one of the last three Conv layers"
  → the last Conv layer: VGG-16 `features.28`, ResNet-18 and EfficientNet-B0 `last_conv` (the code's layer lists; the layer P7 used);
  (2) the correction optimizer → the code's `configs_by_model_name`: SGD (VGG-16, ResNet-18), Adam (EfficientNet-B0); (3) batch
  size → 12 (`config_files/local_config.yaml`). Recorded code ≠ paper: training generator `p_artifact 0.0` / 150 epochs vs 1 % /
  300 (not used: released checkpoints); correction lr ResNet-18 5·10⁻⁴ and EfficientNet-B0 10⁻⁴ in the code (paper wins); λ grid
  {10⁵} in the generator (Table 7 wins). No mixed precision is added. Logging: wandb disabled; per-image test logits written.
- **Runs:** the paper reports one corrected model per cell. **5 correction runs per architecture**: run 1 = seed 0 (the value their
  `start_model_correction.py` fixes), runs 2–5 = seeds 1–4 (only that line changes; it sets the data order, the random logit
  weights of `all_logits_random` and the augmentation draws). The gate uses the 5-run mean; run 1 is also reported alone. Order:
  EfficientNet-B0, ResNet-18, VGG-16; within an architecture, seeds 0 → 4.
- **Futility (A59):** if run 1 of an architecture has biased accuracy more than 0.25 below its published value (< 0.47 / 0.41 /
  0.44 for EfficientNet-B0 / ResNet-18 / VGG-16), that architecture is "failed by futility after 1 run" and its runs 2–5 are skipped.
- **Unit tests and toy check (before any correction run; `tests/test_p12c_pattern_cav.py`):** (i) their `signal` CAV equals Eq. 3
  (covariance of activations with the concept label over the label variance, then normalised) on random data; (ii) toy check with a
  known answer (App. B.3): for a binary concept label the pattern-CAV is parallel to the difference of class means (cosine > 0.999),
  and on a 2-D example with a distractor direction it recovers the planted concept direction while an SVM filter-CAV does not;
  (iii) our 224-px cache equals their loader's tensors on 50 images (clean and attacked); (iv) the biased test set inserts the
  artifact into every test image and the clean one into none.
- **Lesion ROI (arms b, c, d, arm a's input, "ROI masking alone"; A39 recipe, label-independent of the diagnosis):** HAM10000 manual
  mask (Harvard Dataverse, CC BY-NC) → ISIC 2018 Task 1 manual mask → our lesion U-Net (`scripts/data/train_lesion_unet.py`,
  unchanged, trained on ISIC 2019 training-split images that have a manual mask; no test image used) for every other image; masks
  resized (nearest) to 224 px; outside = mean colour. Reported: ROI source counts; mask area by class; **the share of timestamp
  pixels inside the lesion ROI on the biased test set** (finding, not a gate). The artifact is drawn on the 224-px image, so every
  arm sees the 224-px attacked image (upsampled to 518 px for DINOv2).
- **Arms (artifact flag = timestamp inserted yes / no, training split only; RR-ClArC uses the same flags → arms a, b, d are the
  information-matched comparison, A45; arm c reported):** a = mask_cmc on each released **Vanilla** network's penultimate global-
  average-pooled features of lesion-masked attacked images (their transform: Resize 224 bicubic, Normalize 0.5); b = DINOv2 ViT-B/14
  @ 518 on the lesion-masked images + mask_cmc; c = U-MtE (label-free); d = EfficientNet-B0 trained on lesion-masked 224-px images
  (A20 recipe: Adam 1e-4, batch 64, ≤ 50 epochs, early stopping patience 5 on the validation selection metric, seed 1234; their
  ISIC augmentation) + mask_cmc on the A21 grid; plus ERM (DINOv2 on unmasked images + logistic head) and "ROI masking alone"
  (DINOv2 on lesion-masked images + logistic head). Only MEL has images with and without the artifact, so mask_cmc has one δ (the
  two modes coincide). Heads: class-balanced multinomial logistic regression, C ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 1, 10} (A21/A28).
  **Selection (every head and arm d's stopping) = mean of the clean and biased validation accuracies** (the A28 / P2 rule); first
  maximum; edge choices reported. Each test set scored once per arm.
- **Comparison:** primary metric = biased-test accuracy (8 classes). Arms a (per architecture), b and d vs **our** RR-ClArC (pattern)
  of each architecture, on identical test images; crossed run × image bootstrap (`wtss.replication_stats.paired_bootstrap`,
  `accuracy`, 10,000 replicates; RR-ClArC's 5 runs as clusters, each deterministic arm paired with every run). **Holm over 9**
  (arms a, b, d × 3 architectures). **"Beaten"** = Holm-adjusted 95 % CI of the biased-accuracy difference above 0 **and** the arm's
  clean-test accuracy not more than 0.01 below the competitor's 5-run mean (the paper's other accuracy; the P7 / A28 margin).
  Architecture whose gate fails → its comparisons second-tier (descriptive), same table. Vanilla reported beside.
- **Wording (A64, code released):** gate passed → "reproduced (their code and released models)"; failed with the benchmark check
  passed → "our run did not reach the published value".
- **Budget:** the remainder of US$8 for P12b + P12c (A65); spend clock from 15:17:04 UTC 2026-12-03 at US$0.221/h (conservative;
  billed US$0.105/h) plus bandwidth (≈ US$0.053/GB). Before each correction run and before the arms: if spend + projected cost of
  the remaining registered work would exceed US$8, the lowest-priority remaining work is not started (priority: benchmark checks →
  EfficientNet-B0 runs → ResNet-18 → VGG-16 → arms b, a, d, c, ERM, ROI-only) and the gap is reported (a gate on < 5 runs = partial,
  no verdict). Implementation and checks ≤ 8 h of machine time.

**A63-P12c withdrawn by the author before any P12c number (2026-12-03 ~16:20 UTC by machine 4's clock; author's decision).**
Reason (author): P12c duplicates P7's benchmark, models, procedure and arms (same code lineage, ISIC 2019 with a synthetic artifact in
MEL, the released Vanilla models + RR-ClArC with the `signal` = pattern-CAV, the same arms); it adds no new test of the thesis. State
at withdrawal: the registration (A63-P12c) had been pushed; the ISIC 2019 download had been started but had fetched **no file** (both
data folders empty); no checkpoint downloaded, no environment built, no run, no score. A63-P12c is withdrawn, not changed. No further
P12 target is searched (author's instruction).

**A66 (2026-12-03; P12d: papers WITHOUT released training code only, under the A65 loosening; no near-duplicates; author's
decision; recorded after A63-P12c was withdrawn and before any P12d search, registration, download, run or score).** No P12d
number exists. **Disclosure:** the search is restricted to re-implementation targets after the code-released candidates found so
far duplicated earlier targets (A63-P12 = Bissoto 2022 benchmark; A63-P12c = P7's benchmark, models and procedure).
- **Eligible:** A64 + A65 with all three A65 steps applied at once (seeds / SD not required; 2024 or later; any peer-reviewed
  journal or main-track conference, no workshops, no preprints), **no released training code for the targeted table** (a released
  model definition or partial code may be used), **non-X-ray** (never loosened), an artifact / acquisition shortcut (not
  demographic), a TABLE number, open data fitting the machine's disk, and **at most 3 unstated details** (A64; never loosened).
- **No near-duplicates:** a paper is excluded if its target re-uses an earlier target's benchmark AND method family (P1-P11, the
  withdrawn A63-P12 and A63-P12c), because it would not test anything new.
- **Ranking:** A63 scorecard; within equal relevance, a strong venue (A64 list) and fewer unstated details rank higher; methods
  using information our arms cannot use rank lower (A65).
- **Everything else as A63 / A64:** registration "A63-P12d" pushed before any download, build, run or score, listing every
  unstated detail and the A64 rule that fixed it; unit tests and a toy check; the paper's baseline row as the benchmark check;
  A64 wording ("reproduced from the paper (our re-implementation)" / "our re-implementation did not reach the published value");
  gate 0.05 (also 0.03); futility (A59); information-matched arms; label-independent ROI; crossed bootstrap; Holm; "beaten";
  "no eligible target" is a valid outcome.
- **Budget:** US$8 for P12d (search, implementation, checks, runs, idle). Screening <= 3 h; implementation and checks <= 8 h.

**A67 (2026-12-03; P12e: exploratory tier for re-implementation targets with up to 6 unstated details; author's decision;
recorded AFTER the P12d screen reported no eligible target (A66) and BEFORE any P12e registration, download, run or score).**
No P12-series number exists. **Disclosure:** this tier was added after the A66 screen came back empty; everything it yields is
labelled EXPLORATORY in every table and sentence.
- **Eligible:** exactly A66 (no released training code for the targeted table; 2024 or later; any peer-reviewed journal or
  main-track conference; non-X-ray; artifact / acquisition shortcut; a TABLE number; open data that fit the disk; no
  near-duplicates), except that **up to 6 unstated details** are allowed. Each must be fixable before any run by the A64 rule
  (the default of the code base the paper says it builds on, else the most common default; never by trying values). A detail
  with no such default (e.g. an unlisted LLM-chosen concept list, hand-edited images, an unreleased split that cannot be rebuilt)
  makes the paper ineligible whatever the count.
- **Ranking:** fewest unstated details first; then the A63 scorecard; strong venue (A64 list) breaks ties; methods using
  information our arms cannot use rank lower (A65).
- **Status: exploratory, descriptive only.** The gate is computed and reported (0.05, also 0.03) with the A64 benchmark check and
  unit tests, but no outcome is a verdict: the wording is "our exploratory re-implementation (N unstated details) reached / did not
  reach the published value"; the comparison of arms a-d is descriptive, no Holm verdict, and the word "beaten" is never used.
  The number of unstated details and the value fixed for each are stated with every P12e result.
- **Everything else as A63 / A64 / A66:** registration "A63-P12e" listing every unstated detail and the rule that fixed it, pushed
  before any download, build, run or score; futility (A59); information-matched arms; label-independent ROI; crossed bootstrap;
  "no eligible target" is a valid outcome.
- **Budget:** what is left of the A66 US$8 (screening ≤ 1 h: re-rank the existing P12d screen first, new search only if nothing
  qualifies; implementation and checks ≤ 8 h).

**A68 (2026-12-03; P13: calibrated re-implementation of one 2024-2026 ISIC method; author's decision; recorded after the P12
series found no eligible target and before any P13 registration, download, run or score).** No P13 number exists. **Disclosure:**
this protocol was adopted after five screens found no target reproducible as published; its results are labelled "calibrated
re-implementation" everywhere.
- **Eligible:** a shortcut / artifact mitigation method (not demographic) published 2024-2026 at a strong venue (A64 list),
  evaluated on ISIC data (any ISIC challenge year, HAM10000, Bissoto annotations / trap sets) with a TABLE number for the method
  and for a baseline (ERM or equivalent); open data. Released code is not required. Excluded: near-duplicates (A66); papers whose
  test set cannot be constructed (hand-edited images, unreleased and unrebuildable splits) or whose method needs an input that
  cannot be specified (e.g. an unlisted LLM-chosen concept list). Preferred first: APDG (MICCAI 2026), if its data are usable.
- **Calibration (the only place a free choice may be adjusted):** the training data are split (seed 0, stratified, 15 %) into
  train' and a **calibration set** built exactly as the paper builds its test set. Only details the paper does not state may be
  adjusted, and only on train' + calibration set, toward the published method number on the calibration set (the published
  baseline row is matched first with the same pipeline). Every configuration tried is logged (settings, calibration score) and
  reported; **at most 20 configurations**; the one closest to the published number is frozen. The real test set is never used
  during calibration.
- **Final evaluation:** the frozen method (5 seeds unless the paper states otherwise) and our arms are each scored **once** on the
  real test set. Reported: distance from the published value (0.05, also 0.03; no verdict needed). If calibration never got within
  0.05 of the published number on the calibration set: "not reached even with calibration (20 configurations)"; the comparison is
  then descriptive.
- **Comparison (calibration reached the target):** formal, as A63 (information-matched arms a, b, d or c by label use; crossed
  bootstrap; Holm; "beaten" = Holm-adjusted CI above 0 and the paper's secondary metric not worse). Our arms are never tuned on the
  calibration or test set; their recipes are fixed (A20, A21, A39) with validation selection only. The competitor's calibration
  can only favour the competitor, so a win is conservative; this is stated with the result.
- **Registration "A63-P13"** before any download, build, run or score: paper, target table / row / numbers, every stated setting,
  every unstated detail with its calibration range, the calibration-set construction, seeds, arms, ROI (A51 rule), comparison.
- **Budget:** US$15 (search ≤ 2 h, implementation ≤ 10 h, calibration ≤ 20 configurations). Needs ≥ 100 GB disk.

**A69 (2026-12-03; P9c and P6c: calibrated paper-version re-implementations of SilverLining (WACV 2026) and PLDG (IEEE TMI 2025),
A68 protocol; author's decision; recorded before any P9c / P6c registration, build, calibration run or score).**
**Seen before this amendment:** every registered P9 and P6b result (released code and paper-settings runs not reproduced; our arms'
test scores on the same test sets). **Disclosure, stated with every result:** decided after both methods failed to reproduce from
their released code and after our arms' scores on these test sets were known. Our arms are NOT re-run or re-tuned: their committed
registered test scores are used unchanged. The competitors' calibration can only move them toward their published values, so any
win is conservative; labelled "calibrated paper-version re-implementation" everywhere.
- **Re-implementation from the paper:** each method is written from its paper (equations, stated settings), the released code used
  only to settle details the paper leaves open (A64 rule); where paper and code differ, the paper's version is used (e.g. PLDG's
  A55 items (a) prompt per own pseudo-domain and (b) every image mixed; SilverLining's A52 paper-version cleaning and the paper's
  patch 14, K 1/256 spectral, β 0.95, 20 epochs). Unit tests against the equations and a toy check before any calibration run.
- **Calibration (A68):** only details neither the paper nor the code fixes, plus the A55 / A52 paper-code items listed in the
  registration, may be adjusted; on a calibration set never containing a test image; every configuration logged; the configuration
  closest to the published value is frozen before any test score. **SilverLining:** calibration set = counter-shortcut images
  rendered by the paper's protocol from training images (none of the test images), per setting; ≤ 20 configurations in total.
  **PLDG:** calibration set = images built like `test_bias_1_1` (opposite artifact-label correlation) from Bissoto split-2 data that
  are NOT in split 1's test set (checked by image id); ≤ 6 configurations (each run ≈ 4-10 GPU-h).
- **Final:** the frozen configuration, registered seeds (SilverLining 10-12; PLDG 0-4), each scored once on the registered test sets
  (P9: counter-shortcut half of `test_counter` per setting; P6b: `test_bias_1_1`, clean check `test_bias_0_1`). Gate distance
  (0.05, also 0.03). If calibration never came within 0.05 of the published value on the calibration set: "not reached even with a
  calibrated paper-version re-implementation (N configurations)" and the comparison stays descriptive.
- **Comparison (calibration reached the target):** formal, with the registered arms' committed scores and the original
  registered rules (P9: A47 / A57, Holm as A47, per setting; P6b: A44 / A53, Holm over 4, arm c information-matched); "beaten" as
  registered there.
- **Order and budget:** SilverLining first (US$10 cap; patch 14 fits a 16-24 GB GPU), then PLDG (US$15 cap; it starts only if the
  SilverLining part is pushed). Registrations "A63-P9c" and "A63-P6c" pushed before any build, calibration run or score.

**A63-P9c (2026-12-03 ~19:50 UTC by the P9c/P6c machine's clock; P9c = SilverLining (WACV 2026), calibrated paper-version
re-implementation under A69 / A68; registered BEFORE any P9c download, environment build, calibration run or score).** Seen before
this registration: every registered P9 result (`docs/REPLICATION_RESULTS.md` P9; `results/replication/silverlining/`), the paper
(CVF open access WACV 2026 pp. 1294–1303) and its 3-page supplement (read in full), the released code @ `785feb6` (read, not run on
this machine). No P9c number exists. **Label everywhere: "calibrated paper-version re-implementation".** **Disclosure (A69), stated
with every P9c result:** decided after SilverLining failed to reproduce from its released code (all three configurations, every
setting) and after our arms' test scores on these test sets were known; our arms are not re-run or re-tuned (their committed
per-image scores are used unchanged); calibration can only move SilverLining toward its published values, so any win is conservative.
- **Target (Table 1, Pneumonia, "Counter-Shortcut AUC", mean ± SD over 3 runs; the setting's own variant, as A47):**
  pnu_spatial — SLVR (Spatial) **0.93** ± .00; pnu_spectral — SLVR (Spectral) **0.97** ± .00; pnu_both — SLVR (Both) **0.94** ± .01.
  Baseline row (benchmark check, matched first with the same pipeline, A68): ERM 0.02 / 0.70 / 0.02. Only the setting's own
  variant is re-implemented and run (the other two variants per setting are not run; they carry no gate under A47).
- **Benchmark (unchanged, A47 / A49):** PneumoniaMNIST 224 px (`pneumoniamnist_224.npz`, MD5 d6a3c71de1b945ea11211b03746c1fe1),
  rendered exactly as the released `dataloaders/pnu_dataset.py` (white "R" top-left for class 0 / "L" top-right for class 1,
  DejaVuSans, size = side // 10, padding side // 10; brightness × 1.1 / × 0.9 clipped; `both` = letter then brightness; training: 95 %
  shortcut per class, bias labels permuted with seed 42; validation: 50 % same-class shortcut / 50 % clean; counter test: 50 %
  opposite-class shortcut / 50 % clean), RGB, ImageNet mean / SD normalisation, no augmentation. Our renderer is unit-tested to be
  pixel-identical to their loader before any run.
- **The method as written (fixed; page / equation):** (1) **Spatial debiaser** (p. 3, Eqs. 1–5): the image is cut into N patches
  of 14 × 14 (Supp. Table 4: patch 14 at 224 px → N = 256); h_i = φ(p_i), φ = ResNet-18 (p. 3); a = (hW^Q)(hW^K)^T / √d_k,
  α_s = softmax(a) (row-wise), o = α_s(hW^V), z = (1/N) Σ o_i — **one attention operation, as the equations state** (no position
  embedding, no extra layers, heads, MLP or normalisation: the released 3-layer, 4-head block with position embedding is a code
  difference and is not used; paper wins); z → linear layer → cross-entropy with the image's class label (p. 3). W^Q, W^K, W^V are
  bias-free linear maps (the equations), d_k = 512 (φ's width; the code's attention width). (2) **Eq. 6:** per class y, the
  attention weights α_s(x) are averaged over the images D_y of class y and the top-k patches taken (k = int(K · N), the code's
  rounding; K spatial = 1/128 → k = 2; Supp. Table 4). (3) **Eq. 13:** P_union = ∪_y P_k^y. (4) **Spatial correction (p. 4):** the
  P_union patches are masked **identically on every training, validation and test image, regardless of class; no bias label of a
  validation or test image is read** (A52 paper-version cleaning; paper wins). (5) **Spectral debiaser** (Eqs. 7–12): F(x) = 2-D
  FFT (shifted, as the code), M = |F|, h_f = **log M** (the paper's Eq. 9; the code's log1p is a code difference, not used; a floor
  of 1e-8 guards log 0), patched with patch 14 and passed through the same attention classifier; Eq. 6 / 13 on its attention give
  the spectral union (K spectral = 1/256 → k = 1). (6) **Eq. 14:** on every image, the magnitude patches in the spectral P_union are
  blended x'_i = β x_i + (1 − β) x_r^i with **β = 0.95** (Supp. B.1), phase unchanged, back to the image (real part, as the code);
  x_r = a reference image "randomly sampled from the unbiased training samples (those without shortcuts) … from a different class"
  (Supp. B.3) — for training images exactly that. (7) **Both:** spectral correction, then the spatial debiaser trained on the
  spectrally corrected images and its spatial correction (the code's `slvr_spectral_then_spatial` order; the paper gives no
  order). (8) **Classifier** trained on the corrected images (p. 3, Fig. 1): ResNet-18 from scratch. **20 epochs** for every
  training stage (Supp. A; paper wins over the code's 15).
- **Code values for details the paper leaves open (fixed, never calibrated; A64 rule):** φ and the classifier = the code's
  ResNet-18 (`engine/networks.py` `FeatureExtractor`: 3 × 3 stride-1 stem, no max-pool, random init; classifier = linear on the
  512-d GAP feature); AdamW lr 1e-3, ReduceLROnPlateau (patience 5, × 0.1) on clean-validation AUROC, batch 64, early stop 15, mixed
  precision (autocast + GradScaler) exactly as the code; model selection of every network (both debiasers and the classifier) =
  the epoch with the best AUROC on the clean (shortcut-free) validation images (`base_classifier.py:172–175`); the debiaser's loss
  is computed on the shortcut-carrying training images only (`z6_silver_lining.py:38–40`); the per-patch score from the N × N
  attention matrix = its mean over query positions (the code's `get_top_k`); spatial mask fill = 0 in the normalised image (the
  code's `process_patches`); spectral blending acts on the magnitude spectrum with the image's own phase (the code); corrected
  images are written as the code writes them (min–max over each batch of 64 in loader order → uint8 → RGB → ImageNet normalisation
  on reading, `dl_utils.set_batch`, `normalize=False`); seed handling as the code (`utils.set_seed`).
- **Calibration knobs (A69: only details neither the paper nor the code fixes; ranges fixed now):** (C1) **D_y in Eq. 6:**
  {all training images of class y (the text "across all examples"); the shortcut-carrying training images of class y (Sec. 3.6:
  the attention analysis is focused on the shortcut-contaminated samples)} — the paper is ambiguous and the code has no class mean.
  (C2) **spectral reference for validation / test images** (their class is unknown, and reading their bias or class label would be
  test-time label use; the code instead blends only shortcut images using bias labels): {a random unbiased training image of either
  class, training images keeping B.3's different-class rule (the A52 choice); a random unbiased training image of either class for
  every image of every split (one rule for all splits)}. C2 applies to pnu_spectral and pnu_both only. No other detail is adjusted;
  the paper-code items fixed above (A52 cleaning, single attention, log M, patch 14, K 1/128 / 1/256, β 0.95, 20 epochs) are never
  calibrated. Not calibrated although open to question (listed for the author): the code's debiaser checkpoint rule (best
  clean-validation AUROC, which favours the debiaser least reliant on the shortcut) and the debiaser training length implied by
  Supp. Table 3 (2.92 min of "initial train" vs 13.54 min for 20 classifier epochs); both are fixed by the code / A69.
- **Calibration set (A68 / A69; no test image):** the 4,708 PneumoniaMNIST training images split stratified by class, seed 0, 15 %
  → **calibration pool 707 / train' 4,001**. train' is rendered with the training protocol (95 % shortcut); the calibration pool is
  rendered with the counter-test protocol of each setting (50 % opposite-class shortcut / 50 % clean, the code's bias-label rule
  applied to the pool). **Calibration score = AUROC on the counter-shortcut half of the calibration pool** (the A49 metric).
  Validation (selection) = the released 524-image validation split, rendered as the code (not a test image). The test split is never
  loaded by the calibration code (checked by a unit test: the calibration path has no test-split argument).
- **Calibration order (≤ 20 configurations in total; single seed 0 each; every configuration logged in
  `results/replication/silverlining_p9c/calibration_log.csv` with settings and score):** first the ERM benchmark check per setting
  (logged, not a configuration; no knob). Then per setting, in this order, stopping a setting at the first configuration within
  0.02 of its published value: pnu_spatial C1 ∈ {all, shortcut} (≤ 2); pnu_spectral (C1, C2) ∈ {(all, A52), (shortcut, A52), (all,
  one-rule), (shortcut, one-rule)} (≤ 4); pnu_both, the same four (≤ 4). ≤ 10 configurations are planned; the remaining ≤ 10 are
  used only to repeat the two closest configurations of a setting that is between 0.02 and 0.10 from its target with calibration
  seeds 1 and 2 (the mean over calibration seeds is then that configuration's score), never for a new knob value. **Freeze, per
  setting, the configuration closest to the published value**; recorded in STATUS with its calibration score before any test score.
  "Reached" = within 0.05 of the published value on the calibration set; otherwise "not reached even with a calibrated
  paper-version re-implementation (N configurations)" and that setting's comparison stays descriptive.
- **Final runs:** per setting, the frozen configuration trained on the full 4,708 training images (the registered P9 training data;
  validation as above), **seeds 10, 11, 12**, each scored **once** on that setting's `test_counter` (624 images; metric = AUROC on
  the counter-shortcut half, 312 images; clean half reported beside); per-image scores saved. ERM is not re-run (the committed P9
  ERM runs are the benchmark). **Futility (A59):** seed 10 more than 0.25 below the published value → seeds 11, 12 skipped.
- **Gate distance (no verdict needed, A68):** |3-seed mean − published| against 0.05 and 0.03, per setting.
- **Unit tests and toy check (before any calibration run; `tests/test_p9c_silverlining.py`):** renderer = their loader pixel for
  pixel (train / valid / test_counter, all three settings, sample of images); attention block = a direct numpy evaluation of Eqs.
  2–5; Eq. 6 / 13 class-mean top-k union = a manual computation on a synthetic attention array (both C1 options); spatial correction
  masks exactly the union patches on every image and nothing else, without reading a label; Eq. 14 changes only the union magnitude
  patches (β x + (1 − β) x_r there, phase kept) and the training reference has a different class; calibration pool ∩ train' = ∅,
  pool ∪ train' = the training split, the calibration path never opens the test split; per-class counts of the calibration
  rendering = the test protocol. **Toy check:** a synthetic two-class set where a bright square in one corner patch predicts the
  class in 95 % of training images and is reversed at test: the spatial union contains the square's patch and the classifier trained
  on corrected images has a higher counter-shortcut AUROC than one trained on raw images.
- **Comparison (A69: formal only for a setting whose calibration reached within 0.05; otherwise descriptive):** the committed
  per-image test scores of arms a, b, c, d (`results/replication/silverlining/arms/scores_<setting>.csv.gz`, template ROI, A51;
  unchanged, never re-run) vs the frozen P9c configuration's three seeds on the identical counter-shortcut-half images; crossed seed ×
  image bootstrap (`paired_bootstrap`, AUROC, 10,000), arm a paired seed by seed (its committed heads were fitted on the earlier
  target networks of the same seeds; used unchanged), arms b, c, d paired with every seed; **Holm over all formal arm × setting
  comparisons (A47)**; "beaten" = section 2 (higher mean, Holm-adjusted 95 % CI of the difference above 0). Arm c (U-MtE,
  label-free) is the information-matched comparison (SilverLining uses shortcut labels in training; a, b, d use them too). The
  per-image PSPNet-mask arms (A51 secondary) are reported descriptively beside.
- **Not done:** no other variant, setting, dataset, seed or knob; no location variant (A47's location test stays as registered);
  no re-run of ERM or of any arm.
- **Machine and budget:** RTX 4090 24 GB, 176 GB disk (vast.ai, US$0.492/h; storage included in that rate; bandwidth
  US$0.0039/GB). **US$10 cap for P9c**, spend clock from instance start 19:18:32 UTC 2026-12-03 (conservative: includes reading
  time). If the projected spend of the remaining planned runs would exceed the cap, calibration repeats are cut first, then final
  seeds 11–12 of the setting furthest from its target (reported), never a test re-score.

**A63-P9c addendum (2026-12-03 ~21:00 UTC; recorded after the registered toy check and BEFORE any calibration run, real-data
training or score).** The registered toy check (`tests/test_p9c_silverlining.py::test_toy_check`) shows that the as-written single
attention (Eqs. 2–5: no normalisation, no position embedding) gives the shortcut-marked patches the LOWEST attention (≈ 0.003 vs
uniform 0.066), so Eq. 6 cannot find them (union [10, 12], not the mark patches [0, 3]); unit tests confirm the equations are
implemented exactly. The released attention block (3 pre-LN layers × 4 heads, MLP ratio 1, learned position embedding; unit-tested
identical to `networks_bias.BiasLearner`) localises them exactly (union [0, 3]; counter AUROC 0.00 raw → 0.99 corrected). The
toy design was also corrected before this result: (i) a weaker real signal (disk +0.03; at +0.12 no debiaser used the mark), and
(ii) different marks per class (square / "L", as "R" / "L"), because a model without position embedding cannot tell identical
marks at different corners apart. **Change:** the debiaser block becomes a listed paper-code item **C3 ∈ {Eqs. 2–5 as written;
the released block}** (it can only favour SilverLining; disclosed with every P9c result). Cap unchanged (≤ 20 configurations). Order
per setting, stopping at the first within 0.02: (paper, all, A52), (code, all, A52), (code, shortcut, A52), (paper, shortcut,
A52); for pnu_spectral and pnu_both then the same four with C2 = one-rule (spatial ≤ 4, spectral ≤ 8, both ≤ 8). The calibration-
seed repeats of the original plan are dropped (the cap is used by the grid).

**A63-P9c author's addendum 2 (2026-12-03 ~20:25 UTC; author's decision; recorded BEFORE any calibration run, real-data score or
test score).** Two calibration knobs are added within the same cap of 20 configurations. Reason (author): the paper does not
state C4, and C5 is a paper-code difference where A69 lets the paper's version be tried; both can only favour SilverLining.
Disclosed with every P9c result.
- **C4 — debiaser checkpoint selection** ∈ {code rule: best clean-validation AUROC; last epoch; lowest clean-validation AUROC (the
  debiaser that relies most on the shortcut)}. Applies to every debiaser of the run (both stages in pnu_both). The classifier keeps
  the code rule (best clean-validation AUROC).
- **C5 — debiaser training length** ∈ {code value: 15 epochs (`train.py` `--num_epochs 15`); short phase E_short = **3 epochs**}.
  The registered 20 epochs (Supp. A) stay for the classifier. **Derivation of E_short:** Supp. Table 3 (same GPU, same data for both
  phases): "Initial Train" (debiaser) 2.92 min; "Final Train" (classifier, 20 epochs) 13.54 min → 0.677 min per classifier epoch.
  Measured on this machine before any calibration run (train' of pnu_spatial, batch 64, autocast, epoch incl. the validation pass;
  no calibration or test image scored): classifier 13.9–14.7 s / epoch, debiaser 19.2 s (released block) / 18.4 s (as-written
  block) → debiaser / classifier epoch ratio r ≈ 1.38 (1.32). Debiaser epoch on their GPU ≈ 0.677 × 1.38 = 0.93 min → 2.92 / 0.93 =
  3.1 epochs (3.3 with r = 1.32) → **E_short = 3**. Caveat: the table's PneumoniaMNIST "10,000 images" and any validation overhead
  cancel in the ratio only if both phases used the same data and validation; stated as an assumption. Interpretation recorded: the
  author's "code value" is read literally as the code's 15 epochs (replacing the registered 20 for the debiaser only).
- **Fixed search order (≤ 20 configurations in total; one calibration seed (0) each; greedy one knob at a time; a setting stops
  at its first configuration within 0.02 of its target; "best so far" = the setting's configuration closest to its target so far).**
  Notation (C3 block, C1 D_y, C2 reference, C4 selection, C5 length).
  - pnu_spatial (≤ 6; C2 n/a): 1 (code, all, –, best, 15); 2 (code, all, –, lowest, 15); 3 (code, all, –, last, 15); 4 (code, all,
    –, C4*, 3) with C4* = the best-so-far C4; 5 = best so far with D_y = shortcut; 6 = best so far with block = paper.
  - pnu_spectral (≤ 7): 1–4 as pnu_spatial with C2 = A52; 5 = best so far with D_y = shortcut; 6 = best so far with C2 = one-rule;
    7 = best so far with block = paper.
  - pnu_both (≤ 7): as pnu_spectral.
  This replaces the addendum-1 order (the released block first, following the toy check). The freeze rule (closest per setting),
  "reached" (within 0.05), final runs, futility, gate and comparison are unchanged.

**A63-P6c (2026-12-03 ~20:50 UTC by the P9c/P6c machine's clock; P6c = PLDG (IEEE TMI 2025), calibrated paper-version
re-implementation under A69 / A68; registered BEFORE any P6c download, environment build, calibration run or score; author's
decision of 2026-12-03 (STATUS): CPU-side preparation may overlap the P9c GPU runs, no P6c GPU run before P9c is pushed).** Seen
before this registration: every registered P6 / P6b result (`docs/REPLICATION_RESULTS.md` P6, P6b; `results/replication/pldg/`,
including the gap investigation, diagnostics, A58), the PLDG paper (arXiv 2401.03002 v1, Sec. III and IV-A / IV-E) and the code
@ `1dd9999` as described in `third_party/pldg/SOURCE.md` (not run on this machine). No P6c number exists. **Label everywhere:
"calibrated paper-version re-implementation".** **Disclosure (A69), stated with every P6c result:** decided after PLDG failed to
reproduce from its released code (A56; bias-1 mean 0.595 vs 0.714) and after our arms' scores on `test_bias_1_1` were known; the
arms are not re-run or re-tuned (committed per-image scores); calibration can only move PLDG toward its published value.
- **Target (as A44):** PLDG Fig. 8, bias 1: **0.714** (ERM 65.3 digitised + 6.13; ±≈0.005 digitisation). Only bias 1 (A69 names
  `test_bias_1_1`). Benchmark check: the committed P6 / P6b ERM (0.668 vs Fig. 8's 0.653) — not re-run.
- **Implementation route (A69 / A64: "the released code used only to settle details the paper leaves open"):** PLDG's method is
  large (ViT-B/16, prompt generator, adapter, Eq. 7 losses); the **released method code @ `1dd9999` is used for every detail the
  paper describes and the code implements as described** (P6b's port, `third_party/pldg/paths_port.patch`), and **every paper-code
  difference is changed to the paper** in a separate patch (`third_party/pldg/p6c_paper_version.patch`, scripts and tests in
  `scripts/replication/p6c_pldg/`), each change unit-tested against the paper's text / equation. Paper-version items (fixed):
  (P1, A55 (a)) **each domain prompt sees its own pseudo-domain's images** (Eq. 2–3: "each prompt P^m becomes a domain expert only
  responsible for the images from its own domain"): the prompt of a row is chosen from that row's own pseudo-domain, never by loader
  order; (P2, A55 (b)) **every image in the batch is mixed** with an image of a different pseudo-domain (p. 4: "a mixing operation is
  applied to every image in each batch … randomly selecting two images from different domains"): each image x_i^k is paired with a
  uniformly drawn image of another pseudo-domain of the same batch (drawn with replacement, so no image is mixed with itself), λ as
  the code (Beta as their `mixup` hparam); (P3) **one-time clustering at epoch 5** (p. 4 "one-time … in the early epochs"; p. 9 "we
  chose to cluster the CLS token from the layer 1 in epoch 5"), not the code's epochs 0 and 10; before epoch 5 training uses the
  code's initial assignment (the clustering pass at the start, which the released trainer needs to build its loader) — i.e. the
  epoch-0 clustering is kept only as the start-up assignment and the epoch-10 re-clustering is removed; (P4) CLS token of encoder
  block 1, K-means, 4 pseudo-domains (p. 4, Fig. 4b; = code). Everything else as P6b (A44 / A49 / A53 / A54): ViT-B/16 ImageNet,
  AdamW lr 5e-6 / lr_classifier 5e-5 / wd 1e-2 / wd_classifier 1e-2 / lr_prompt 1e-3 / lr_project 1e-4, batch 130, prompt length
  4, 100 epochs, patience 22 on `val_bias_1_1` ROC-AUC, best-validation checkpoint (`>=`), EPVT's training transform, fp32 without
  mixed precision or TF32 changes (A54), Bissoto split 1.
- **Calibration knobs (≤ 6 configurations; A69: details neither paper nor code fixes, plus listed paper-code items):**
  (C1) **prompt of a mixed image** — the paper says each prompt serves its own domain's images but not which prompt a mixed image
  x_mix = λx_i^k + (1 − λ)x_j^q receives (A55: ambiguous): {P^k of x_i (the λ-image's domain); the λ-mixture λP^k + (1 − λ)P^q};
  (C2) **"within each class" clustering** (p. 3; the code clusters all images together; how per-class clusters become the 4
  pseudo-domains is not stated): {one K-means over all images, K = 4 (code); K-means with K = 2 within each class (2 classes → 4
  pseudo-domains)}; (C3) **epoch unit / sampler** — a listed paper-code item (the paper does not define an epoch; the released
  trainer uses one pass over the pooled set, 95 steps at batch 130; the authors' trap-set trainer, recovered from their bytecode
  (A58), uses EPVT's unit int(min |artifact domain| / 26) = 13 steps with class-balanced sampling and a 105-epoch cap): {pooled
  (A44); trap-bytecode (A58 protocol)}. Not calibrated: every other setting.
- **Calibration set (A69; no test image of split 1):** Bissoto split 2's bias-1 test set `test_bias_1_2` (built like
  `test_bias_1_1`: the artifact–label correlation opposite to training), **minus every image in `test_bias_1_1` (checked by ISIC
  image id)**; from the remainder, a stratified (label × artifact-flag pattern) random subset of size min(remainder, 1,854 = 15 % of
  `train_bias_1_1`), seed 0. **Calibration runs** train on `train_bias_1_1` minus the calibration images and select on
  `val_bias_1_1` minus the calibration images (both by image id), so no calibration image is seen in training or selection; the
  final runs use split 1 unchanged. **Checks before any calibration run (reported):** (i) calibration ∩ `test_bias_1_1` = ∅ by id;
  (ii) the calibration set's artifact–label correlation (per flag, phi coefficient) has the sign of `test_bias_1_1`'s and the
  opposite sign of `train_bias_1_1`'s for every trap flag; if (ii) fails for any flag, the calibration set is not "built like
  `test_bias_1_1`" and P6c stops before any calibration run ("calibration set not constructible"; reported). **Calibration score =
  ROC-AUC on the calibration set** (one seed, 0).
- **Calibration order (fixed; greedy one knob at a time; stop at the first within 0.02 of 0.714; ≤ 6):** 1 (C1 own prompt, C2
  global, C3 pooled) = the plain paper version; 2 = best so far with C1 = mixture; 3 = best so far with C2 = per class; 4 = best so
  far with C3 = trap-bytecode; 5 = best so far with the knob changed in the step that came closest flipped back and the next-closest
  step's knob applied (i.e. the best two single changes combined); 6 = all three non-default values. A step that would repeat an
  earlier configuration is skipped (no re-run). **Freeze** the configuration closest to 0.714 on the calibration set; recorded in
  STATUS with its score before any test score. "Reached" = within 0.05.
- **Final runs:** the frozen configuration, split 1 unchanged, **seeds 0–4**, each best-validation checkpoint scored **once** on
  `test_bias_1_1` (6,181 images) and once on `test_bias_0_1` (clean check, reported, not gated); per-image scores saved.
  **Futility (A59):** seed 0 < 0.464 (0.25 below 0.714) → seeds 1–4 skipped.
- **Gate distance:** |5-seed mean − 0.714| against 0.05 and 0.03.
- **Comparison (A69: formal only if calibration reached within 0.05; else descriptive):** the committed P6b arm scores
  (`results/replication/pldg/scores_test.csv.gz`, bias 1: a = mask_cmc on P6b's PLDG networks, seeds 0–4; b, c, d = the committed
  P6 scores), unchanged, vs P6c's 5 seeds on identical images; crossed seed × image bootstrap (`paired_bootstrap`, AUROC, 10,000),
  arm a paired seed by seed, b, c, d with every seed; **Holm over 4 (A53)**; "beaten" = section 2; **arm c (U-MtE, label-free) is
  the information-matched comparison (A45)**; a, b, d use artifact labels. The A50 published-value comparison stays beside.
- **Unit tests (before any calibration run; `tests/test_p6c_pldg.py`):** P1 every row's prompt index = its own pseudo-domain (C1 =
  own) or the λ-mixture of the two images' prompts (C1 = mixture); P2 every image is mixed with an image of a different pseudo-domain
  (0 self-pairs, 0 same-domain pairs) and the mixup labels follow the pairs; P3 clustering runs exactly once after start-up, at
  epoch 5 in the configured unit; C2 per-class clustering gives 2 clusters per class and 4 pseudo-domains in total; C3 epoch length
  (95 / 13 steps) and class-balanced sampling (empirical class ratio ≈ 0.5 over 2,000 draws); calibration-set checks (i) and (ii);
  the port + patch leave the EPVT-shared components unchanged (transform outputs equal on fixed images). No toy check is registered
  for PLDG (it has no localisation step whose answer a toy could fix); the unit tests stand for it.
- **Not done:** bias 0.9, other splits, OOD datasets; no re-run of ERM, EPVT or any arm; no other knob.
- **Budget: US$15** (A69), spend clock from the moment P9c is pushed (P6c CPU-side preparation before that is counted in P9c's
  clock, conservatively). Step time is measured on this machine (RTX 4090) before the first calibration run; projection in STATUS.
  If the projected cost of the remaining planned runs would exceed the cap: calibration configurations are cut first (the order
  above is kept, later steps dropped; reported as "skipped (budget)"), never the five final seeds or the single scoring of each; if
  even 1 calibration configuration + 5 final seeds cannot fit, P6c stops before any final run and reports why.

**A63-P9c / A63-P6c author's addendum 3 (2026-12-03 ~21:20 UTC; author's decision "don't spend too much time on dead-end
roads"; recorded after P9c pnu_spatial calibration configurations 1–5 were seen (0.131, 0.003, 0.0003, 0.058, 0.131 vs 0.93) and
before any pnu_spectral / pnu_both calibration run, any P6c run and any test score).** **Calibration futility** (only removes runs):
P9c — a setting stops calibrating after 3 configurations if every one is more than 0.25 below its target (the A59 threshold);
P6c — calibration stops after 2 configurations if both are below 0.464. The freeze (closest configuration), the final seeds with
A59 futility after the first seed, the gate distance and the comparison rules are unchanged. Stopped settings are reported as "not
reached even with calibration (N configurations; stopped by calibration futility)".

**A63-P9c / A63-P6c author's addendum 4 (2026-12-03 ~22:00 UTC; author's decision "start the second paper now as there is no
hope"; recorded after P9c calibration configurations 1–10 were seen and before any P9c test score and any P6c run).**
- **P9c calibration stopped after 10 configurations** (pnu_spatial 6: best 0.131 vs 0.93; pnu_spectral 4: 0.772 / 0.679 / 0.710 /
  0.664 vs 0.97; pnu_both 0). Frozen (closest per setting): pnu_spatial configuration 1 (released block, D_y all, best clean-val, 15
  epochs; 0.131), pnu_spectral configuration 7 (same, C2 = A52; 0.772); **pnu_both: uncalibrated** — configuration 1 of the
  registered order (released block, all, A52, best, 15), labelled "uncalibrated (calibration stopped by the author)". No setting
  reached within 0.05: every P9c comparison is descriptive ("not reached even with a calibrated paper-version re-implementation (N
  configurations; stopped by the author)").
- **Order changed:** P6c starts on the GPU now (spend clock from 22:00:19 UTC); the **P9c final seeds (10–12, A59
  futility), gate distance and descriptive comparison run after P6c** (within the P9c budget), before the final report. Everything
  else in A63-P9c / A63-P6c is unchanged.

**A63-P6c addendum 5 — EXPLORATORY test-curve check (2026-12-04 ~10:00 UTC; author's decision; recorded after every P6c result and
before this run).** Question: did a PLDG epoch ever reach the published 0.714 on `test_bias_1_1` (which would make test-informed
epoch selection or reporting a plausible cause of the gap)? **One run:** the frozen P6c configuration, seed 0, split 1, trained exactly
as final seed 0, with `test_bias_1_1` additionally scored after every epoch's validation by a sequential loader with its own random
generator (so the training trajectory is not perturbed). **Descriptive only:** never used for selection, never replaces or adds to the
registered P6c result (0.593, fail), no verdict. Reported: the per-epoch test curve, its maximum and that epoch, and the selected
(best-validation) epoch's test AUROC vs final seed 0's 0.6071 (a neutrality check). Reading fixed now: a maximum ≥ 0.70 → "an epoch
exists near the published value: test-informed selection is plausible"; a maximum < 0.66 → "no epoch comes close: points to unreleased
code / settings"; in between → inconclusive. Also: **P9c pnu_both final runs stopped by the author before any test score** (dead end;
seed 10 was mid-training, unscored).

**A70 (2026-12-10; P11-v7L: the final arm (v7L) against DCSM on the CheXpert drain benchmark, with DCSM's own frozen encoder;
author's decision; recorded before any P11-v7L download, feature, fit or score).** **Disclosure:** decided after DCSM's
reproduced result (A62) and our registered variants' scores on the same test sets were known; v7L's recipe was fixed on PanDerm
validation data (skin) and has never seen this benchmark. DCSM is **not re-run or re-reproduced**: its 10 committed final runs
(`results/replication/kina/scores/dcsm_final_run_{0..9}.csv.gz`, per-image logits) are the comparator.
- **Data:** exactly A62: CheXpert-v1.0-small (Kaggle mirror `ashery/chexpert`), the repository `csv_data/` splits (train 2,307,
  val 577; `balance_val=false`), pure 50 + 50 aligned / misaligned test sets rebuilt by their `dataset.py:192-218`. The 100 test
  paths must equal the paths in the committed DCSM score files; any mismatch stops the run before any fit.
- **Lung ROI:** the A62 template rebuilt exactly (mean torchxrayvision PSPNet lung mask over training images with Pneumothorax = 0
  and Drain = 0, > 0.5, dilated by 3 % of the side); its area fraction must equal the committed
  `results/replication/kina/lung_template_summary.json` (0.3896) within 0.005, else stop.
- **Arm (v7L recipe unchanged except the encoder, as the comparator-encoder follow-ups, `docs/V7L_ENCODER_FOLLOWUP.md`):** views =
  [template-masked full frame ‖ `armv7.ring_zoom` around the template's bounding box (unchanged code)]; encoder = DCSM's frozen
  MedImageInsight (the `lion-ai` clone and weights recorded in `third_party/kina_calibration/SOURCE.md`, same hashes), its image
  embedding as DCSM's `model.py` produces it; features averaged over the 8 flips / rotations (D4, unchanged); within-class LEACE
  (`armv4.leace`) of the `Drain` flag, training images only; class-balanced logistic regression, C on the A21 grid chosen on the
  validation split by the fairness score (A62's selection criterion for every head). Deterministic: one run.
- **Test:** scored once on the aligned and misaligned sets; per-image scores saved.
- **Comparison:** primary = misaligned AUROC; v7L paired with each of DCSM's 10 runs; crossed run × image bootstrap (10,000).
  **"Beaten"** (A62 rule) = 95 % CI of the misaligned-AUROC difference above 0 **and** v7L's fairness score not below DCSM's 0.824.
  One comparison (no Holm); also reported with Holm over A62's three registered comparisons plus this one. Aligned AUROC and the
  fairness score reported beside. Read with the 50-image test (A62).
- **Budget:** US$3 including download and idle time.

**A71 (2026-12-15; author's decision; v7L method paper, phase P1).** Registered before any P1 run in
`docs/PREREGISTRATION_V7L_P1.md`: matched controls for v7L (probe, balanced head, mask only, zoom only, two views, v7, global
LEACE, v7L with equal flags), five lesion-disjoint BCN20000 re-splits, validation without knowledge of the test shift (natural
validation fold; training-environment validation for the location test), lesion-level bootstrap, a matched CBDebug comparison and
natural vignetting strata, with decision rules for the paper fixed in advance. Earlier results and verdicts are unchanged; the
reversed-environment validation used in the earlier location tests (P16, P23, P26, P27 and the EPVT location test) is disclosed in
the BMC manuscript (2026-12-15).
- **A71 addendum (2026-12-15, before any P1 run):** Part 2 of `docs/PREREGISTRATION_V7L_P1.md` adds E5 (PAD-UFES-20
  location re-run with shift-blind validation), E6 (HAM10000 vs PanDerm's linear probe, first-time benchmark), E7 (DermLIP,
  ICCV 2025, first-time competitor), E8 (MONET label-free flags, exploratory) and E9 (annotation budget, mask quality,
  calibration and cost); budget for P1 raised to US$12.
- **A71 amendment (2026-12-15, P1 machine, before any P1 feature, fit or score; no P1 score seen):** P26's `masks224` and the
  shared lesion U-Net weights were never archived, so the U-Net is retrained with the unchanged `scripts/data/train_lesion_unet.py`
  (same recipe, data, held-out groups and seed) and `masks224` is rebuilt with P26's / P16's unchanged code (author's OK). R2–R7
  features and the E2 / E3 disc placements use these masks; details and the new held-out Dice in `results/v7l_p1/STATUS.md`.
- **A71 amendment (2026-12-15 17:50 UTC, P1 machine; author's decision; E0, E1, E4 scored, E2 / E3 not yet):** the order rule
  "Part 2 only after E0–E4 are pushed" is relaxed: Part 2 runs may proceed in parallel with the remaining Part 1 experiments. Nothing
  else changes; the E6 / E7 targets were recorded (`results/v7l_p1/targets.md`) before any E6 / E7 run.
- **A71 amendment 2 (2026-12-15, author's decision; no Part 2 score exists yet):** the order rule "Part 2 only after E0–E4 are
  pushed" is relaxed. Part 2 preparation (downloads, environments, masks, feature extraction, recording the E6 / E7 published
  targets in `targets.md`) and Part 2 runs may proceed in parallel with E2–E4. Unchanged: every arm, split, endpoint, validation
  rule and decision rule; E6 / E7 targets are recorded before their runs; E1–E4 keep GPU priority; the US\$12 cap applies to both
  parts, and if projected spend threatens the completion of E2–E4, Part 2 pauses. The decision table still uses E1 / E2 only.
- **A71 amendment (2026-12-15 18:35 UTC, P1 machine; author's suggestion; no E7 run or score exists):** E7 uses the HAM10000 /
  PAD-UFES-20 linear-probe splits of the same group's DermFM-Zero benchmark (Derm1M's archive returns 404); details, checksums and the
  evidence that they reproduce Derm1M Table 3 in `results/v7l_p1/STATUS.md`. Nothing else in E7 changes.

**A72 (2026-12-15; author's decision; no E6 / E7 score of our arms exists, checked at aecc108).** A new method, v8, is developed on
BCN20000 validation folds only and frozen before confirmation on HAM10000 (PanDerm's linear probe, Nature Medicine 2025) and on
DermLIP's HAM10000 / PAD-UFES-20 splits (ICCV 2025): `docs/PREREGISTRATION_V8.md`. The E6 / E7 scoring of our arms is held until v8
is frozen; competitors' gate runs may proceed. Cap for P1 + v8: US$20.
- **A72 amendment 1 (2026-12-15, author; v8 not frozen, no confirmation score):** v8L = frozen v8 + within-class LEACE always on,
  confirmed beside v8 (one Holm family); E5 PAD location added as a robustness confirmation for v8 / v8L; all other Part 2 work
  paused until the v8 / v8L confirmation is pushed (`docs/PREREGISTRATION_V8.md`, Amendment 1).
- **A72 amendment 2 (2026-12-15 ~22:00 UTC, P1 machine on the author's delegation; v8 not frozen, no confirmation score of v8 / v8L /
  v9 exists):** a fallback method v9 (LoRA fine-tuning of PanDerm-Large on v7's two views, 2-configuration development on BCN20000
  validation folds only) is registered in `docs/PREREGISTRATION_V9.md`; it is run whatever v8's outcome, after the v8 / v8L
  confirmation, on the same tests and comparators, with its own Holm family. Same US$20 cap. Nothing in v8 / v8L changes.
- **A72 amendment 3 (2026-12-16, author's request; no confirmation score of v8 / v8L / v9 / v10 exists or has been seen):** v10, a
  lesion-gated attentive probe (EP-style multi-query cross-attention; Psomas et al., ICLR 2026) on frozen PanDerm-Large patch tokens
  of v7's two views, 4-configuration development on BCN20000 validation folds only, is registered in `docs/PREREGISTRATION_V10.md`;
  run whatever the other arms' outcomes, same tests and comparators, own Holm family, same US$20 cap. No ensembling.
- **A72 amendment 4 (2026-12-16, author; no v10 output and no confirmation score of any arm exists or has been seen):** v10 is run
  only if v8 / v8L and v9 fail (fail = not "beaten" against every reproduced T1–T3 comparator); its design stays as registered
  (`docs/PREREGISTRATION_V10.md`, Amendment 1).
- **A72 amendment 5 (2026-12-16 11:20 UTC, author; scores seen at this point: v8 / v8L T1–T5 and location tests, v9 T1–T3 and T5):**
  v9 failed the A72 am. 4 criterion (T3 not beaten), so its remaining reported analyses are not run: v9 T4 (stopped during re-split
  rs2; no T4 score was computed or seen) and the v9 location tests (PAD E5, BCN E2). v10 starts immediately under A72 am. 4.
- **A72 amendment 6 (2026-12-16 ~12:00 UTC, author; seen at this point: v8 / v8L T1–T5 and location tests, v9 T1–T3 and T5; no v10
  confirmation score exists):** v11 (`docs/PREREGISTRATION_V11.md`), a per-task selected multi-encoder linear probe, is registered and
  run only if v10 fails the A72 am. 4 criterion. Its design was made after seeing that v8 / v8L and v9 failed at T3; disclosed with
  every v11 result. Feature extraction may start before v10's result; no v11 score before v10's T1–T3 verdict.
- **A72 amendment 7 (2026-12-16 ~12:40 UTC, author; nothing of this design has been coded, extracted or scored; no v10 confirmation
  score exists):** the design registered as v11 in A72 am. 6 is renamed **v12** (`docs/PREREGISTRATION_V12.md`, method unchanged) and
  runs only on the author's explicit go-ahead after v11's result. The name v11 goes to the author's design (whole-image DermLIP
  ViT-B/16 block + v8 local block, single fused head, mask-reliability and location-consistency variants), which per the author's
  instructions is registered only after a complete v10 T1–T3 result shows v10 failing; its code may be written and tested on
  synthetic data before that, with no registration, feature extraction, fit or score.
- **A72 amendment 8 (2026-12-16 ~13:00 UTC, author: "anything can be run in parallel go for it don't wait for anything to finish …
  having more than one solution is also good"; seen at this point: v8 / v8L T1–T5 and location, v9 T1–T3 and T5; no v10, v11 or v12
  score exists):** the conditions of A72 am. 4 (v10 after v8 / v9), am. 6 / 7 (v12 on go-ahead) and the author's v11 prompt (v11 only
  after a failed v10) are lifted. v10, v11 and v12 run now, in parallel, each frozen before its own confirmation scores and each with
  its own Holm family; every report lists all arms tried (v7L … v12) and gives the cross-version multiplicity context. v11 is still
  registered (`docs/PREREGISTRATION_V11.md`) before any v11 fit.
- **A72 amendment 9 (2026-12-16 ~13:45 UTC, author's design brief; seen: v8 / v8L T1–T5 + location, v9 T1–T3 + T5; no v10 / v11 / v12
  score):** v11 registered (`docs/PREREGISTRATION_V11.md`, sha256 prefix 7085f7ad4c65) before any v11 fit: whole-image DermLIP ViT-B/16 block +
  v8 local block, one fused L-BFGS softmax head (arm A primary; controls G, L, P+L, A-small, view ablations; B mask stability and
  C location consistency secondary). Runs in parallel with v10 / v12 (am. 8).
- **Correction (2026-12-16 11:35 UTC):** the clock times written in A72 amendments 6–9 ("~12:00", "~12:40", "~13:00", "~13:45") were
  estimates and are wrong; those four entries were made between 11:15 and 11:35 UTC (git commit times are authoritative). Their order
  and content are unchanged.
- **A72 amendment 10 (2026-12-16 14:45 UTC, author's v13 brief; the author accepted the DermFM-Zero access agreement on their own account):** v13
  registered in docs/PREREGISTRATION_V13.md before any DermFM-Zero fit or test output. Seen before registration: v8 / v8L, v9, v11
  test scores and the E7 gates. Not seen: any v10 or v12 test score. Primary: Holm over A's four T2 / T3 comparisons vs the reproduced
  DermLIP probes. Separate attribution family vs the DermFM-Zero-Open probe and tuned G+L. PAD patient-disjoint assessment,
  overlap sensitivity and T1 / T4 / T5 are secondary. Location runs only if the primary succeeds.
- **A72 amendment 11 (2026-12-16 15:46 UTC, author's v14 brief + prototype):** v14 registered in docs/PREREGISTRATION_V14.md before any v14 fit.
  Designed after v13 test results, including the base's own test accuracy (strongly adaptive; disclosed). Not seen: any v10 or v12
  test score. Primary: v14 vs the DermFM-Zero-Open probe on HAM and PAD (Holm over 2). The thesis rule vs both DermLIP probes is its
  own family (Holm over 4); attribution is vs G+L tuned. A validation screen gates test scoring.
- **A72 amendment 12 (2026-12-16 16:13 UTC, author's v15 brief + prototype; the author names v14 the current winner and asks to keep trying):**
  v15 registered in docs/PREREGISTRATION_V15.md before any v15 fit. Designed after v13 and v14 test results (adaptive; disclosed).
  The development pilot (PAD validation ≥ 279 / 344, a PAD training-only 3-fold check, HAM validation ≥ 465 / 500) gates any test use.
- **A72 amendment 13 (2026-12-16 16:37 UTC, author's v16 brief + prototype):** v16 registered in docs/PREREGISTRATION_V16.md before any v16 fit.
  The author's new success definition makes unseen-patient PAD performance required. v16 therefore runs its own patient-disjoint
  comparison after freezing; the held v13 / v14 grouped runs stay held. Joint Holm over every registered cell (3 evaluations × core
  roster + E7-only references). Adaptive (designed after v8–v15); disclosed.
- **A72 amendment 14 (2026-12-16 17:00 UTC, author):** v16 primary criterion = beat the published probes (Open, DermLIP ViT-B/16, PanDerm-B) on HAM
  T2, PAD T3 and PAD patient-disjoint. Holm over 9 cells. The 57-cell family is secondary. Recorded during v16 scoring, before any
  v16 test or held-out result was seen. Analysis-only change; no refit.
- **A72 amendment 15 (2026-12-16 17:01 UTC, author):** the same "beat the papers" rule (Open, DermLIP ViT-B/16, PanDerm-B × HAM T2, PAD T3, PAD
  patient-disjoint; Holm-9 per solution) applies to v16 and to every previous solution. Solutions without a patient-disjoint run
  cannot qualify. Recorded before any v16 result was seen.
- **A72 amendment 16 (2026-12-16 17:05 UTC, author clarification; supersedes am. 14–15):** v16 succeeds if it beats DermFM-Zero-Open on HAM T2
  and PAD T3 (Holm-2; v14 failed on PAD) while keeping v14's thesis-rule result (both DermLIP probes on HAM and PAD, Holm-4). Same
  rule per earlier solution. Patient-disjoint PAD is reported, not required. Before any v16 result was seen.
- **A72 amendment 17 (2026-12-16 18:37 UTC, author: "make the v17 solution based on science"):** v17 registered in docs/PREREGISTRATION_V17.md
  before any v17 test prediction. Multi-layer DermFM-Zero features averaged over 8 views, plus L. Developed on non-test rows only.
  Judged by the author's v16 Amendment 3 rule. Adaptive; disclosed.
- **A72 amendment 18 (2026-12-16 19:27 UTC, author go-ahead):** v19 (v17 image features + clinical metadata; labelled image + metadata vs image-only probes) registered in docs/PREREGISTRATION_V19.md before any v19 test prediction. Same v14 rule as v16 Amendment 3.
- **A72 amendment 19 (2026-12-16 19:31 UTC, author):** v18 (v17 + exemplar k-NN vote; image only) registered in docs/PREREGISTRATION_V18.md before any v18 test prediction. Same v14 rule.
- **A72 amendment 20 (2026-12-16 21:16 UTC, author: keep searching for better solutions):** v23 (mask-free image + clinical metadata; v19 without L) registered in docs/PREREGISTRATION_V23.md before any v23 test prediction. Same v14 rule.

**A73 (2026-12-16; author's go-ahead; before any run of this plan).** `docs/PREREGISTRATION_VF.md`: the v8–v23 results on HAM10000
T2 / PAD-UFES-20 T3 (and PAD patient-disjoint folds) are development results because those test sets were reused across versions;
Step 1 adds metadata-matched baselines (probe + metadata) and location tests for v19 / v23; Step 2 fixes the final method vF
(v23 + lesion block + within-class LEACE always on); Step 3 confirms vF once on untouched datasets from PanDerm's benchmark archive,
chosen by a rule fixed now, and is the only basis for a "beaten" claim. Cap since P1: US$25.
- **A73 amendment 1 (2026-12-16, author; no Step 3 dataset chosen or scored):** Step 3's primary claim is image only (vF-img vs the
  papers' image-only probes); vF (image + metadata) is secondary, only vs probe + metadata, in its own Holm family.
- **A73 note (2026-12-16 22:48 UTC; no Step 3 dataset scored, no Step 3 gate run; Step 1a seen, Step 1b not yet scored):** vF / vF-img frozen in results/final/frozen.json. Readings fixed with it: (i) v19's selection rule on Step 3 datasets = the archive's validation split, scored by the paper's headline metric (AUROC binary / W-F1 multi-class) in place of accuracy; (ii) rule (c) read as 'the dataset's own source needs no account or licence', per the P1 rule on mirrors, so DDI, Derm7pt and Dermnet are excluded and listed; (iii) qualifying datasets HIBA, MSKCC, PATCH16 (results/final/datasets.md); (iv) LEACE computed by v8dev.leace (equal to armv4.leace, max relative difference 5e-13).
- **A73 amendment 2 (2026-12-17, author; no Step 3 choice, gate or score exists):** Dermnet added to Step 3 through the author's own
  Kaggle access (PanDerm archive split; target W-F1 0.619; vF-img only; image-level bootstrap); the Step 3 Holm family is now four datasets.
- **A73 amendment 3 (2026-12-17, author; no Step 3 score, no vF-img score on these benchmarks):** vF-img is the paper's single model;
  after Step 3 it is scored once on every reproduced paper's own benchmark (PanDerm, DermLIP, DermFM-Zero-Open, CBDebug, EPVT, Pewton)
  against the published and the reproduced numbers, and on our location tests and new datasets; rows labelled confirmatory (untouched
  test set) or reported (used in development); no row dropped (`docs/PREREGISTRATION_VF.md`, Amendment 3).
- **A73 amendment 4 (2026-12-17, author; three Step 3 gates seen, no Step 3 test score of ours):** same-encoder control vF-img-PD
  (vF-img on PanDerm-L only) vs the PanDerm-L probe on the four Step 3 datasets, own Holm family; pretraining-source check for
  DermFM-Zero and PanDerm; vF-img rows labelled if DermFM-Zero may have seen a dataset (`docs/PREREGISTRATION_VF.md`, Amendment 4).
- **A73 amendment 5 (2026-12-17, author; no Step 3 test score of ours exists):** DermFM-Zero removed from method and comparisons
  (possible pretraining overlap with the test sources; no misconduct implied). The single model is vF-img-PD (PanDerm-L only); Step 3
  primary = vF-img-PD vs the PanDerm-L probe on four datasets; vF-img / vF not scored; Amendment 3 tables run for vF-img-PD; v13–v23
  stay as development history (`docs/PREREGISTRATION_VF.md`, Amendment 5).
- **A73 amendment 6 (2026-12-17, author; no vF-img-PD choice or score exists):** one Step 3 win rule = Bonferroni-adjusted paired-
  bootstrap interval above 0 (as coded; Holm p reported beside; labels corrected); patient-separated PAD folds for vF-img-PD (reported);
  location interaction from saved E2 scores (exploratory) (`docs/PREREGISTRATION_VF.md`, Amendment 6).
- **A73 amendment 7 (2026-12-17, author; no ablation output exists):** component ablation of vF-img-PD (A0–A6: probe, masking alone,
  layers, + lesion views, + LEACE, drop views, drop layers) on the location tests and the four Step 3 datasets, plus location
  interactions for masking alone and vF-img-PD; all rows reported, no verdict (`docs/PREREGISTRATION_VF.md`, Amendment 7).
- **A73 amendment 8 (2026-12-17, author):** A0 (PanDerm-L probe, their code) is created on the CBDebug E3 and HAM10000 location data so that
  amendment 7's contrasts and interactions can be computed there; competitor run only (`docs/PREREGISTRATION_VF.md`, Amendment 8).
- **A71 amendment 3 (2026-12-17, author; no E5–E9 output exists):** P1 Part 2 trimmed: E5 / E6 / E7 for the R-arms dropped; E8 (MONET
  label-free flags) and E9 (label budget, calibration, per-component cost) run on vF-img-PD, reported; mask-quality test dropped
  (`docs/PREREGISTRATION_V7L_P1.md`, amendment 2026-12-17).
- **A73 amendment 9 (2026-12-17, author; no variant output exists):** efficiency study of vF-img-PD without pruning the encoder: variants
  P1–P5 (fewer views, no lesion views; down to one PanDerm-L pass), cost and performance vs Full and the probe on Step 3 and the PAD / BCN
  location tests, recommended light variant by a rule fixed now; reported (`docs/PREREGISTRATION_VF.md`, Amendment 9).
- **A73 amendment 10 (2026-12-17, author):** CBDebug's location pipeline (P16 code unchanged, 15 runs per position) is rerun on this
  machine's rebuilt location data so the CBDebug location row and ablation compare identical images (`docs/PREREGISTRATION_VF.md`, Amendment 10).
- **A73 amendment 11 (2026-12-17, author):** CBDebug's texture concept bank is rebuilt from DISC's release (texture concepts, all
  images, 224 px); names must match P16's 53; CBDebug's original task must reproduce P16's 0.498 within 0.05 before the location rerun.
- **A73 amendment 12 (2026-12-17, author; none of these outputs exists):** difference-of-interactions interval (masking alone vs
  vF-img-PD), matched-settings erasure ablation, and noisy / predicted artifact labels for vF-img-PD on the PAD and BCN location tests;
  reported (`docs/PREREGISTRATION_VF.md`, Amendment 12).
- **A73 amendment 13 (2026-12-17, author; labelling only):** DermLIP's pretraining sources recorded; DermLIP rows on datasets in those
  sources labelled "encoder may have seen these images"; no row dropped (`docs/PREREGISTRATION_VF.md`, Amendment 13).
- **A73 amendment 14 (2026-12-17, author; exploratory, after DermLIP's new-dataset rows were seen):** vF-img-DL (the method on DermLIP
  PanDerm-B's encoder) vs the DermLIP PanDerm-B probe on HIBA and Dermnet (MSKCC in the supplement); no verdict (`docs/PREREGISTRATION_VF.md`, Amendment 14).
- **A73 amendment 15 (2026-12-17, author; defined after the PAD prior-correction audit was seen; no Derm7pt / DDI data scored):**
  vF-img-PD-LA (validation-chosen class-prior correction, same rule for all comparators); confirmation on Derm7pt and/or DDI vs the
  PanDerm-L probe (Family 1: vF-img-PD on the headline metric; Family 2: -LA on accuracy and balanced accuracy); PAD rows marked "*".
- **A73 amendment 16 (2026-12-17, author; bug correction after the HAM location rows were seen):** rebuild HAM10000 no-disc lesion features
  through the disc rows' exact path, rescore the affected HAM rows once (vF-img-PD table B; ablation A1 / A3 / A4 / A6); originals kept as
  "superseded"; same consistency check on the CBDebug location rerun before it is scored (`docs/PREREGISTRATION_VF.md`, Amendment 16).
- **A73 amendment 17 (2026-12-17, author):** extension studies A7 / PAD-B2 / A8 adopted; their protocol, committed under
  docs/extensions/a7_a8_pad/ before any real-data fit, is the registration of record; rows marked "*"; official model and verdicts unchanged.

**A74 (2026-12-21; author's go-ahead; before any location render, fit or score on either dataset).**
`docs/extensions/loc_confirm_20261222/PROTOCOL.md` (LOC-CONF-20261222-v1): the masked classifier's training-position × test-position
interaction, first seen on BCN20000 and PAD-UFES-20, tested as a fixed hypothesis on HIBA and MSKCC. Patient-separated 5-fold splits; k = 2;
97.5 % intervals; T4's smaller loss is a gatekept secondary. Clean images of both datasets were scored in A73 Step 3; no mark was ever drawn on them.

**A75 (2026-12-22; author's request; before any CPT code, training or score of ours).**
`docs/extensions/cpt_20261222/PROTOCOL.md` (CPT-20261222-v1): own implementation of Controllable Prompt Tuning (ICML 2024) on the ISIC trap sets. Reproduction gate on trap set 5
(published 0.649, tolerance 0.05); primary contrast T4 − CPT over all five trap sets. The earlier exclusion (split not public) is lifted because the authors' loader shows the
split is trap set 5's. A68's rule that the test set is never used for calibration is kept: the only open choice (two readings of the weight step) is made on validation data.

**A76 (2026-12-22; author's request; after A74's results, before any PanDerm-probe fit or score on its folds).**
`docs/extensions/panderm_loc_20261222/PROTOCOL.md` (PDLOC-20261222-v1): PanDerm's released linear probe (Nature Medicine 2025) against T4 in the A74 disc test on HIBA and MSKCC, with a
three-version training control. An added comparison marked "*", not a confirmatory test; T4 uses PanDerm's encoder and that is always stated.

**A77 (2026-12-22; author's request; before any T4-family feature, fit or score on these trap sets).**
`docs/extensions/natural19_20261222/PROTOCOL.md` (NAT19-20261222-v1): T4 and its ablation on natural artifacts in the ISIC 2019 trap sets. Two primary contrasts, 97.5 % intervals: T4 − our saved EPVT runs
(bias 1, split 1) and T4 − T3, the value of erasure (bias 1, splits 1–5). EPVT is not rerun. The benchmark was used before by other models of this project, so every row is marked "*". May run beside A75.

**A78 (2026-12-22; author's request; before any CPT or A77 test score and before any feature or fit of its own).**
`docs/extensions/same_encoder_20261222/PROTOCOL.md` (SAMEENC-20261222-v1): T4's training method on CPT's encoder (ViT-B/16 ImageNet-21k; ISIC 2018 trap sets) and on EPVT's starting encoder
(ViT-B/16 ImageNet-1k; ISIC 2019 trap set, bias 1, split 1). Two contrasts, 97.5 % intervals, every row "*". Nothing already committed is rerun.

**A79 (2026-12-23; author's request; before any fit or score of its own).**
`docs/extensions/hair_location_20261223/PROTOCOL.md` (HAIRLOC-20261223-v1): the training × test location interaction of the masked classifier with naturally occurring hair in ISIC 2019, with lesion size and source balanced (H1), and the value of erasure on masked images with
hair inside the lesion (H2); k = 2, 97.5 % intervals, every row "*". Part B, descriptive: erasure on unmodified images alone against T4 on the ISIC 2018 trap sets. Related DINOv2 results were known.

**A80 (2026-12-23; author's request; before any of its outputs).**
`docs/extensions/final_outputs_20261223/PROTOCOL.md` (FINALOUT-20261223-v1): descriptive outputs for the manuscript before the machine is destroyed: committed per-image predictions of A74–A79 (the author lifts the earlier rule for these files; public image IDs, labels, scores and anonymous
groups only), example photographs with CC-0 or CC-BY licence, binary accuracy at two thresholds, curves, population descriptions, and a refit of the nine-class models at frozen settings for accuracy intervals and confusion matrices. No verdicts.
