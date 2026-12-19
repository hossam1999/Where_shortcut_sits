# Pre-registration: fair baselines, robustness and a fresh confirmation for the final method (A73)

Registered 2026-12-16, author's go-ahead, **before any run of this plan**. Amendment **A73** in
`docs/PREREGISTRATION_REPLICATION.md` points here.

## Status of the earlier results (fixed now)

v8–v23 were each scored once, but the same two test sets (HAM10000 T2 and PAD-UFES-20 T3 on the DermFM-Zero linear-probe splits,
and PAD's five patient-disjoint folds from v16 on) were reused across about 13 versions, and later versions were designed after the
earlier versions' test results. From now on those results are **development results**: they are reported in full, and no new
"beaten" claim rests on them. A claim of beating a paper rests only on Step 3 below.

## Step 1 — fair baselines and robustness on the data already used (descriptive)

**1a. Metadata-matched baselines.** Same training rows, test rows and metadata block M as v19 / v23 (PAD: 21 fields, HAM: age,
sex, site; same encoding). Each competitor's frozen image feature (DermFM-Zero-Open pooled feature; DermLIP ViT-B/16 and PanDerm-B
features, as extracted by their official code) is joined with M and fitted with the v13 BlockProbe head (training-only per-block
standardisation and unit norm; α and C chosen on the same non-test development rows and by the same rule as v19 / v23). Reported on
T2, T3 and the PAD patient-disjoint folds: v23 − (probe + M) and v19 − (probe + M), paired cluster bootstrap (lesion for HAM,
patient for PAD), 10,000 draws, seed 20261215. This answers whether the gain over the papers comes from the metadata alone.

**1b. Location tests for v19 and v23** (and v8L as the reference), PAD-UFES-20 E5 protocol: disc of 0.12 × image width inside
(lesion overlap ≥ 0.95) or outside (≤ 0.02) the lesion, presence 90 % / 10 % in training, **validation in the training
environment**, reversed test, clean copies; metadata unchanged; patient-level bootstrap. v23 needs no mask at inference; the masks
are used only to place the disc. Comparators: DermFM-Zero-Open probe and both DermLIP probes refitted on the disc data, and
(probe + M). Reported: inside and outside reversed AUROC and accuracy, clean AUROC.

## Step 2 — the final method vF (fixed composition; no new search)

vF = v23 (DermFM-Zero blocks 15 / 18 / 21 + G, 8 dihedral views, metadata block M) **+ the v19 lesion block L** **+ within-class
LEACE always on** (`armv4.leace`, shrinkage 0.1) over the image blocks, erasing the eligible artifact flags (the disc flag in
location tests; natural flags where a dataset provides them; none otherwise). Head: v13 BlockProbe; α and C chosen on non-test
development rows only, by v19's rule. **vF-img** = vF without M, for datasets without metadata. Code and `results/final/frozen.json`
(with the commit) are pushed **before** any Step 3 data are scored; vF is also scored on Step 1b's location test (reported).

## Step 3 — fresh confirmation (the only basis for "beaten")

**Dataset choice, by a rule fixed now, recorded in `results/final/datasets.md` and pushed before any Step 3 score:** every dataset
in PanDerm's released benchmark archive (the README archive that held `HAM10000_clean`) that (a) has a published linear-probe result
for PanDerm-L in the *Nature Medicine* 2025 paper or its supplement (value and table / page recorded), (b) ships a train / test split
in that archive, (c) can be downloaded without an account or a licence acceptance by the machine, (d) has at least 300 test images,
and (e) is not HAM10000, PAD-UFES-20, BCN20000 or the ISIC 2018 trap sets. If none qualifies, Step 3 stops and is reported; no
dataset is substituted without a new amendment.

**Per dataset:**
1. **Gate:** PanDerm-L linear probe with their code and split; within 0.05 of the published value on the paper's headline metric →
   reproduced. DermLIP probes are added only where Derm1M publishes a value for that dataset (same gate).
2. **Comparison (scored once):** vF (or vF-img if the dataset has no metadata; if it has metadata, the probe + M baseline of Step 1a
   is also run) vs each reproduced strong-venue probe on the paper's headline metric; paired bootstrap at the lesion / patient level
   where ids exist, otherwise image level (stated).
3. **Verdict:** **beaten** if the Holm-adjusted 95 % interval (Holm over all datasets × strong-venue comparators) lies above 0 and
   the gate passed. Where metadata is used, the verdict is also reported against probe + M, and the paper states which applies.
   DermFM-Zero-Open (preprint) is reported beside, never as a verdict.

## Afterwards

The paused P1 Part 2 work (E5 for R-arms, E6 / E7 for R0–R7, E8, E9) resumes unchanged. A consolidated `docs/V_SERIES_RESULTS.md`
lists every version v8–v23 and vF with all its test results, the order in which they were seen, and every change of success rule
(A72 amendments 14–16).

## Budget and conduct

Same machine; cap for everything since P1 **US$25**. Each Step 3 test set is scored once. No change after a Step 3 score exists;
deviations are dated lines in A73 stating what had been seen.

## Amendment 1 (2026-12-16, author; before any Step 3 dataset is chosen or scored; no `results/final/` file exists)

**Primary claim = image only.** In Step 3, the confirmation model for every dataset is **vF-img** (vF without the metadata block M),
compared with the papers' image-only probes; the "beaten" verdicts and the Holm family of Step 3 use vF-img only. **vF (image +
metadata)** is secondary: run only on Step 3 datasets that provide metadata, compared with probe + M (Step 1a design), Holm over its
own family, and always labelled "image + metadata vs probe + metadata". Step 1 and Step 2 are unchanged; vF-img is frozen together
with vF before any Step 3 score.

## Amendment 2 (2026-12-17, author; before any Step 3 choice, gate or score; no `results/final/step3_*` file exists)

**Dermnet is added to Step 3.** Criterion (c) is met by the author's own access: the author accepts the terms of the Kaggle Dermnet
dataset with their own account (as for CheXpert); the machine accepts nothing and uses the author's Kaggle token only from
`~/.kaggle/kaggle.json`. Everything else follows the Step 3 protocol in `results/final/datasets.md`:
- Data and split: PanDerm's released benchmark archive file for Dermnet (split unchanged); if the archive's split has fewer than 300
  test images, Dermnet is dropped and reported.
- Target: PanDerm-L linear probe, weighted F1 0.619 (Suppl. Data Table 11, PDF p. 10); gate with their `linear_eval.py`, within 0.05.
- Primary: vF-img vs the PanDerm-L probe on weighted F1; no metadata, so no secondary vF run. No patient or lesion ids are
  available: image-level paired bootstrap (stated).
- The Step 3 Holm family becomes four datasets (HIBA, MSKCC, PATCH16, Dermnet).
- Licence note for any publication: DermNet NZ owns the images; use is non-commercial academic research, with attribution.

## Amendment 3 (2026-12-17, author; before any Step 3 score; no vF-img score exists on any benchmark below)

**One model, complete numbers.** vF-img (frozen in `results/final/frozen.json`; nothing re-tuned except α / C chosen on each
benchmark's own training / validation data by the frozen rule) is the paper's single model. After Step 3, it is scored **once** on
every benchmark below, against (i) the paper's **published** number and (ii) the paper's method **reproduced** with its own code on
the same split (paired bootstrap at the lesion / patient level where ids exist).

**A. The papers' own benchmarks (their split, their metric).**

| Paper | Benchmark | Published | Reproduced comparator |
|---|---|---|---|
| PanDerm (Nat. Med. 2025) | HIBA, MSKCC, PATCH16, Dermnet (Step 3) | 0.948 / 0.761 / 0.903 / 0.619 | PanDerm-L probe |
| PanDerm | HAM10000 (`HAM_clean`), W-F1 | 0.8252 | PanDerm-L probe (their code: 0.922) |
| PanDerm | BCN20000, released split, W-F1 (+ the five lesion-disjoint re-splits, reported) | 0.772 | PanDerm-L probe |
| PanDerm | PAD-UFES-20, PanDerm's archive split, W-F1 | 0.768 | PanDerm-L probe |
| DermLIP (ICCV 2025) | HAM10000 and PAD-UFES-20, DermLIP's splits, accuracy | 0.852 / 0.881; 0.761 / 0.740 | both DermLIP probes |
| DermFM-Zero-Open (preprint, reference) | same two splits | 0.8955 / 0.8026 | Open probe |
| CBDebug (ICLR 2026) | Bissoto trap sets 1–5, AUROC | 0.580 ± 0.116 | CBDebug (P16 run) |
| EPVT (MICCAI 2023) | ISIC 2019 trap sets, bias 1 / 0.9, AUROC | 0.746 / 0.786 (fig.) | EPVT (P6 runs) |
| Pewton et al. (CMPB 2024) | real-DCA test, AUROC | 0.66 | P23 run |

**B. Our tests, where the papers were never tested.**
- Artifact location (disc 0.12 × width inside / outside the lesion; training-environment validation; reversed and clean tests):
  BCN20000 lesion-disjoint folds (E2 protocol; vs PanDerm probe), PAD-UFES-20 (E5; done in Step 2, vs PanDerm probe added),
  CBDebug trap sets (E3 protocol; vs CBDebug), HAM10000 DermLIP split (E5 protocol; vs both DermLIP probes).
- New datasets: Step 3 (PanDerm); DermLIP and CBDebug were never evaluated on HIBA, MSKCC or Dermnet — their probes / method are
  run there with their own code and compared (reported).

**How each number is labelled (fixed now).** "Confirmatory" = the test set had never been scored by any of our models before
vF-img (Step 3 datasets; any other benchmark the machine verifies as untouched, listed before scoring in
`results/final/complete_untouched.md`). All others are "reported": those test sets were used during development (v7L–v23). The
paper's table shows every row, with this label. No row is dropped after scoring.

Budget: within the US$25 cap; if the cap would be exceeded, the order is A (PanDerm, DermLIP rows first), then B, and the remainder
is reported as not run.

## Amendment 4 (2026-12-17, author; Step 3 gates for HIBA / MSKCC / Dermnet seen, no vF-img or other Step 3 test score of ours exists)

**Same-encoder control: vF-img-PD.** The DermFM-Zero-Open probe is far above PanDerm-L on every Step 3 dataset (MSKCC +0.18 AUROC,
Dermnet +0.24 W-F1), which may mean DermFM-Zero's pretraining included images from these sources. vF-img uses DermFM-Zero features, so
a vF-img win over the PanDerm-L probe could come from the encoder's pretraining rather than from the method. To separate the two:

- **vF-img-PD** = vF-img with every encoder replaced by **PanDerm-L only** (the comparator's own encoder and weights): whole-image
  block = PanDerm-L blocks at the same relative depths (layers 15 / 18 / 21 of 24 + the final pooled feature), each averaged over 8
  dihedral views; lesion block = PanDerm-L masked + ring views only (no DermLIP); within-class LEACE as vF-img; the same head, grid
  and tie rule; α / C chosen on each dataset's validation split. Composition fixed now; nothing else is selected.
- **Comparison:** vF-img-PD vs the PanDerm-L probe on HIBA, MSKCC, PATCH16 and Dermnet, headline metric, the same bootstrap as Step 3;
  **its own Holm family of four**; verdict "beaten" if the Holm-adjusted interval lies above 0 and the gate passed. Same encoder and
  same pretraining exposure on both sides, so this verdict measures the method alone. Also reported on MSKCC without the 249
  earlier-used images.
- **Pretraining check (reported, before reading any vF-img score where possible):** the machine records, from the DermFM-Zero paper /
  model card and PanDerm's paper, which public sources each was pretrained on; any Step 3 dataset that appears in DermFM-Zero's
  pretraining sources has its vF-img row labelled "encoder may have seen these images", and vF-img-PD is the row to cite.
- vF-img's registered Step 3 family is unchanged. vF-img-PD is also scored in Amendment 3's tables A and B (reported rows).

## Amendment 5 (2026-12-17, author; no Step 3 test score of any model of ours exists; only the competitor gates have run)

**DermFM-Zero is removed from the paper's method and comparisons.** Reason: its pretraining data may overlap the test sources (the
Open probe exceeds PanDerm-L by 0.18–0.24 on MSKCC and Dermnet), which cannot be ruled out from its published description; no
misconduct is implied.

1. **The paper's single model is vF-img-PD** (Amendment 4: PanDerm-L only, whole image at layers 15 / 18 / 21 / final with 8 dihedral
   views, PanDerm-L masked + ring lesion views, within-class LEACE, the same head, grid and tie rule). It replaces vF-img everywhere.
2. **Step 3 primary family = vF-img-PD vs the PanDerm-L probe** on HIBA, MSKCC, PATCH16 and Dermnet (Holm over four; MSKCC also
   without the 249 earlier-used images). vF-img and vF are **not scored** in Step 3 (removed before any score; their frozen settings
   stay in the record).
3. **Amendment 3 tables A and B are run for vF-img-PD** instead of vF-img. The DermFM-Zero-Open rows are dropped from the tables;
   the Open gate runs already made stay in `results/` as a record only.
4. **Earlier versions v13–v23** (built on DermFM-Zero features) remain in the record as development history; no claim rests on them.
5. **Pretraining check:** the machine still records DermFM-Zero's and PanDerm's stated pretraining sources in
   `results/final/pretraining_sources.md` (record only).

## Amendment 6 (2026-12-17, author; branch at 7827dcd; no vF-img-PD choice, score marker or score exists)

Prompted by an external review that found three different wordings of the Step 3 win rule (this registration: "Holm-adjusted
interval above 0"; `results/final/datasets.md`: "Holm-adjusted p < 0.05"; `scripts/replication/final/vfpd.py`: a fixed
Bonferroni-width percentile interval, labelled Holm). Fixed now, before any vF-img-PD output exists:

1. **Step 3 verdict rule (one rule):** vF-img-PD **beats** the PanDerm-L probe on a dataset if that dataset's gate passed and the lower
   end of the **Bonferroni-adjusted paired-bootstrap percentile interval** (percentiles 2.5/k and 100 − 2.5/k, k = number of primary
   comparisons with a passed gate, here 4: the 0.625th and 99.375th) lies above 0. This is the rule `vfpd.py` already codes; it is
   at least as strict as Holm. Reported beside every row and never used for the verdict: the ordinary 95 % interval, the raw
   two-sided bootstrap p (2 × smaller tail share), the Holm-adjusted p, the tail counts, and the number of usable draws (draws where
   the metric is undefined for a resample are counted and excluded). A p with no draw at or below 0 is printed as "< 1e-4".
   Column and label names are corrected to "Bonferroni-adjusted" in `vfpd.py`, `a3.py` and `datasets.md` (wording only; no change
   to any computation). A whole-benchmark claim ("beats PanDerm on the four benchmarks") requires all four; otherwise the paper
   names the datasets won and reports all four estimates.
2. **Patient-separated PAD-UFES-20 for vF-img-PD (reported; these folds were used by earlier versions):** the v16 five folds,
   verified before fitting (2,298 images, 1,373 patients, assignment sha1 starting `9cc2d81c00ab`; zero shared patients between
   partitions; one held-out prediction per image). Fold k: test k, validation k + 1 (mod 5), training the rest. vF-img-PD (α / C on
   that fold's validation set), the PanDerm-L probe refitted with their linear-probe code on the training rows, and both DermLIP
   probes with Derm1M's code where the budget allows, on identical rows. Primary measure: pooled out-of-fold accuracy; also W-F1,
   macro-F1, per-class recall and support, fixes / breaks; paired bootstrap of patients within their held-out folds (10,000, seed
   20261215). Sensitivity: the same with the 32 images of the 16 byte-identical PAD pairs removed. Its own label; not part of Step 3.
3. **Location interaction from saved E2 scores (no new fits; computed after the E2 results were seen, so labelled exploratory):**
   on the BCN20000 lesion-disjoint folds, interaction = [masking alone (R2) − PanDerm-L probe (R0)] outside − [R2 − R0] inside on
   reversed-test AUROC, one paired lesion-level bootstrap within folds over both positions (10,000, seed 20261215), each component
   with its interval; the same for v7L (R7_df) and, once scored, vF-img-PD on the Amendment 3 BCN location rows.

## Amendment 7 (2026-12-17, author; component ablation of vF-img-PD; no ablation output exists)

**Purpose:** show which component of vF-img-PD gives its accuracy and its robustness. LEACE was inactive on the Step 3 datasets (no
artifact flags), so the Step 3 wins are attributed by the arms below; robustness is attributed on the location tests, where the disc
flag is erased. All test images involved were scored before, so **every ablation row is labelled "reported"; no verdict**.

**Arms** (PanDerm-L only; features already extracted for vF-img-PD; the same BlockProbe head, grid and tie rule; α / C chosen by the
same rule on the same validation data as vF-img-PD in that benchmark; nothing else selected):

| Arm | Blocks | Erasure |
|---|---|---|
| A0 | PanDerm-L probe (their code; existing predictions) | — |
| A1 masking alone | lesion-masked view only (PanDerm-L, from the lesion block) | none |
| A2 layers | whole-image block W (layers 15 / 18 / 21 + final, 8 views) | none |
| A3 layers + views | W + lesion block L (masked + ring) | none |
| A4 = vF-img-PD | W + L | within-class LEACE (eligible flags) |
| A5 drop views | W | within-class LEACE |
| A6 drop layers | L | within-class LEACE |

**Where:** (i) the location tests with vF-img-PD rows: PAD-UFES-20 E5 (now) and, once their vF-img-PD rows exist, BCN20000 E2 folds,
CBDebug E3 and HAM10000 (DermLIP split); reversed-test AUROC inside and outside, clean AUROC; (ii) the four Step 3 datasets (A0, A2,
A3, A4; LEACE is inactive there, so A4 = A3 is checked and stated).

**Contrasts reported** (paired bootstrap, 10,000, seed 20261215; patient level for PAD / HIBA / MSKCC, lesion level for BCN / HAM,
slide for PATCH16, image for Dermnet; each with its 95 % interval): A4 − A3 (erasure), A3 − A2 (lesion views), A2 − A0 (layers +
head), A4 − A5, A4 − A6, A1 − A0 (masking). **Location interactions:** (A1 − A0) outside − (A1 − A0) inside (masking alone), and the
same for A4, each from one paired bootstrap over both positions.

Output: `results/final/ablation.csv`, `results/final/ablation_interaction.csv`, a short section in `docs/VF_IMG_RESULTS.md`.

## Amendment 8 (2026-12-17, author; PAD ablation rows seen; no CBDebug / HAM location ablation output exists)

Amendment 7 assumed a PanDerm-L probe (A0) refitted on the disc data existed for every location test; for the CBDebug E3 and HAM10000
(DermLIP split) location tests it does not. **A0 is created there**: PanDerm's linear-probe code, unmodified (as in the gates and E5),
fitted on the location training images of each test (training environment) and scored on the same reversed and clean test images,
both disc positions. This is a competitor run (new feature extraction for the PanDerm-L LP feature only, ~30–40 GPU minutes); nothing
of vF-img-PD or the other arms changes. All amendment 7 contrasts and both location interactions are then computed there as
registered. Rows labelled "reported".

## Amendment 9 (2026-12-17, author; efficiency / pruning study; PAD ablation seen, no output of the variants below exists)

**Goal:** a lighter vF-img-PD with the same encoder and weights (no pruning of PanDerm-L itself; the "same encoder" claim is kept).
The full vF-img-PD stays the paper's model; the variants are reported in a cost-versus-performance table.

**Variants (fixed now; PanDerm-L only; same head, grid, tie rule, α / C chosen by the same validation rule; within-class LEACE on the
same eligible flags):**

| Variant | Whole-image block W | Lesion views L | PanDerm-L passes / image | Segmenter |
|---|---|---|---|---|
| Full (= A4) | 8 views | masked + ring, 8 views each | 24 | yes |
| P1 | 1 view | masked + ring, 1 view each | 3 | yes |
| P2 | 2 views (identity + horizontal flip) | masked + ring, 2 views each | 6 | yes |
| P3 (= A5) | 8 views | none | 8 | no |
| P4 | 1 view | none | **1 (same as the probe)** | no |
| P5 | 2 views | none | 2 | no |

New extraction: the single-view (identity) and horizontal-flip features of W and L, saved separately, on the four Step 3 datasets and
the PAD E5 and BCN20000 E2 location images (one PanDerm-L pass per saved view).

**Evaluated on** (all "reported"; these test sets were used before): the four Step 3 datasets (headline metric vs the PanDerm-L probe
and vs Full), the PAD E5 and BCN20000 E2 location tests (reversed AUROC inside / outside, clean AUROC). Paired bootstrap as in
Amendment 7. **Cost** per variant on this machine: ms / image (encoder passes + segmenter + head), peak GPU memory.

**Recommended light variant (rule fixed now):** the lowest-cost variant that (a) is within 0.01 of Full on every Step 3 dataset's
headline metric and (b) is within 0.02 of Full on inside-lesion reversed AUROC on both PAD and BCN20000. If none qualifies, none is
recommended and the table is reported as is.

## Amendment 10 (2026-12-17, author; no CBDebug location score on the rebuilt data exists)

The CBDebug location row (Amendment 3, table B) cannot reuse P16's saved CBDebug runs: the rebuilt lesion masks give a different
disc-feasible image set (2,480 vs 2,508 images; split-1 test 565 vs 581). **CBDebug is rerun on this machine's location data:** P16's
CBDebug location pipeline unchanged (`scripts/replication/p16_cbdebug/location.py`: Original, Reweight and CBDebug; 5 trap splits ×
seeds 1–3; the same fixed feedback rule; CBDebug's own validation protocol as in P16), both disc positions, scored once. The
vF-img-PD row and the amendment 7 / 8 CBDebug location ablation are then computed against these runs on identical images. P16's
earlier runs stay in the record. Rows labelled "reported".

## Amendment 11 (2026-12-17, author; no CBDebug location run on the rebuilt data exists)

P16's texture concept bank (`concepts/texture224.npz`, the concept images CBDebug mixes into training images) has no committed
builder. It is rebuilt from DISC's public concept release: **the texture concepts only, all images per concept, resized to 224 px**,
built once and hashed. Safeguards, both before any amendment 10 location run:
1. The rebuilt bank's concept names must equal P16's 53 texture concept names (checked against P16's saved feedback / concept files);
   otherwise stop and report.
2. **Bank check:** CBDebug's original (no-disc) trap-set task, P16's pipeline unchanged, 5 splits × seeds 1–3 with the rebuilt bank;
   its mean test AUROC must be within 0.05 of P16's 0.498. If it is, amendment 10 proceeds; if not, the CBDebug location row is
   reported as "not run (concept bank could not be rebuilt faithfully)". The check's result is reported either way.

## Amendment 12 (2026-12-17, author; PAD ablation seen; none of the outputs below exists)

All rows "reported"; computed on the PAD-UFES-20 E5 location test now and on the BCN20000 E2 location test once its ablation rows
exist; paired bootstrap as Amendment 7 (patient / lesion level, 10,000, seed 20261215).

1. **Difference of interactions:** [(A1 − A0) outside − (A1 − A0) inside] − [(A4 − A0) outside − (A4 − A0) inside] on reversed-test
   AUROC, from saved predictions, in one paired bootstrap over both positions and both arms, with its 95 % interval.
2. **Matched-settings erasure ablation:** A3 refitted at A4's chosen α / C and A4 refitted at A3's chosen α / C (per position), plus
   A5 at A2's settings; report A4 − A3 under each matched setting beside the separately tuned contrast. No new extraction.
3. **Artifact-label dependence of vF-img-PD** (disc flag in the location tests; the ISIC flags as well on BCN):
   - incomplete labels: the E9 label budget already registered (A71 am. 3) — unchanged;
   - **noisy labels:** each training flag flipped independently with probability 10 %, 20 % and 30 % (seeds 0–2);
   - **predicted labels:** a logistic-regression detector on the same PanDerm-L whole-image features, trained on a random 10 % of
     training images with their true flags (seeds 0–2), predicts the flag for all training images (threshold 0.5); vF-img-PD's LEACE
     then uses the predicted flags. Detector accuracy on the held-out training images is reported.
   Reported per setting: reversed AUROC inside / outside, clean AUROC, and the change vs vF-img-PD with true flags.

## Amendment 13 (2026-12-17, author; labelling only; DermLIP rows on HIBA / MSKCC / Dermnet already scored)

DermLIP PanDerm-B's probe is far above PanDerm-L on the new datasets (MSKCC AUROC 0.959 vs 0.758; Dermnet W-F1 0.925 vs 0.620), the
same pattern that led to removing DermFM-Zero. `results/final/pretraining_sources.md` is extended with DermLIP's stated pretraining
data (Derm1M's listed sources, and the PanDerm-B initialisation of its image encoder). Any DermLIP row on a dataset whose source appears
in those lists is labelled "encoder may have seen these images". No row is dropped and no verdict changes; DermLIP claims in the
paper stay limited to DermLIP's own benchmarks (HAM10000 / PAD-UFES-20 splits) and the location tests.
- **Amendment 13 addendum (2026-12-17, author; placement fixed before the source check is read):** the check covers **every** DermLIP row
  (both DermLIP models; HAM10000, PAD-UFES-20, HIBA, MSKCC, Dermnet and the location tests), and per dataset records the source evidence
  (quote and location) or "no listed overlap". Placement in `docs/VF_IMG_RESULTS.md`: rows labelled "encoder may have seen these images"
  go to a supplementary table and are excluded from the conclusions, stated as not informative about superiority in either direction;
  rows with no listed overlap stay where Amendment 3 puts them. Applied identically whether the row favours vF-img-PD or DermLIP.

## Amendment 14 (2026-12-17, author; EXPLORATORY, designed after the DermLIP new-dataset rows were seen; no vF-img-DL output exists)

**Question:** does the method add value on top of DermLIP's own encoder, as it does on top of PanDerm-L (same-encoder logic of
Amendment 4)? Because it was designed after DermLIP's HIBA / Dermnet results were seen, every result is labelled **exploratory**; no
verdict, no claim of superiority.

**vF-img-DL** = vF-img-PD with **DermLIP PanDerm-B's image encoder** (`redlessone/DermLIP_PanDerm-base-w-PubMed-256`, released weights,
DermLIP's own transform) as the only encoder:
- whole-image block: blocks at the same relative depths as vF-img-PD, mapped to the 12-block encoder by round-half-up of l × 12 / 24
  (blocks 8, 9 and 11; mean patch token, as vF-img-PD) + the final image embedding used by DermLIP's own linear probe, each averaged over
  the 8 dihedral views;
- lesion block: the DermLIP PanDerm-B masked + ring views (the v8 'dl' pooling, 8 views);
- within-class LEACE on eligible flags (none on these datasets, so inactive, stated); the same BlockProbe head, grid and tie rule;
  α / C chosen on each dataset's validation split by its headline metric. Composition fixed now.

**Comparisons** (paired bootstrap as Step 3: patient for HIBA, image for Dermnet; 10,000, seed 20261215; 95 % intervals):
vF-img-DL vs the DermLIP PanDerm-B probe (its saved predictions, Derm1M's code) on **HIBA** (AUROC) and **Dermnet** (W-F1); also on
**MSKCC**, reported in the supplementary table only (DermLIP may have seen MSKCC, Amendment 13). Also reported beside: vF-img-DL vs
vF-img-PD. Output: `results/final/complete_rows/dermlip_sameenc.csv` and an "Exploratory: same-encoder comparison with DermLIP" section
in `docs/VF_IMG_RESULTS.md`.

## Amendment 15 (2026-12-17, author; vF-img-PD-LA; no Derm7pt or DDI data downloaded or scored)

**Record of order:** the class-prior correction below was defined after the τ = 0.5 audit of the saved patient-separated PAD
predictions had been seen. PAD rows of this correction are marked "*" in the results documents; the author writes their wording.

**vF-img-PD-LA** = vF-img-PD with the post-hoc class-prior (logit) adjustment of Menon et al. (ICLR 2021): for class c, the predicted
probability is divided by the class's training-split frequency raised to τ, and the largest adjusted score is the decision
(probabilities themselves are kept for AUROC, calibration and log loss). **τ rule (fixed now):** per dataset, on its validation split
only, τ ∈ {0, 0.5, 1}; choose the τ with the highest balanced accuracy among those whose accuracy is at most 1 percentage point below
τ = 0's; ties → smaller τ. **The same rule is applied to every comparator's saved probabilities** (PanDerm-L probe; DermLIP probes where
run), each with its own validation choice.

**Confirmation datasets (untouched; data obtained by the author, who accepts any agreement on their own account; the machine accepts
nothing):** Derm7pt (PanDerm Suppl. Data Table 2) and/or DDI (PanDerm Suppl. Data Table 4, AUROC 0.843), with PanDerm's archive
split. Gate: PanDerm-L probe with their code within 0.05 of the published value on its headline metric.
- **Family 1 (vF-img-PD itself):** vF-img-PD vs the PanDerm-L probe on the paper's headline metric (AUROC for binary, weighted F1 for
  multi-class), frozen settings rule, Bonferroni-adjusted interval above 0 (the Step 3 rule), k = number of passed gates.
- **Family 2 (vF-img-PD-LA):** vF-img-PD-LA vs PanDerm-L-probe-LA on **accuracy and balanced accuracy**; "beaten" only if both
  Bonferroni-adjusted intervals lie above 0 (k = 2 × passed gates). AUROC is unchanged by the adjustment and is not part of Family 2.
- Per-class recall and precision, confusion matrices and the τ chosen for each method are reported.
- Scored once; choices pushed before any score; datasets.md updated before any download is scored.

Also, on the saved patient-separated PAD predictions (rows marked "*"): vF-img-PD-LA and every comparator with this τ rule (validation
folds only), accuracy, balanced accuracy, macro-F1, per-class recall and precision (correct class names, NEV / BCC / ACK / SEK / SCC /
MEL).
- **Amendment 15 addendum (2026-12-17, author; no Derm7pt data downloaded or scored):** Derm7pt first. Data: **PanDerm's archive file for
  Derm7pt** (its split, unchanged); the Kaggle copy `menakamohanakumar/derm7pt` is a fallback only, used only if the archive file fails,
  and then only after checking that its images and file names match the archive's split (counts, names; any mismatch → stop and
  report). Licence basis: the author registers on the official Derm7pt site and accepts its research terms on their own account.
  Tasks: **every Derm7pt task for which PanDerm reports a linear-probe value** (e.g. "Derm7pt c"), each with PanDerm's published metric
  and value as its gate target (recorded with table and page in `results/final/datasets.md` before any download is scored); each task
  is one dataset in Families 1 and 2. Lesion masks from the shared U-Net as for Dermnet (full-frame fallback on empty masks, rate
  reported).
- **Amendment 15 addendum 2 (2026-12-17, author; supersedes the data-source line of the first addendum; no Derm7pt data downloaded or
  scored):** Derm7pt **images come from the Kaggle copy `menakamohanakumar/derm7pt`**, downloaded with the author's own Kaggle token
  (`~/.kaggle/kaggle.json`; the author accepts the dataset's terms; the machine accepts nothing). **Split:** PanDerm's archive split file
  for Derm7pt (CSV only; its file names are matched to the Kaggle images); if that file cannot be obtained, the official Derm7pt
  train / valid / test index files of the release (as shipped with the Kaggle copy). Which split is used is recorded in
  `results/final/datasets.md` before any score. **Integrity checks before any use:** case and image counts against the official release
  (1,011 cases; clinical and dermoscopic images), every split file name present in the Kaggle copy, no duplicate names, image files
  decode; any failure → stop and report. Everything else in Amendment 15 and its first addendum is unchanged.

## Amendment 16 (2026-12-17, author; bug correction after the HAM10000 location rows were seen)

The location diagnostic (results/v7l_p1/STATUS.md, 21:08) found that in the HAM10000 location test the rows **without** a disc took
their lesion block from the native-resolution manual segmentation, while the rows **with** a disc used the 224-px resized copy of the
same segmentation (IoU 0.990). Because disc presence is correlated with the label in training, any systematic difference between disc and
no-disc rows can act as an additional cue. **Correction:** the lesion block of every HAM10000 location-test row without a disc is rebuilt
through exactly the disc rows' path (the same `hamloc/masks224.npz` masks, the same image source and format, the same views and pooling),
verified by asserting that a no-disc image and its disc version differ only inside the disc's pixels in the view inputs. Then, once each:
vF-img-PD's HAM10000 location rows (table B) and the HAM ablation arms that use the lesion block (A1, A3, A4, A6) with their contrasts and
interactions. A0, the DermLIP probes, A2 and A5 are unaffected and not rerun. The original rows stay in the record, labelled
"superseded: pipeline mismatch (Amendment 16)"; both versions are reported with the order of events. Before the CBDebug location rerun
(Amendment 10) is scored, the same disc / no-disc pipeline-consistency check is run on it; any mismatch is reported first.

## Amendment 17 (2026-12-17, author; extension studies A7 / PAD-B2 / A8; designed after the ablation, PAD and location results were seen)

The author's extension prompt (A7: masked-only features with within-class LEACE; PAD six-class constrained class-specific decision
adjustment B0–B3; A8: paired counterfactual consistency T0–T4; transfer and negative controls) is adopted. **Its full protocol is
committed by the machine under `docs/extensions/a7_a8_pad/` before any real-data development fit**, and that commit is the registration
of record for these studies; this amendment points to it. Rules carried over: the official model (vF-img-PD), the existing result tables
and all primary verdicts are unchanged; every extension row is marked "*" in the results documents (the author writes its wording); the
Bonferroni families stated in the prompt (A7: 4 contrasts; A8: 4; PAD B2: 10) are frozen before scoring; real-data computation starts
only after the current queue has verifiably finished; the cap stays US$25 cumulative since P1, with the prompt's safety margin. Code,
docs and results live under extension paths and are pushed to `claude/festive-bohr-95evo5` (no new branch).


## Amendment 18 (2026-12-19, author; exploratory follow-up X1 after the am. 17 completion commit 54328b86f495)
Separate document: docs/extensions/x1_followup/AMENDMENT_X1.md (frozen before any X1 fit or score; exploratory, reused evaluation data; nothing registered before is changed).
