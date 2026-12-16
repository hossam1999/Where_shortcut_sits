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

