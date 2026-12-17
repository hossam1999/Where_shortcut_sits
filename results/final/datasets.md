# A73 Step 3 — dataset choice by the registered rule (written and pushed before any Step 3 score)

Rule (docs/PREREGISTRATION_VF.md, Step 3): every dataset in PanDerm's released benchmark archive that (a) has a published PanDerm-L
linear-probe result in the *Nature Medicine* 2025 paper or its supplement, (b) ships a train / test split in that archive, (c) can be
downloaded without an account or a licence acceptance by the machine, (d) has at least 300 test images, and (e) is not HAM10000,
PAD-UFES-20, BCN20000 or the ISIC 2018 trap sets. Amendment 1: the primary model is vF-img; vF is secondary (vs probe + M).

**The archive** is the table "Public Dataset Links and Splits" in PanDerm's README (third_party/PanDerm/README.md, section "Using
Pre-processed Public Datasets"). It lists 9 datasets, each a Google Drive file. **Published values** come from the *Nature Medicine*
Supplementary Information PDF (`/workspace/data/papers/si1.pdf`, the same file that gave E6's HAM target).

These tasks are linear-probe results. The paper's Methods ("Fine-tuning and linear probing") list the fine-tuned tasks: reader
studies, short-term change detection, segmentation, ISIC2024 and TBP risk stratification. "For all other tasks, we used linear probing."

**Headline metric:** Methods ("Evaluation metrics") and the Fig. 2a legend: AUROC for binary tasks, weighted F1 for multi-class.

| Dataset | (a) published PanDerm-L LP (headline metric) | (b) split in archive | (c) access | (d) test n | (e) | Decision |
|---|---|---|---|---|---|---|
| HAM10000 | W-F1 0.8252, Suppl. Data Table 3, PDF p. 2 | yes | — | — | excluded | **excluded (e)** |
| BCN20000 | W-F1 0.772, Suppl. Data Table 4, PDF p. 3 | — | — | — | excluded | **excluded (e)** |
| PAD-UFES | W-F1 0.768, Suppl. Data Table 4, PDF p. 3 | — | — | — | excluded | **excluded (e)** |
| DDI | AUROC 0.843, Suppl. Data Table 4, PDF p. 3 | not opened | source (Stanford AIMI) needs an account and a data-use agreement | 647 images in all | — | **excluded (c)** |
| Derm7pt | accuracy 84.94 (Derm7pt c), Suppl. Data Table 2, PDF p. 2 | not opened | source needs registration; named by the P1 rule | 839 images in all | — | **excluded (c)** |
| **Dermnet** (A73 am. 2) | **W-F1 0.619** (AUROC 0.944, BACC 0.586), Suppl. Data Table 11, PDF p. 10 | yes: `dermnet.csv` train 12,484 / val 3,073 / test 4,002, 23 classes | (c) met by the author's own acceptance of the Kaggle terms (A73 am. 2); the machine accepted nothing and used PanDerm's archive file (public Drive link), not Kaggle | **4,002** | not excluded | **qualifies (am. 2)** |
| **HIBA** | **AUROC 0.948** (W-F1 0.928, BACC 0.810), Suppl. Data Table 4, PDF p. 3 | yes: `hiba.csv` train 1,063 / val 238 / test 334 | ISIC archive, CC-BY, no account | **334** | not excluded | **qualifies** |
| **MSKCC** | **AUROC 0.761** (W-F1 0.737, BACC 0.653), Suppl. Data Table 4, PDF p. 3 | yes: `mskcc.csv` train 6,189 / val 1,131 / test 1,664 | ISIC archive, CC-0, no account | **1,664** | not excluded (see overlap) | **qualifies** |
| **PATCH16** | **W-F1 0.903** (AUROC 0.994, BACC 0.879), Suppl. Data Table 4, PDF p. 3 | yes: `patch.csv` train 22,373 / val 5,666 / test 12,354 | heiDATA doi:10.11588/data/7QCR8S, CC BY 4.0, unrestricted files, no account | **12,354** | not excluded | **qualifies** |

**Note on (c).** The archive's Drive copies download without an account. The binding P1 rule, however, says datasets needing an
account or a licence acceptance are skipped, "mirrors" included (its examples: Derm7pt and Fitzpatrick17k mirrors). (c) is therefore
read as: the dataset's own source needs no account and no licence acceptance. On that reading DDI and Derm7pt are excluded and listed, and their
archive files were not downloaded. **Dermnet was added by A73 amendment 2** (2026-12-17, the author's decision, before any Step 3 choice,
gate or score): the author accepted the Kaggle Dermnet terms with their own account. Licence note: DermNet NZ owns the images; use is
non-commercial academic research, with attribution.

## Qualifying datasets: protocol (fixed now)

**Data.** The archive's CSV, images and split, unchanged.
- Binary label: `binary_label` (melanoma vs other) for HIBA and MSKCC.
- PATCH16: `label`, 16 classes.
- Dermnet: `label`, 23 classes. No patient or lesion ids: **image-level** paired bootstrap (each CSV row is a unit).
- Bootstrap clusters:
  - HIBA and MSKCC: `patient_id`.
  - PATCH16: the slide number `ws_<n>` in the file name (117 groups). It is not known whether numbers repeat across classes, so
    grouping by the number alone is the conservative choice.

**Gate.** PanDerm's `linear_eval.py`, unmodified, with PanDerm_Large_LP and the released checkpoint, run as in their
`script/lp_reproduce.sh` for each dataset: `nb_classes` 2 / 2 / 16 / 23 (HIBA / MSKCC / PATCH16 / Dermnet), `percent_data` 1.0, their CSV and image root. The batch size
is 256, as in E6; it is engineering only, since features are extracted in eval mode. The gate passes when the result is within 0.05
of the published value on the headline metric.

**DermLIP.** Derm1M publishes linear-probe values only for HAM, F17K, PAD and Daffodil, so no DermLIP comparator is run here.

**DermFM-Zero-Open.** Its official `linear_eval.py` is run on the same split and reported beside the results, never as a verdict.

**Primary (Amendment 1).** vF-img vs the PanDerm-L probe on the headline metric. The comparison uses the probe's saved test
predictions from the gate run.
- vF-img settings: α and C chosen on the archive's validation split, fitted on its training split, by the headline metric. The grid
  and tie rule are those in `results/final/frozen.json`.
- No dataset ships artifact flags, so LEACE erases nothing here.
- The chosen settings are written to `results/final/step3_choices.json` and pushed before any test score.
- Paired bootstrap at the cluster level: 10,000 draws, seed 20261215.
- ~~**Beaten** = gate passed, Δ > 0 and Holm-adjusted p < 0.05.~~ Superseded by A73 amendment 6 (2026-12-17, before any
  vF-img-PD output): **beaten** = the dataset's gate passed and the lower end of the **Bonferroni-adjusted** paired-bootstrap
  percentile interval (percentiles 2.5/k and 100 − 2.5/k; k = primary comparisons with a passed gate, here 4: the 0.625th and
  99.375th) is above 0. The family is 4 datasets (HIBA, MSKCC, PATCH16, Dermnet; A73 am. 2) × 1 strong-venue comparator (PanDerm-L).
  Reported beside each row and never used for the verdict: the ordinary 95 % interval, the raw two-sided bootstrap p (2 × the
  smaller tail share; "< 1e-4" when no draw lies at or below 0), the Holm-adjusted p, the tail counts and the number of usable draws.
  A whole-benchmark claim requires all four datasets. Under A73 amendment 5 the model compared is vF-img-PD (PanDerm-L only;
  `scripts/replication/final/vfpd.py`), not vF-img.

**Secondary (Amendment 1).** HIBA and MSKCC have metadata; PATCH16 and Dermnet have none.
- vF vs PanDerm-L + M, labelled "image + metadata vs probe + metadata". PanDerm-L + M uses the PanDerm-L LP feature (their LP
  encoder) plus M, the BlockProbe head, and C chosen on validation by the headline metric over {0.3, 1, 3, 10, 30}.
- Holm over its own family of 2. DermFM-Zero-Open + M is reported beside. (Not run: vF was removed from Step 3 by A73 amendment 5.)
- M fields (label-free):
  - HIBA: age_approx, anatom_site_general, sex, family_hx_mm, personal_hx_mm, dermoscopic_type, image_type.
  - MSKCC: the same, plus clin_size_long_diam_mm.
  - Excluded as label-related: diagnosis, benign_malignant, diagnosis_confirm_type, mel_* fields, melanocytic, nevus_type.
  - Also excluded: ids, attribution, licence, acquisition_day.
- The encoding is v19's: one-hot categoricals including missing; numerics with a missing flag.

**Lesion block L.** Masks come from the shared lesion U-Net, with P27's procedure. That U-Net was trained on HAM10000 and ISIC 2018
Task 1 masks; it uses no diagnosis labels. On PATCH16 (tissue patches, no lesion) the same fixed pipeline is applied unchanged. An
empty mask falls back to the full frame, as in P27.

## Facts recorded before scoring (reported with the results)

- **Shared patients and slides across the archive splits:**
  - HIBA: 239 of 628 patients appear in more than one split.
  - MSKCC: 388 of 5,551 patients.
  - PATCH16: 78 of 117 slide numbers.
  - The splits are used as published, which may inflate every model's score.
- **MSKCC overlap with images used earlier in this project:**
  - 1,726 MSKCC images are among the 2,594 ISIC 2018 Task 1/2 images, the source of the ISIC 2018 trap sets.
  - 1,907 are in the ISIC 2019 training set.
  - HIBA has no overlap with either.
  - Reported (not a verdict): the vF-img vs PanDerm-L contrast on MSKCC test images outside both sets.
- **Pretraining overlap:** DermFM-Zero, PanDerm and DermLIP were pretrained on large public collections that may include ISIC-archive
  images (MSKCC, HIBA). This affects both sides of each comparison.

- **Dermnet archive quirk (recorded 2026-12-17, before any Step 3 choice, gate or score).**
  - The archive flattened the class folders into one `images/` folder. 698 file names occur on two CSV rows (1,401 rows); 433 of
    them carry two different labels. Both rows read the single file of that name, in PanDerm's own evaluation as here.
  - 449 test rows have a duplicated name. 397 test rows read a file that also labels a training or validation row.
  - The split and rows are used as published (A73 am. 2). Each CSV row is one unit. Predictions from their code are aligned to rows
    by position, with the file-name sequence checked.
  - Reported (not a verdict): the vF-img vs PanDerm-L contrast on test rows whose file name occurs once in the CSV.
