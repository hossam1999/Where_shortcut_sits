# Where the shortcut sits: code

Code to reproduce the numbers in *Where the shortcut sits: artifact location during training changes the protection offered by lesion masking in skin lesion classification* (Hossam E. Elkady, Nagia Ghanem, Samia Hafez).

This repository holds code only. It has no images, results, predictions, features or model weights.

## Where each analysis is

Study folders are in `scripts/replication/extensions/` unless a full path is given.

| Analysis in the article | Code |
|---|---|
| Disc inside or outside the lesion: BCN20000, PAD-UFES-20, HAM10000 | `scripts/replication/final/ablate.py` (`bcn`, `pad`, `ham_am16`) |
| Disc: HIBA, and the excluded second cohort | `loc_confirm/`, `mskcc_diagnosis/` |
| Natural hair, ISIC 2019 | `hair_location/`, `hair_specific/` |
| Other encoders (DermLIP, DINOv2) | `encoder_location/` |
| Mask against whole image on the same features | `matched_whole/`, `gain_by_position/`, `changed_position/` |
| Five disc assignments, weaker links, disc without a link | `final_checks/`, `last_checks/`, `assignments_crossed/` |
| Full method (T4) and its training steps | `a7_a8_pad/`, `x1_followup/` |
| ISIC 2018 trap sets and CPT | `cpt/`, `same_encoder/`, `retune_isic/`, `isic_matched/`, `closeout/` |
| ISIC 2019 trap sets | `natural19/`, `copies_isic2019/`, `retune_isic/` |
| Reweighted method (T5) | `combined_method/` |
| PanDerm's standard classifier | `panderm_loc/` |
| Our methods on the test of each published article | `own_tests/` (EPVT, DISC, CPT), `combined_method/` (CBDebug, PanDerm), `isic_matched/` |
| Training on ISIC 2019, test on other collections | `external_benchmark/` |
| Nine diagnoses, BCN20000 | `final_outputs/fo_bcn.py`, `scripts/extensions/multiclass_final/` |
| Accuracy at thresholds, calibration, test populations | `final_outputs/`, `marked_sensitivity/` |
| Earlier hair analyses | `scripts/run_spec_e13.py`, `scripts/run_transplant.py`, `scripts/run_finetune_spec.py` |
| Artifacts in ISIC 2019 | `scripts/replication/isic2019_artifacts/audit.py` |

`src/wtss/` is the shared package: disc placement, masks, trap environments, bootstrap. The other folders in `scripts/` hold modules that the studies import.

Names in the code: `A1` lesion mask, `B1` whole image with the same features, `T4` full method, `T5` reweighted method, `N0` plain classifier, `T4-9-Z` nine diagnoses, `WZ` its control. Labels such as `A74` are study numbers. `*` marks results on images that had been used before.

## Install

Python 3.12.

```bash
pip install -r requirements.txt && pip install -e .
```

## Tests

The tests use synthetic data and need no download:

```bash
for d in tests/extensions/*/; do python -m pytest -q "$d"; done
```

Run each folder by itself, because several have files of the same name. Tests that need data, weights or saved results are skipped. `test_p4_ref_threads.py` needs six CPU cores. The tests create an empty folder `/workspace/data/final`.

## Data and models

Download these from their sources and accept their terms there.

| Item | Source |
|---|---|
| BCN20000, HIBA, MSKCC, ISIC 2018 and 2019 | ISIC Archive and ISIC challenge pages |
| HAM10000 images and lesion masks | Harvard Dataverse, doi:10.7910/DVN/DBW86T |
| PAD-UFES-20 | Mendeley Data, doi:10.17632/zr7vgbcyr2 |
| Hair and ruler masks for ISIC 2019 | Scholars' Mine, doi:10.71674/man1-qa33 |
| ISIC trap sets | github.com/alceubissoto/debiasing-skin |
| PanDerm-L weights, splits and evaluation code | the PanDerm authors' repository |
| DermLIP weights | Hugging Face, `redlessone/DermLIP_PanDerm-base-w-PubMed-256` (needs access) |
| DINOv2 weights | the DINOv2 authors' repository |

## Running a study

Create `/workspace/data/final` first. The scripts expect data under `/workspace/data` and other authors' repositories under `/workspace/third_party`; the exact paths are at the top of each file. Every study prepares the inputs, chooses the settings on training and validation images, freezes them, scores the test images once and writes the tables. For example, for HIBA:

```bash
cd scripts/replication/extensions/loc_confirm
python lc_prep.py table HIBA && python lc_prep.py regroup HIBA && python lc_prep.py masks HIBA && python lc_prep.py place HIBA && python lc_prep.py feats HIBA
for k in 0 1 2 3 4; do python lc_fit.py select HIBA $k; done
python lc_fit.py freeze
python lc_score.py HIBA
python lc_report.py stats HIBA && python lc_report.py write
```

- Some studies read the saved settings or scores of earlier ones. Run `ablate.py`, `a7_a8_pad`, `x1_followup` and `loc_confirm` first.
- The chosen settings are listed in the article's additional file.
- Lesion masks come from a U-Net trained with `scripts/data/train_lesion_unet.py`.
- Feature extraction needs a GPU. The classifiers run on a CPU.

## What this repository cannot reproduce by itself

- Results of other authors' methods (CBDebug, DISC, EPVT and PanDerm's own classifier). Their code is in their own repositories. Scripts here read the scores that those runs produce.
- The check that excluded duplicate images from the nine-diagnosis test, and the comparison of the losses of its two models when the disc is added. They were computed with separate scripts that are not included.

The code was prepared for release: comments were shortened, and checks tied to the authors' internal files were removed. The calculations are the same.

## Licence

MIT, see `LICENSE`. Data and model weights keep the licences of their providers.
