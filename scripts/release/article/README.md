# Where the shortcut sits: code

Code for the article *Where the shortcut sits: artifact location during training changes the protection offered by lesion masking in skin lesion classification* (Hossam E. Elkady, Nagia Ghanem, Samia Hafez).

The article asks one question: a classifier may learn an artifact (a disc, hair, a ruler) instead of the lesion. Does masking everything outside the lesion prevent this? It does when the artifact lay outside the lesion during training. It does not when the artifact lay inside.

This repository contains the analysis code, its tests and the registered protocols. It contains **no images, results, predictions, features or model weights**.

## Where each analysis is

Study folders are in `scripts/replication/extensions/`, protocols in `docs/extensions/`.

| Analysis in the article | Code | Protocol |
|---|---|---|
| Disc inside or outside the lesion: BCN20000, PAD-UFES-20, HAM10000 | `scripts/replication/final/ablate.py` (`bcn`, `pad`, `ham_am16`) | `docs/PREREGISTRATION_VF.md` |
| Disc: HIBA, registered test | `loc_confirm/` | `loc_confirm_20261222/` |
| Natural hair, ISIC 2019 | `hair_location/`, `hair_specific/` | `hair_location_20261223/` |
| Other encoders (DermLIP, DINOv2) | `encoder_location/` | `encoder_location_20261223/` |
| Mask against whole image on equal features | `matched_whole/`, `gain_by_position/`, `changed_position/` | `matched_whole_20261224/`, `final_checks_20261223/` |
| Five disc assignments, weaker links, disc without a link | `final_checks/`, `last_checks/`, `assignments_crossed/` | `final_checks_20261223/`, `last_checks_20261224/` |
| Full method (T4) and its training steps | `a7_a8_pad/`, `x1_followup/`, `x2/`, `x2_final/` | same names in `docs/extensions/` |
| ISIC 2018 trap sets and CPT | `cpt/`, `same_encoder/`, `retune_isic/` | `cpt_20261222/`, `same_encoder_20261222/`, `retune_isic_20261224/` |
| ISIC 2019 trap sets | `natural19/`, `copies_isic2019/`, `retune_isic/` | `natural19_20261222/`, `retune_isic_20261224/` |
| Reweighted method (T5) | `combined_method/` | `combined_method_20261223/` |
| PanDerm's standard classifier | `panderm_loc/` | `panderm_loc_20261222/` |
| External benchmark | `external_benchmark/` | `external_benchmark_20261224/` |
| Nine diagnoses, BCN20000 | `scripts/extensions/multiclass_final/`, `final_outputs/fo_bcn.py` | `multiclass_final/registrations/` |
| Accuracy at thresholds, calibration, populations | `final_outputs/`, `marked_sensitivity/` | `final_outputs_20261223/` |
| Check of the excluded second cohort (MSKCC) | `mskcc_diagnosis/` | `encoder_location_20261223/` (addendum 1) |
| Earlier hair analyses: first, matched and pasted designs | `scripts/run_spec_e13.py`, `scripts/run_transplant.py` | `docs/PREREGISTRATION_ISIC2019_TRAPS.md`, `_REVIEW2.md`, `_REVIEW3.md` |

`src/wtss/` is the shared package: disc placement, masks, trap environments, bootstrap. The other folders in `scripts/` are earlier project modules that the studies import.

Short names in the code: `A1` lesion mask, `B1` whole image with the same features, `T4` full method, `T5` reweighted method, `N0` plain classifier, `T4-9-Z` nine diagnoses. "Inside" and "outside" give the position of the mark relative to the lesion.

## Protocols

`PROTOCOLS.md` lists every protocol with its dates. The files are exact copies, including planned tests that failed, data that were later excluded, and a data set (MILK10k) that the article does not use.

## Install

Python 3.12.

```bash
pip install -r requirements.txt && pip install -e .
```

## Tests

The tests use synthetic data and need no download. Run each folder by itself, because several have files of the same name:

```bash
for d in tests/extensions/*/; do python -m pytest -q "$d"; done
```

Tests that need saved results, model weights or another repository are skipped, and pytest names the missing file (`-rs`). The tests create an empty folder `/workspace/data/final`, so they need the right to write there. One test of thread limits (`test_p4_ref_threads.py`, six threads) needs at least six CPU cores. One test file that reads an old commit of the private repository was left out.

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

The scripts are kept as they were run. Before the first run, create `/workspace/data/final`. The scripts expect data under `/workspace/data` and other authors' repositories under `/workspace/third_party`; the exact paths are at the top of each file. Every study has the same order, for example for HIBA:

```bash
cd scripts/replication/extensions/loc_confirm
python lc_prep.py table HIBA && python lc_prep.py regroup HIBA && python lc_prep.py masks HIBA && python lc_prep.py place HIBA && python lc_prep.py feats HIBA
for k in 0 1 2 3 4; do python lc_fit.py select HIBA $k; done
python lc_fit.py freeze        # settings are fixed here
python lc_score.py HIBA        # the test images are scored once
python lc_report.py stats HIBA && python lc_report.py write
```

`lc_score.py` and the scoring steps of the other studies refuse to run until the frozen settings file has been committed and pushed. Set the variable `BRANCH` in `loc_confirm/lc.py`, `cpt/cp_core.py` and `a7_a8_pad/run.py` to your own branch.

The lesion masks come from a U-Net trained with `scripts/data/train_lesion_unet.py`. Feature extraction needs a GPU. The classifiers run on a CPU.

## What is not here

- Code written by other authors. Where a study runs it, the script calls the original repository.
- Our port of CBDebug and our ports of other authors' training code. Some project modules name them. Please use the original repositories.
- Results. The tables are in the article and its additional files.

## Licence

To be added by the authors. Until then, all rights are reserved.
