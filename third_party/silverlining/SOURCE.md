# P9 — SilverLining (Unnikrishnan, Brudno, McIntosh, WACV 2026) — A47

## Code and paper (pinned, recorded 2026-11-29 before any SilverLining run)
- Code: https://github.com/theidentity/SilverLining_WACV2026 @ `785feb60feadd775ac7720256252aaeeed6087b4` (HEAD, 2025-09-20).
  Local `/workspace/third_party/silverlining`.
- Paper: CVF open access WACV 2026, pp. 1294–1303 (main, 10 pages) and the 3-page supplement
  (`Unnikrishnan_SilverLining_Data-First_Mitigation_WACV_2026_supplemental.pdf`).
- Data: PneumoniaMNIST (MedMNIST+, zenodo 10519652): `pneumoniamnist_224.npz` (MD5 d6a3c71de1b945ea11211b03746c1fe1) — train
  4,708 (1,214 normal / 3,494 pneumonia), val 524 (135 / 389), test 624 (234 / 390); 28-px file kept for reference
  (MD5 28209eda62fecd6e6a2d98b1501bb15f). The release leaves `PNU_DIR` empty (`constants.py:3`).
- Environment: `/workspace/envs/silverlining`, their tested versions (README: Python 3.12.3, torch 2.3.0, torchvision 0.18.0):
  Python 3.12.16, torch 2.3.0+cu121, torchvision 0.18.0, torchmetrics 1.9.0, numpy 1.26.4, IPython (imported by
  `engine/utils.py`). Their ResNet-18 is fetched with `torch.hub` from `pytorch/vision v0.10.0`.

## Settings: paper vs released code
| setting | paper | released code (file:line) | used (paper wins) |
|---|---|---|---|
| image size | 224 × 224 (Supp. Table 4; Supp. A) | 224 (`engine/z6_silver_lining.py:25` `img_sz=224`) | 224 (`pneumoniamnist_224.npz`) |
| patch size (debiaser) | **14** (Supp. Table 4, Pneumonia) | **7** (`z6_silver_lining.py:25`) | 14 (`paper_settings.patch`, pending confirmation) |
| K spatial | 1/128 (Supp. Table 4, 5) | 1/128 (`train.py:76`) | 1/128 |
| K spectral | **1/256** (Supp. Table 4) | **1/128** (`train.py:77`) | 1/256 (`--k_spectral 1/256`) |
| β spectral blending ("retain 95 %") | **0.95** (Supp. B.1) | `alpha` **0.50** (`train.py:78`; weight on the original patch, `engine/slvr_utils.py:132`) | `--alpha 0.95` |
| epochs | **20** (Supp. A: "training for 20 epochs") | **15** (`train.py:31`) | 20 (`--num_epochs 20`) |
| early stopping | not stated | `early_stop` 15 epochs (`train.py:32`; `base_classifier.py:191`) | code |
| optimiser, lr, schedule | not stated ("complete configuration files are available in our codebase", Supp. B.4 — they are not) | AdamW lr 1e-3 (`train.py:30`, `base_classifier.py:93`), ReduceLROnPlateau patience 5 ×0.1 (`train.py:33`, `base_classifier.py:94`) | code |
| batch size | not stated | 64 (`train.py:34`) | code |
| backbone | ResNet-18 (p. 3) | ResNet-18, `pretrained=False` (`train.py:26`, `base_classifier.py:86`) | code (random init) |
| augmentation | none stated for SilverLining (Supp. C compares augmentations as alternatives) | `augment=False` (`base_classifier.py:54`) | none |
| model selection | not stated | best validation `auc_ub` = AUROC on the validation images **without** a shortcut (`base_classifier.py:172–175`, `auc_metrics.py:80–81`) | code |
| seeds | "3 runs" (Table 1) | `--seed` default 10 (`train.py:16`) | 3 seeds — values to be fixed by the author |
| training set size | "10,000 images" (Supp. A, cost table) | PneumoniaMNIST train split, 4,708 images | 4,708 (the dataset; the 10,000 is not reproducible from the code) |

**Benchmark as coded** (`dataloaders/pnu_dataset.py`): training 95 % of images carry the setting's shortcut (`r1 = .95`,
line 217; bias labels permuted with seed 42 over the whole split, lines 129–133, so the per-class rate is ≈ 95 %);
`spatial` = white "R" top-left for class 0, "L" top-right for class 1, font DejaVuSans, size = side // 10, padding side // 10
(lines 146–163); `spectral` = pixel values × 1.1 (class 0) / × 0.9 (class 1), clipped (lines 165–175); `both` = spatial then
spectral. **Validation** (line 236): 50 % with the **same-class** shortcut, 50 % clean (`counter_bias=False`) — not the
opposite-class shortcut as A47's benchmark line says. **Counter test** (line 238): the same 50 / 50 split of the 624 test images
with the shortcut of the **opposite** class (`counter_bias=True`, line 144). **Table 1 "Counter-Shortcut AUC"** = `auc_b<k>` on
`test_counter` (AUROC on the counter-shortcut half only, `auc_metrics.py:73–78`): our 1-epoch ERM smoke run gives `auc_b1`
0.052 vs Table 1 ERM 0.02, while `auc_all` (all 624) is 0.483.

**Pipeline** (`train.py`, `engine/z6_silver_lining.py`): per variant, (1) train the patch-attention debiaser
(`--algo slvr_<v>_db --task train`), (2) write cleaned copies of train / valid / test / test_counter (`--task clean_dls`),
(3) train ERM on the cleaned data (`--algo slvr_<v>_erm --task train`, which then scores test and test_counter). SLVR (Both)
= `slvr_spectral_then_spatial`, which first needs the spectral variant's cleaned data. Table 1 reports all three variants
in all three settings.

## Port (`third_party/silverlining/port.patch`; code does not run as released)
- `constants.py`: `PNU_DIR`, `CHKPT_PATH` from `SLVR_PNU_DIR`, `SLVR_CHKPT_PATH` (empty in the release).
- `engine/z6_silver_lining.py`, `z5_silver_lining.py`: `from dataloaders import xray_2cl_dataset, …` → module not in the
  release; import dropped (X-ray datasets only).
- `train.py`: `z4_data_level_interventions` imports `engine_miccai` (not in the release; MaskTune / LISA only) → guarded;
  `--in_channel` (read by `base_classifier.setup_model`, never defined) added, default 3 (the images are RGB-converted).
- `dataloaders/animals_dataset.py`: `from engine_miccai import utils` guarded (Animals only).
- `paper_settings.patch` (not applied until confirmed): `patch_size=7` → 14 for `pnu` (`z6_silver_lining.py:25`).

## Smoke tests (machine 3, 2026-11-29; seed 10; 1 epoch; not results)
- ERM `pnu_spatial`: 88 s end to end; test_counter `auc_b1` 0.052, `auc_ub` 0.914.
- SLVR (Spatial) `pnu_spatial`: debiaser with the released patch 7 **runs out of memory** on 16 GB (1,024 patches per image × 64
  through ResNet-18); with the paper's patch 14: 1 epoch 1.8 min, peak 12.8 GB; cleaning 4 splits ≈ 3 min; ERM on cleaned data
  1 epoch: test_counter `auc_b1` 0.743.
