# P9 — `third_party/silverlining/port.patch`, line by line (A57 item 2; machine 5)

SilverLining @ `785feb60feadd775ac7720256252aaeeed6087b4`. The patch has 81 lines and changes 5 files. Every change is listed.

| # | file (hunk) | released line(s) | ported line(s) | why | touches the method? |
|---|---|---|---|---|---|
| 1 | `constants.py` @1 | `CHKPT_PATH = ''` | `CHKPT_PATH = os.environ.get('SLVR_CHKPT_PATH', '')` (+ `import os`, a comment) | the release leaves the checkpoint root empty | no: output directory only |
| 2 | `constants.py` @1 | `PNU_DIR = ''` | `PNU_DIR = os.environ.get('SLVR_PNU_DIR', '')` | the release leaves the PneumoniaMNIST path empty | no: input file path only (MD5 checked) |
| 3 | `dataloaders/animals_dataset.py` @11 | `from engine_miccai import utils` | `try: from engine_miccai import utils` / `except ImportError: utils = None` | `engine_miccai` is not in the release; `base_classifier.py` imports this module at top level, so nothing runs without the guard | no: the Animals dataset only; `utils` from `engine_miccai` is never reached on the PneumoniaMNIST path |
| 4 | `engine/z5_silver_lining.py` @10 | `from dataloaders import xray_2cl_dataset,pnu_dataset,animals_dataset` | `from dataloaders import pnu_dataset,animals_dataset` | `xray_2cl_dataset` is not in the release | no: `z5` is not imported by `train.py`; `xray_2cl_dataset` is referenced nowhere else in the repository (grep) |
| 5 | `engine/z6_silver_lining.py` @10 | same import as #4 | same as #4 | same as #4 | no: `xray_2cl_dataset` is never used in `z6` (grep: the import line is its only occurrence in the repository); the debiasers, cleaning (`slvr_utils`), memmaps and `Slvr_ERM` are untouched |
| 6 | `train.py` @3 | `from engine import z4_data_level_interventions` | `try: … except ImportError: z4_data_level_interventions = None` | `z4` imports `engine_miccai` (not in the release) | no: `z4` serves only `--algo masktune` and `--algo lisa`, never called for `erm` / `slvr_*` |
| 7 | `train.py` @24 | — | `parser.add_argument('--in_channel',type=int,default=3)` | `base_classifier.setup_model` reads `args.in_channel`, which the release never defines (AttributeError) | no: 3 is the only value that runs (their loader converts every image to RGB; the debiaser hard-codes `in_channel=3`) |

**Statement:** none of the seven changes touches the method — not the debiaser (`networks_bias.BiasLearner`), its training
(`SpatialDebiaser` / `SpectralDebiaser` / `SpectralThenSpatialDebiaser.forward`), the top-k selection (`get_top_k`), the cleaning
(`slvr_utils.perform_spatial_debiasing` / `perform_spectral_debiasing` / `process_patches`), the cached cleaned data
(`dl_utils.MemmappedDataset`), the classifier trained on cleaned data (`Slvr_ERM`, `ERMClassifier`), the benchmark
(`pnu_dataset.py`), the metric (`auc_metrics.py`), the selection rule (best clean-validation `auc_ub`) or any hyperparameter. They are
two paths, three guards around modules the release does not contain, and one command-line argument the release reads but never
defines (default = the only working value).

Separate patches, never applied to the released-defaults runs: `paper_settings.patch` (patch 7 → 14, A49 configuration),
`paper_cleaning.patch` (A52 paper-version cleaning, active only with `SLVR_PAPER_CLEAN=1`), `location_variant.patch` (letters at
the template lung centroids, active only for `--dataset pnu_spatial_loc`; the three original settings are pixel-identical with and
without it — re-verified on machine 5 for every image of fit / val / test_counter).

Environment note (machine 5): their import chain also needs modules SOURCE.md did not list (`cv2` in `engine/utils.py`;
`albumentations` via `base_classifier.py` → `xray_dataloaders.py`); they were installed, not patched around.
