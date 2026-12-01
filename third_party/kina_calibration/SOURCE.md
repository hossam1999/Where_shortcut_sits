# P11 — Kina & Petersen, "Prevalence calibration as shortcut mitigation" (MICCAI 2026 MLMI workshop; arXiv 2609.07922v1) — A62

## Code (pinned, recorded 2026-12-01 before any P11 run; P11 machine = machine 4)
- https://github.com/Amineki6/calibration @ `f88bddbfcd0a1bad5ab317b43c3b5adb9c6b956a` (2026-11-12, "Merge pull request #2 from
  e-pet/logit-adjustment"). Local clone `/workspace/third_party/kina_calibration_upstream` (not committed). One branch (`main`),
  no releases, no issues; two merged PRs (#1 multiclass DatasetScoreMatchingLoss, #2 logit adjustment), code only.
- **Port patch: none needed (`port.patch` is empty).** Every path is a config override (`data_dir`, `csv_dir`, `features_dir`,
  `out_dir`) or the environment variable `MEDIMAGEINSIGHT_REPO` read by `model.py` / `dataset.py`; no source line is changed.
  W&B is disabled with their own `--no_wandb` flag.
- **Environment** `/workspace/envs/kina` (their `requirements.txt`, unpinned, resolved 2026-12-01, Python 3.10): torch 2.14.1+cu130,
  pytorch-lightning 2.6.6, transformers 5.20.2, optuna 5.1.0, scikit-learn 1.7.2; plus what the lion-ai MedImageInsight code
  imports (einops, timm 1.0.31, ftfy, fvcore, pyyaml, tenacity — the last added after the first extraction attempt failed at
  import, before any feature was computed; `mpi4py` and `ort_moe` are only imported by its distributed-training code and are not
  needed: one encoder forward pass verified, 480 × 480 input → 1,024-d L2-normalised feature).

## Encoder (MedImageInsight, as `model.py` loads it)
- Source used = the code's source: Hugging Face `lion-ai/MedImageInsights` @ `8b332dbcc542ca6b84b955269e547533960ab197`
  (2024-11-04) → `/workspace/models/MedImageInsights` (`MEDIMAGEINSIGHT_REPO`); `model.py` reads `2024.09.27/config.yaml`,
  `2024.09.27/vision_model/medimageinsigt-v1.0.0.pt` and the CLIP tokenizer.
- SHA-256: `vision_model/medimageinsigt-v1.0.0.pt` (2,464,060,700 B) **`5eeda63bf616a61664bc95b2c09d3b3d7125209e635678bd3f5f324e9bdb1414`**
  (= the Hugging Face LFS object id of `lion-ai/MedImageInsights`, and identical to the independent mirror
  `joortif/medimageinsights`); `config.yaml` `fb1ef53988b0128b4ef5ad829862cc80347cc8f4b009cdc70d8534f797c2851c`;
  tokenizer `vocab.json` `1cd0c84552bb5ac2d4ba3bc02da0a7c76da4b8cd4764e56a95b8ba6ef86b7a6c`, `merges.txt`
  `9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a`.
- **Microsoft's official release** is distributed through Azure AI Foundry (model catalog `MedImageInsight`, registry `azureml`),
  which requires an Azure account; `huggingface.co/microsoft/MedImageInsight` does not answer anonymously. **Not reachable from
  this machine → no comparison with the official weights**; the code's source is used (A62).

## Released trained models (A62 addendum)
Searched 2026-12-01: the repository (README, `runs.txt` = names of the authors' internal run folders, no files), releases (none),
issues and PRs (none / two code PRs), branches (`main` only), the author's other GitHub repositories, Hugging Face (searches
"kina calibration", "prevalence calibration", "Amineki6", "drain shortcut", author `Amineki6`: nothing), arXiv 2609.07922 (no
supplementary checkpoint link). **No trained P11 model is released** → no descriptive checkpoint check.

## What their code does (file:line @ f88bddb)
- Optuna: `optimization.py` `GPSampler()` (unseeded), direction maximize for fairness, minimize for BCE; `train.py:545–571`
  objective calls `run_lightning_training` **without `run_name` → no test loop inside trials** (`train.py:389–409`); trial
  checkpoints are deleted after each trial.
- Final runs: `train.py:453–475`, seed = `config.seed + i` (42…51 for 10 runs), best-validation checkpoint
  (`select_chkpt_on`) tested on both test sets; checkpoints kept under `<study>/final_evaluation/checkpoints/`.
- Test sets: `dataset.py:192–218` rebuild pure sets from the two CSVs (aligned: Pneumothorax = Drain; misaligned: ≠), 50 each.
- Per-image test scores are not written by their code (`lightning_module.py:361–417` keeps label/prob/drain without ids); we score
  each kept final checkpoint per image with their own module on the cached features and assert equality with their logged metrics.
