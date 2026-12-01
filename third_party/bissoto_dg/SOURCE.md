# P12 — Bissoto, Barata, Valle, Avila, "Artifact-Based Domain Generalization of Skin Lesion Models" (ECCV 2022 Workshops; A63-P12)

- **Paper:** ISIC Skin Image Analysis Workshop @ ECCV 2022, LNCS, doi 10.1007/978-3-031-25069-9_10; arXiv 2208.09756v1 (read in full,
  2026-12-01; local copy, not committed). Target: Table 3 (training bias = 1), "GroupDRO (Ours)" 0.68 (gate), "Full Pipeline (Ours)"
  0.74 (secondary; NoiseCrop).
- **Code:** github.com/alceubissoto/artifact-generalization-skin @ `54b20fbcd53524616f64bb5b9237eebc2cb270b8` (HEAD, 2022-10-21; no
  issues, no forks, no licence file). Unmodified clone `/workspace/third_party/bissoto_ag` (also the source of the trap sets used by
  P4/P6); ported copy `/workspace/third_party/bissoto_dg` = clone + `port.patch` (not committed).
- **Port (`port.patch`; CRLF line endings of their files kept):** (1) path of the artifact annotations → `$BISSOTO_ROOT`
  (`data/skin_dataset.py`); (2) DataLoader workers from `$BISSOTO_WORKERS` (engineering; 24 here, theirs 4 / 8); (3) the OOD block of
  `train.py` (PH2, Derm7pt, PAD-UFES-20; not on the machine, not part of the target) runs only with `BISSOTO_OOD=1`; (4) logging
  only: the 50-replica test pass's per-replica probabilities are written to `$BISSOTO_DUMP`. Images: `cfg.root_dir` → a 512-px copy
  (`scripts/replication/p12_make512.py`: shorter side 512, bicubic, JPEG q95, `<id>.jpeg`) because their default folder is
  `isic-archive-512` with `.jpeg` files (`data/data.py:24`); their exact resizing rule is not released.
- **Environment:** `/workspace/envs/bissoto` (Python 3.10) = the PLDG environment's packages (torch 2.11.0+cu128, torchvision 0.26.0,
  numpy 1.26.4, pandas 1.5.3, scikit-learn 1.2.1; via a `.pth` link, no copy) + sacred 0.8.7, pretrainedmodels 0.7.4,
  pytorch_transformers 1.2.0 (imported by their data module; installed without dependencies, plus their light dependencies).
- **Command:** `scripts/replication/p12_run.sh <k>` = `run.sh`'s GroupDRO line with its arguments (lr 1e-4, wd 0.01, batch 128,
  GroupDRO, reweight, alpha 0.01, gamma 0.1, adjustment 0, ResNet-50 pretrained, 100 epochs, patience 22 = their default), seed = k,
  trap set bias 1 split k. Their `exp_name` string in `run.sh` (`…wd0.0001_lr0.001…`) contradicts the arguments; the arguments run.
- **Code facts recorded:** SGD momentum 0.9 (`train.py:155-158`); mixed precision via `torch.cuda.amp` in their training loop;
  validation and test use the random training transform (`get_transform_skin(False)` = augmentation); the test pass uses 50 replicas
  per image (`AugmentOnTest`) and its AUC is computed over all replica predictions (`run_epoch`); best-validation checkpoint
  (`val_auc > best`) is reloaded for the test (`train.py:269-270`). NoiseCrop (§3.3) is not in the code.
