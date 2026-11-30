# P6b — PLDG (Yan et al., IEEE TMI 44(1):348–360, 2025; arXiv 2401.03002) — A44, A45

## Code (pinned, recorded 2026-11-29 before any PLDG run)
- PLDG: https://github.com/SiyuanYan1/PLDG @ `1dd999924e72e98b277fcbbd145e69db07993e13` (2025-10-17). Local `/workspace/third_party/pldg`.
- EPVT (shared data grouping): https://github.com/SiyuanYan1/EPVT @ `8d46593a091ad41c92508e1569a108953cacfb31`, with
  `third_party/epvt/paths_port.patch` and `mixup_eq3.patch` applied.
- Trap sets: https://github.com/alceubissoto/artifact-generalization-skin @ `54b20fbcd53524616f64bb5b9237eebc2cb270b8`.
- Environment (machine 3): `/workspace/envs/pldg`, Python 3.10.22, torch 2.11.0+cu128, torchvision 0.26.0, **timm 0.4.12 as
  theirs**, numpy 1.26.4, pandas 1.5.3, **scikit-learn 1.2.1** (their `requirements.txt` pins 1.3.2 together with
  imbalanced-learn 0.10.1, which cannot import under 1.3.x (`_MissingValues`); 1.2.1 is P6's EPVT version), imbalanced-learn
  0.10.1, wilds 2.0.0, TorchSnooper 0.8, wandb (`WANDB_MODE=disabled`). `tsne==0.3.1` does not build on Python 3.10 (see port).

## What the released skin trainer does (`domainbed/scripts/train_latent_epvt.py`, file:line at the pinned commit)
- **Epoch unit:** `steps_per_epoch = int(len(dataset) / hparams['batch_size'])` (lines 174, 200), i.e. one pass over the whole
  pooled training set at batch 130 (one `InfiniteDataLoader` over all five domain folders, `dataloader.py:9–22`; not EPVT's
  `int(min |domain| / 26)`). Bias 1 split 1: int(12,359 / 130) = **95 steps per epoch → 100 epochs = 9,500 steps (+1 final
  evaluation, `--steps 9501`)**; bias 0.9 split 1: int(12,382 / 130) = **95 → 9,501**.
- **Patience unit:** one validation evaluation per epoch (`step % steps_per_epoch == 0`, line 248); `patience -= 1` per
  evaluation without improvement (lines 287–295). Released value `es_patience = 200` (line 196); paper 22 (p. 6) → set by
  `PLDG_PATIENCE=22` (port). Selection: best `val_roc` (ROC-AUC on `val_bias_<b>_1`, `>=`), checkpoint `<exp>.pkl` (line 290).
- **Prompt length:** `prompt_dim` 4 — README skin command (`README.md:110`, inside an HTML comment) and the registry default
  (`hparams_registry.py:133`); paper p. 6 "prompt length to 4" for melanoma.
- **Pseudo-domains:** `--num-clustering 4` (README:111); paper Fig. 4b / p. 8 "setting it to 4". K-means (sklearn, PCA 256) on
  the CLS token of encoder block index 1 (`clustering/domain_split.py:50–59`, `feature_map[1][:, 0, :]`). Note: the model is
  built with `dataset.num_domain = 5` (line 156; `datasets.py:199`), so 5 domain prompts exist and only 4 receive images.
- **Clustering epochs:** `if epoch==0 or epoch==10` (line 208): clustering at epochs **0 and 10**; the training iterator is only
  created inside this block (lines 216–218), so `--clustering True` is required for the trainer to run. **Paper differs:**
  "one-time clustering in the early epochs" (p. 4) and "we chose to cluster the CLS token from the layer 1 in epoch 5" (p. 9,
  Sec. IV-E). Not changed (A44 registers "clustering at epochs 0 and 10, as released"); raised with the author.
- **Training augmentation (correction of `third_party/epvt/SOURCE.md`, "PLDG skin path"):** the base dataset is built with
  `split='val'` (line 120, eval transform; used by the clustering pass, `domain_split.py:90`), but `my_dataloader`
  (`dataloader.py:15–16`) deep-copies it and calls `set_transform('train')`: the training batches **do** get EPVT's training
  transform (flips, RandomResizedCrop(224, 0.75–1), rotation 45°, ColorJitter(hue 0.1); `datasets.py:279–287`). A44's
  requirement ("EPVT's training transform is used") is met by the released code; no change.
- **Other hyper-parameters (README:110, paper p. 6):** AdamW, lr 5e-6 (backbone), lr_classifier 5e-5, weight decay 1e-2, wd_classifier
  1e-2, batch 130, lr_prompt 1e-3, lr_project 1e-4 (registry). `--use_domain_labels False` is parsed by `type=bool` as True
  (domain labels are loaded), but `Latent_EPVT.update` hard-codes `domain_labels=False` (`algorithms.py:3617`) and uses the
  cluster labels: label-free, as the paper describes.
- Quirk kept: after each clustering pass the network stays in `eval()` mode until the first `update` restores `train()`
  (`algorithms.py:3609–3612`), so the first step after clustering runs the 0.1 output dropout in eval mode.

## Port (`third_party/pldg/paths_port.patch`)
- `train_latent_epvt.py`: `eval_root`, `imfolder` → `PLDG_EVAL_ROOT` (Bissoto `trap_sets/`), `PLDG_IMFOLDER`
  (`$WTSS_DATA/epvt/isic2019_plain/`); `val/test_bias_0_1.csv` → `val/test_bias_<PLDG_SPLIT>.csv`; `es_patience` from
  `PLDG_PATIENCE` (default 200 = theirs).
- `networks.py`: activation checkpointing of the ViT-B/16 encoder blocks when `PLDG_GRAD_CKPT=1` (the EPVT port, with the
  condition `torch.is_grad_enabled()` instead of `blk.training`, because their clustering leaves the network in eval mode
  and the first update would otherwise run unchecked and run out of memory; the blocks have dropout 0, so train/eval mode
  does not change their output).
- `clustering/domain_split.py`: `from tsne import bh_sne` guarded (`tsne==0.3.1` does not build on Python 3.10; `bh_sne` is
  only called when `save_tsne=True`, hard-coded `False`).
- Data: `$WTSS_DATA/pldg/bias<b>_1/ISIC2019_train/{clean,dark_corner,gel_bubble,hair,ruler}` = symlinks to P6's grouped
  letter folders (`scripts/replication/p6_epvt_group.py`, unchanged). Counts: bias 1 split 1 train 12,359 (clean 3,197, dark
  corner 1,419, gel bubble 1,451, hair 5,942, ruler 350), val 2,059, test 6,181 (= `third_party/epvt/SOURCE.md`); bias 0.9
  split 1 train 12,382 (clean 3,148, dark corner 1,559, gel bubble 1,468, hair 5,821, ruler 386), val 2,063, test 6,154.

## Checks (machine 3, 2026-11-29; RTX 4060 Ti 16 GB)
- **Checkpointing** (`scripts/replication/p6b_pldg_ckpt_check.py`; 8 real bias-1 training images through their training
  transform, pseudo-domains 0–3, identical initial weights; both loss terms of `Latent_EPVT.update` before the optimiser
  step): losses identical (loss_dp 0.74794298, loss_a 0.70727009, loss_w 0.50572866; |Δ| 0); 159 gradient tensors, max
  relative difference 1.89e-5 — the same order as two plain runs against each other (1.33e-5: GPU non-determinism, not
  checkpointing). Peak memory of one update at batch 130: 4.93 GiB (without checkpointing the first update ran out of memory).
- **Smoke test** (bias 1 split 1, seed 0, 12 steps; then 96 steps for timing): clustering → training → validation runs end to
  end (epoch-0 val ROC-AUC 0.696, epoch-1 0.914 — not a result).
- **Timing:** 95 steps + one validation pass = 525 s (≈ 5.3 s/step, GPU 100 % busy, CPU 95 % idle) → ≈ 8.8 min per epoch,
  ≈ 14.6 h per 100-epoch run without early stopping; 10 runs ≤ ≈ 146 GPU-h (A44 asks the author above ≈ 15 GPU-h).

## Paper-code differences (machine 4, 2026-11-30; author accepted, A55; the released code is run unchanged)
Found by the domain-mixup fidelity check (`scripts/replication/p6b_pldg_mixup_check.py`; details in `docs/REPLICATION_STATUS.md`,
Machine 4 ~08:15 UTC). The mixup labels follow their own pairs (one `my_random_pairs_of_minibatches` call per step,
`algorithms.py:3543`; 0 / 130,000 mismatched rows; not EPVT's released d6 pattern). Two differences from the paper (p. 4, Eq. 2–4):
- **(a) Domain prompts assigned in loader order while the mixed images are re-ordered** (`algorithms.py:3510–3514`, `3543–3561`,
  `3568`): the prompt is not x_i's pseudo-domain in 74.5 % of rows and neither mixed image's in 51.6 % (4 equal clusters). EPVT's
  released code has the same mismatch, also after A36 (`docs/P6_EPVT_AUDIT.md` section 5).
- **(b) Leftover images of the larger pseudo-domain are mixed with themselves** (`misc.py:203–206`, `algorithms.py:3558–3559`):
  9.9 % of rows with 4 equal clusters, 33.7 % with 0.40/0.30/0.20/0.10; the paper mixes every image in each batch.
No prompt-fixed or "mix every image" variant is run (A55).
