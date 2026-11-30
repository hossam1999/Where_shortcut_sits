# P6b — why our PLDG is below its published trap-set value (machine 4, 2026-11-30; findings only, nothing changed)

Author's request: "search what there is a gap; read the paper and code, all branches, pull requests, comments". Our bias-1 runs so
far (`test_bias_1_1`, best-validation checkpoint): seeds 0–3 = 0.606, 0.562, 0.614, 0.573 (mean 0.589) vs the target 0.714 (PLDG
Fig. 8: ERM 65.3 digitised + 6.13). Our ERM 0.668 and EPVT 0.696 on the same test (P6) match their curves within the A38
tolerance, so the benchmark itself agrees with theirs; the gap is specific to PLDG. Seed 4 is still running; the A56 checklist
(`diagnostics.md`) follows the gate.

## Sources searched
- **GitHub `SiyuanYan1/PLDG`:** one branch (`main`), **no issues and no pull requests** (open or closed), 41 commits (2023-11-23 →
  2025-10-17): the code was uploaded in one commit (`6edf834`, 2023-11-28); every other commit edits the README/figures, except
  `e1db63e` (2023-11-28), which deletes `run1.sh` (finding 1); 4 forks — all at upstream commits
  (`1dd9999` ×2, `6141c3b`, `2c40d77`), no fork-only code. `SiyuanYan1/EPVT`: no trap-set script in source or bytecode.
- **PLDG paper** (arXiv 2401.03002 v1; Sec. III-A, III-B, IV-A, IV-E, IV-F, Fig. 8).
- **The repository's committed bytecode.** The first commit contains 55 `__pycache__/*.pyc` files (CPython 3.8). A `.pyc` header
  stores the size and modification time of the source it was compiled from, so it shows which code the authors last ran, and
  it contains scripts that were never released as source. Disassemblies: `checks/pyc/*.dis.txt`.

## Findings

### 1. The released skin trainer is not the trap-set trainer (strong evidence)
- `train_latent_epvt.cpython-38.pyc` was compiled from a **21,166-byte** source (2023-11-28 02:38), the released `.py` has
  **13,705 bytes**. Its strings show the compiled version is the **OOD-experiment** trainer: hard-coded `val_bias_0_1.csv` /
  `test_bias_0_1.csv` (bias 0, the OOD training setting) and a per-epoch "OOD evaluation" on Derm7pt-derm/clin, PH2 and
  PAD-UFES. The released file is the same trainer with that block removed. **Neither has a trap-set (`--bias`) option**; our port
  adds the split via `PLDG_SPLIT` (A44).
- The core library compiled from **exactly** the released sources (same byte sizes): `algorithms.py` (Latent_EPVT),
  `datasets.py`, `lib/misc.py` (mixup pairing), `networks.py`, `clustering/*.py`, `hparams_registry.py`, `dataloader.py`. So the
  method code we run is the code they ran (as of May 2023).
- **The authors' trap-set scripts exist only as bytecode** (source never released): `trap_train_ept.py` (2023-02-23),
  `trap_train_erm.py` (2023-02-21), `test_trap_prompt10.py` (2023-02-22), `test_trap_erm.py` (2023-02-20) — the EPVT (MICCAI
  2023) period, before Latent_EPVT existed (algorithms.py of May 2023). `trap_train_ept.py`'s protocol (disassembled):
  - `--bias` argument; `val_bias_{b}_1.csv` / `test_bias_{b}_1.csv` → **Bissoto split 1** (confirms our split choice);
  - **epoch = `int(min over domains |env| / batch_size)`** with per-domain loaders (EPVT's unit; at bias 1: 350 / 26 → 13
    steps per epoch), **class-balanced** per-domain sampling (`make_weights_for_balanced_classes`);
  - **patience 22 hard-coded**; selection = best `val_bias_{b}_1` ROC-AUC (`>=`), checkpoint `<exp>.pkl`;
  - **hard stop at epoch 105** ("reach maximum epoch:105");
  - with `--ood_vis`, test AUROC is printed at epochs 50, 60, 70, 80, 90, 100, 101 (descriptive in the log; which number the
    figure used cannot be read from the code).
  - Its batch format (a list of per-domain `(x, y)` minibatches, no cluster labels) cannot feed `Latent_EPVT.update` (which
    needs `[x, y, domain, pseudo-domain]` tensors) and it contains no clustering call. **So PLDG's Fig. 8 runs were made with a
    script that is not in the repository.** If it followed this EPVT-era protocol, "100 epochs" at bias 1 would be ≈ 1,300
    steps of class-balanced batches, not the 9,500 uniformly sampled steps of the released trainer's unit (A44's reading).
    This is inference, not proof; it bears on A44's epoch-unit decision, which was registered with the author's confirmation.
- **Counter-evidence for the OOD setting:** the deleted `run1.sh` (in history before `e1db63e`) holds the authors' PLDG commands:
  `train_latent_epvt` with `--steps 5697` = 60 × 12,343 / 130 (≈ 94.95 steps per epoch), i.e. the paper's **60 OOD epochs in the
  pooled-set unit** that A44 adopted; a small grid (prompt 4/10, lr 5e−6/5e−7, wd_classifier 1e−2/1e−4/1e−5, 2–4 clusters); the
  active lines use lr 5e−6, lr_classifier 5e−5, wd_classifier 1e−2, prompt 4, 4 or 2 clusters (the README skin setting). So for
  the OOD experiment the pooled unit is what they ran; for the trap sets no PLDG command survives.
- `test_trap_prompt10.py`: defines an `AugmentOnTest` dataset and a training-augmentation `val_transform`, but **uses neither**:
  the test is a plain `MelanomaDataset` (Resize 224, ImageNet normalisation) → `misc.eval_indomain` on `test_bias_{b}_1.csv`,
  batch 128 — **the same as our scorer** (`p6b_pldg_score.py`). It loads `DoPrompt_group_decompose` (EPVT), prompt length 10.

### 2. Paper–code differences in the pseudo-domain step (not changed)
- **"Within each class" (Sec. III-A, p. 3):** "we follow the approach of previous works [32], [33] and cluster the model's
  easy-to-learn biased features **within each class**". The released code clusters all training images together
  (`domain_split.py` → one K-means over every image, `clustering.py:60–66`). The paper does not say how per-class clusters
  become the 4 pseudo-domains → **ambiguous** (how many clusters per class, how combined).
- **One-time clustering at epoch 5 (Sec. III-A p. 4; IV-E p. 9):** "one-time k-means clustering … in the early epochs"; "we chose
  to cluster the CLS token from the layer 1 in epoch 5". Code: epochs 0 and 10 (`train_latent_epvt.py:208`). Already decided by
  A49 (the released code, as registered in A44). Which epoch unit "epoch 5" is in is not stated.
- **Measured effect of the released clustering (A56 item 3, seeds 2–3 so far):** the epoch-0 clustering is **identical for every
  seed** (ARI 1.0 between seeds 2 and 3; it uses the pretrained backbone's layer-1 CLS token before any training step and no
  prompt), sizes 29/19/29/24 %, epoch 10 ARI 0.92 between seeds; agreement with Bissoto's artifact domains ARI ≈ 0.05 (NMI ≈
  0.08) — low, as the paper's own Fig. 6 also reports for its pseudo-domains. Not degenerate (largest cluster ≤ 35 %).

### 3. Reporting rule in the paper
- Sec. IV-A (p. 6): "we conduct a grid search over … learning rate (3e−4 to 5e−8), weight decay (1e−2 to 1e−5), and prompt length
  (4 to 16) … **We report the best performance achieved among all models.**" The selection criterion of that "best" is not stated
  (validation or test), nor whether the trap sets were included. Our runs use the single setting the paper names for melanoma
  (lr 5e−6, wd 1e−2, prompt 4); no grid search is registered (A44, A56: never permitted).
- The trap-set figure has no seed spread; Fig. 8 gives one number per bias level.

### 4. Already known (A55; ambiguous in the paper, not changed)
- Domain prompts assigned in loader order while the mixed images are re-ordered; surplus images mixed with themselves.

### 5. Nothing found on our side so far
- Port diff = registered patch (paths, split, patience; checkpointing inactive); data counts, split and labels identical to the
  registered ones; scorer = the authors' own trap-set test procedure (finding 1); per-seed validation ROC-AUC 0.95–0.96 (the
  models fit the biased training/validation distribution well). The full A56 checklist (checkpoint re-validation, shared
  components on fixed images, test AUROC of the saved checkpoints) runs automatically after the gate.

## What this means under A56 (for the author's decision; nothing is run)
- **No port or pipeline error of ours has been found** (pending the full checklist).
- **Unambiguous paper–code differences outside A55:** none clearly. Candidates, each with an ambiguity: per-class clustering
  (procedure unspecified); clustering once at epoch 5 (A49 chose the released code; epoch unit unstated).
- **The strongest explanation available is that the figure was produced by an unreleased trap-set script**, whose EPVT-era
  sibling uses a different epoch unit (≈ 1,300 class-balanced steps at bias 1 instead of 9,500 uniform ones) and a 105-epoch cap,
  plus a best-of-grid reporting rule. These are protocol facts about the authors' code, not a paper statement, so A56's re-run
  branches do not cover them as written; the authors can be asked (A56: "the authors are asked about the gap").
- Suggested question to the authors: which script and settings produced Fig. 8 for PLDG (epoch unit and number of steps,
  sampling, clustering epoch and per-class clustering, which grid-search setting and how it was selected, seeds).

Evidence files: `checks/pyc/trap_train_ept.cpython-38.dis.txt`, `checks/pyc/test_trap_prompt10.cpython-38.dis.txt`,
`checks/pyc/train_latent_epvt.cpython-38.dis.txt` (full disassemblies, CPython 3.8.20), `checks/pyc/*.names_strings.txt`.
