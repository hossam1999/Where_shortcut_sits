# P8 — DISC: Wu, Yuksekgonul, Zhang, Zou, "Discover and Cure: Concept-aware Mitigation of Spurious Correlation", ICML 2023

Set up 2026-11-18 on machine 2 (author: "set up P8 with DISC"). Step 1 only (reproduce their ERM and DISC on the ISIC trap
sets) until an amendment registers the comparison.

- Paper: PMLR v202 (wu23w); arXiv 2305.00650. ISIC: Bissoto et al. (2020) trap sets, "each training split amplifies the
  correlations with 7 spurious attributes … hairs and gel bubbles could co-exist and cover the skin lesion region" (p. 6);
  metric: average AUROC "across the train-test splits, as standard in Bissoto et al. (2020)"; "All the experiments are repeated
  three times". Table 1 (ISIC, average AUROC): ERM 36.4 ± 0.7, ERM+aug 38.9 ± 1.5, UW 39.2, IRM 45.5 ± 3.6, IB-IRM 38.6,
  V-REx 24.5, CORAL 37.9, Fish 42.0, GroupDRO 36.4 ± 0.9, JTT 33.8, DM-ADA 35.8, LISA 38.0, **DISC 55.1 ± 2.3**. Methods that
  need domain labels use hair presence (Table 2d).
- Code: https://github.com/Wuyxin/DISC @ `d9865a8` (2025-11-17). Local `/workspace/third_party/disc`. ISIC commands:
  `scripts/isic.sh` (ERM: ResNet-50, lr 1e-3, batch 16, wd 1e-5, 100 epochs, `--seed $GROUP` = trap-set id; DISC: lr 5e-4,
  `--erm_path` the ERM best model, concept categories color-texture, 3 clusters). Upstream env: Python 3.9, torch 1.11.0.
  Ours: `/workspace/envs/disc`, Python 3.10, torch 2.11.0+cu128 (Blackwell).
- Data: their ISIC archive (Google Drive `1Os34EapIAJM34DrwZMw2rRRJij3HAUDV`, 11.2 GB) → `$WTSS_DATA/disc/isic`
  (`ISIC2018_Task1-2_Training_Input`, `trap-sets`). Checked against Bissoto f93c865: splits 2–5 byte-identical; split 1 same
  image ids, labels and artifact flags (only `.jpg` vs `.png` in `image`). Same data as P4.
- Concept bank: their generated Stable-Diffusion concept images (Drive `1EX0MP39xvUaYprCIReuTQWVZPj7xsops` texture,
  `1h-9uS7kDjDZSbbZc90da3lzMjPpwLj_g` other categories) → `$WTSS_DATA/disc/synthetic_concepts`.
- Related, same test (not P8): CBDebug (ICLR 2026) — see `docs/REPLICATION_STATUS.md` 2026-11-18 ~23:30.
- Ports (A35, `torch2_port.patch`): `torch.load(…, weights_only=False)` at five sites; concept-image preprocessing `Pool`
  (fork after CUDA init, deadlocks under torch 2.11) replaced by the same function mapped sequentially. Their ISIC loader
  hard-codes `id_val=True`: val = 20 % of the trap-set test CSV (154), test = 80 % (618), train = full train CSV (1,822).
- **A37 (usage):** one `--root_dir` per trap set (`$WTSS_DATA/disc/isic_set<k>/`), because `ISICDataset` caches transformed
  images at `<root_dir>/features/feature_mat.npy` without the trap-set id (their `scripts/isic.sh` shares one root).

## Machine 3 (2026-11-29; A46 faithfulness gate) — set-up only, no run yet
- Code: https://github.com/Wuyxin/DISC @ `d9865a86a79c84abcdf1606bb6e2943924d4aab0` (= `d9865a8`), `torch2_port.patch` applied (applies
  cleanly). Env `/workspace/envs/disc`: Python 3.10.22, torch 2.11.0+cu128, torchvision 0.26.0, numpy 1.23.5, pandas 2.0.1,
  scikit-learn 1.2.2, transformers 4.28.1, diffusers 0.16.1 (their `requirements.txt` minus the torch, conda-only mkl and
  `typing_extensions==4.5.0` pins; torch 2.11 needs typing-extensions ≥ 4.10).
- Data: their ISIC archive (Drive `1Os34EapIAJM34DrwZMw2rRRJij3HAUDV`, 11.2 GB) → `$WTSS_DATA/disc/isic`: 2,594 JPEGs, **all 2,594
  MD5-identical** to ISIC 2018 Task 1-2 input (replaced by symlinks to those files), 15 trap-set CSVs. Concept bank: their two
  Drive zips, downloaded with gdown 6.5.2 (their pinned gdown 4.7.1 fails on Drive's confirmation page), extracted with the
  logic of `concept_bank/download.py` → `$WTSS_DATA/disc/synthetic_concepts`.
- **Script order (`scripts/isic.sh` @ d9865a8):** block 1 (lines 1–7) = DISC, `GROUP=1`, which needs `--erm_path …trapset_id=1/
  best_model.pth`; block 2 (lines 10–13) = ERM, `GROUP=5`; block 3 (lines 16–19) = ERM + aug, `GROUP=5`. All use `--root_dir
  $ROOT/data/isic/`. The file cannot be executed top to bottom (DISC 1 needs ERM 1, which the file never runs as written), so
  "their script order" has to be read; see `docs/REPLICATION_STATUS.md` (2026-11-29) for the options put to the author.
