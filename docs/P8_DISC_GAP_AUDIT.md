# P8 — why our DISC runs do not reach the published ISIC numbers (audit, machine 3, 2026-12-01)

Author's request: find where the gap between our DISC/ERM runs and DISC Table 1 (ISIC: ERM 36.4 ± 0.7, DISC 55.1 ± 2.3 average
AUROC) comes from, using the paper, the code (all branches, full history), issues, pull requests and comments. Findings only; no
run, setting or rule was changed. Sources: github.com/Wuyxin/DISC (one branch, `master`; 63 commits; 0 pull requests; 4 issues,
all closed); arXiv 2305.00650 (ICML 2023).

## What we have measured (for reference)
| pipeline | ERM 5-set mean | DISC 5-set mean |
|---|---|---|
| published (Table 1) | 0.364 | 0.551 |
| correct cache, one root per trap set (A37, machine 2) | 0.507 | 0.489 |
| released script as written, one shared root, ERM set 1 builds the cache (A46/A49, machine 3) | **0.405** | sets 1, 2: 0.344, 0.189 (3–5 running) |

## Findings
1. **Selection and metric match the authors' own statement (no gap here).** Issue #2 (2023-10-18), author: the model is picked by
   validation AUROC (`disc/train.py:215`), the reported number is the average AUROC over the train–test splits, and `id_val=True`
   (validation drawn from the trap-set test CSV). AUROC = `sklearn.metrics.roc_auc_score(y, probs)` (`disc/utils/loss.py:191–195`),
   unchanged since the first commit. This is exactly our scoring (A35).
2. **The shared image cache existed from the very first commit.** `dataset/isic_dataset.py` at `2650cf3` (2023-03-27) differs from the
   released `disc/dataset/isic_dataset.py` only in import paths and the `args.model` argument of the transform: the
   `<root_dir>/features/feature_mat.npy` cache without the trap-set id (A37) is in every version, and every version of
   `scripts/isic.sh` gives all trap sets one `--root_dir`. So the authors' runs very likely used one cache for all sets.
3. **Which trap set built the authors' cache is unknown — and their scripts point to set 5, not set 1.** Every ERM command in every
   version of `scripts/isic.sh` (9 versions, 2023-03-27 → 2023-06-04) has `SEED=5` / `GROUP=5`, including the internal pre-release
   scripts; only the DISC block switches to `GROUP=1` on 2023-04-30 (`fe0b7fd`). A49 chose "ERM 1 builds the cache" from the A37
   observation (shared-cache ERM sets 1–3 mean 0.368 ≈ 0.364). With a set-1 cache the full ERM mean is 0.405 (+0.041). If the
   authors' cache was built from set 5, a different set is correctly aligned and the other four are mis-aligned differently; this
   could move both means. Not testable from the repository; it would need a new run (author's decision).
4. **The released DISC command is not the one in the authors' earliest scripts.** The first committed `scripts/isic.sh`
   (`2650cf3`, 2023-03-27, cluster paths `/oak/.../shirwu/Owl`, i.e. the project's internal name "Owl") contains the authors' own
   ISIC commands for the method under its old flags: `--pretrained_model_path .../ERM/last_model.pth` (the **last** ERM epoch; the
   released script uses `best_model.pth`), `--concept_bank_path .../syn-concept_bank_500_ct/last_model_0.1_400.pkl` (a concept bank
   from **500** images per colour/texture concept, SVM C = 0.1, 400 training images; the released default is 200 per concept, 160 for
   training), and `--topk 10/20 --mix_ent --intervene_grad_reset --syn` (options that no longer exist). The released DISC command
   (`--erm_path …/best_model.pth`, color-texture, 200 images, 3 clusters, lr 5e-4) first appears on 2023-03-31 (`b8eeef2`), after the
   ICML submission. Which code produced Table 1 is not stated anywhere.
5. **The 500-image concept bank is not released.** The released bank (Drive, used here) has exactly 200 images for each of its 224
   concepts. The paper says CAVs use N_p = N_n = 150 (App. D); the code trains on 80 % of 200 = 160. So the internal configuration in
   finding 4 cannot be rebuilt from public material.
6. **Other paper–code checks (no difference):** DISC mixup draws λ ~ Beta(2, 2) (`disc/utils/mixup.py:32`, `--mix_alpha 2`) = paper's
   α = µ = 2 (App. E); lr 5e-4, batch 16, weight decay 1e-5, 3 clusters = Table 5; color + texture categories = Table 4.
7. **Released artefacts have been mixed up before.** Issue #1 (MetaShift): the author's pushed "ERM" weights were in fact ERM+aug; the
   `filtered` concept folder (reused if present) changed results. No ISIC weights, logs or filtered folders were ever released
   (commits `51f67fd`, `25717ff` are MetaShift only), so no ISIC run of the authors can be compared with ours.
8. **"Repeated three times" cannot differ across repeats in the released code** (seed = trap-set id; A32). The published ± 0.7 (ERM)
   and ± 2.3 (DISC) are much smaller than the per-set spread we see (ERM shared cache 0.309–0.513), so they are most likely SDs of
   the 5-set mean over three repeats, i.e. GPU non-determinism and selection noise. Our two set-1 ERM runs on identical data differ
   by 0.018 (0.531 vs 0.513), and DISC set 1 here selected epoch 0 (test 0.344) where machine 2 selected epoch 22 (0.451): single
   runs carry several points of noise.

## Reading
- The **ERM** gap is largely explained by the shared-cache bug (finding 2): with it, ERM falls from 0.507 to 0.405, near the
  published 0.364; the remaining 0.04 is within what the unknown cache-building set (finding 3) and run noise could produce.
- The **DISC** gap is not explained by the bug: under it our DISC falls further (sets 1–2: 0.344, 0.189), away from 0.551. The most
  likely source is that Table 1's DISC numbers come from the authors' internal pre-release configuration (finding 4: last-epoch ERM
  initialisation, 500-image concept bank, extra options), which is not reproducible from public material (finding 5).
- Possible questions to the authors: which trap set built the ISIC cache; which code version and concept bank produced Table 1; the
  ISIC logs or weights.
