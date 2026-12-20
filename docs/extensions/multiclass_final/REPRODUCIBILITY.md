# Reproducibility

## Code (this repository)
`scripts/extensions/multiclass_final/`:
- `t4_kit/` — T4 benchmark kit as supplied (bench.py objective and solver, adapters.py LEACE / transforms / BCN development,
  agent_run.py, test_bench.py; code fingerprint `ab951ebe56786869400a958bd568e4969dc3534fdc153111ec989b5329116f89`).
- `t4ls/t4ls.py`, `t4ls/test_t4ls.py` — T4LS runner (audit, dev, seal, score, eval, rebuild).
- `t4b9/t4b9.py` — T4B9 runner.
- `decision_pilot/kit/` (as supplied) and `decision_pilot/runner/` (validation-only refits, T4-9 validation reconstruction,
  input builder, descriptive analysis).
- `milk10k/` — MILK10k runner (prep, feat, dev, select, final, predict) and tests; `feat_clean_early.py` (clean features, same code path).
- `t4_lp/` — T4-LP package as supplied (hashes in `SHA256SUMS.txt`).
- `export_sanitized.py` — builds `results/extensions/multiclass_final` from the private records.
Runners use the container layout `/workspace/...` (same convention as the rest of this repository) and the A8 modules in
`scripts/replication/extensions/a7_a8_pad` and `scripts/replication/v7l_p1`.

## Determinism and checks
- Seeds: bootstrap 20261220 (T4LS, T4B9, pilot), E1 FoldBoot 20261215, splits `random_state=0`, pilot folds 20261220.
- T4LS and T4B9 `rebuild` recomputed the full evaluation from saved predictions and matched `eval.json` exactly.
- T4LS reproduced E1's stored R0 / R7 intervals with E1's own FoldBoot (max difference 2e-16).
- Sealed state hashes: T4B BCN `e028b1d4…ab74ce`; T4LS seal `ade35042…5edad6`; T4B9 seal `1e580610…74a98` (full values in
  `results/extensions/multiclass_final/*/seal.json` and `frozen_settings.csv`).
- Convergence: all T4B, T4LS and T4B9 fits converged (`n_iter` per setting in the choice files and `t4b9_validation_trials.csv`).
- Software: Python 3.12.16, numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, torch 2.11.0+cu126, timm 1.0.30.

## Commands (from the repository root inside the container)
```
python scripts/extensions/multiclass_final/t4ls/t4ls.py rebuild     # must print: rebuild identical: True
python scripts/extensions/multiclass_final/t4b9/t4b9.py rebuild     # must print: rebuild identical: True
python -m unittest -v test_bench test_t4ls test_pilot test_methods  # from the respective folders
```
(The runners expect the private feature caches and predictions; see below.)

## Private artifacts (not in Git)
Per-image predictions and probabilities, sealed model states and trial matrices, feature caches (PanDerm-L W blocks, v7 features,
MILK10k features and masks), lesion/image identifiers, run logs with machine details, the MILK10k data and any submission file.
They are kept on the machine and in two locally verified private archives (Tier A 0.90 GB, Tier B 5.18 GB; per-file SHA256
manifests and a restore guide), whose transfer to the author's own storage is under the author's control.
Raw datasets are obtained from their sources (BCN20000 / ISIC archive, HAM10000, PAD-UFES-20, MILK10k).
