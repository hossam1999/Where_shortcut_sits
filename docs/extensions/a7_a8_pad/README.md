# A7 / PAD-B2 / A8 extension (A73 amendment 17): commands

Everything runs from the extension worktree (`/workspace/wt_ext`, detached HEAD). Pushes go to `claude/festive-bohr-95evo5` via
`scripts/replication/extensions/a7_a8_pad/push.sh`. All commands below assume `source /venv/main/bin/activate` and `cd /workspace/wt_ext`.

| Purpose | Command |
|---|---|
| Environment check + dry run (read-only, default) | `python scripts/replication/extensions/a7_a8_pad/run.py` |
| Fixture tests (1 thread, no GPU) | `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider tests/extensions/a7_a8_pad` |
| Data audit (read-only; `--write` saves the manifest) | `python scripts/replication/extensions/a7_a8_pad/run.py audit` |
| Development: PAD B0–B3 | `python scripts/replication/extensions/a7_a8_pad/run.py b2_dev --go` |
| Development: A7 | `python scripts/replication/extensions/a7_a8_pad/run.py a7_dev --go` |
| PAD A8 renders + W features (GPU) | `python scripts/replication/extensions/a7_a8_pad/run.py a8_pad_extract --go` |
| Development: A8 | `python scripts/replication/extensions/a7_a8_pad/run.py a8_dev --go` |
| Freeze a study (commit + push + remote check) | `python scripts/replication/extensions/a7_a8_pad/run.py freeze --go b2` (or `a7`, `a8`) |
| Score once (with bootstrap) | `python scripts/replication/extensions/a7_a8_pad/run.py score --go b2` (or `a7`, `a8`) |
| Report | `python scripts/replication/extensions/a7_a8_pad/run.py report --go` |
| Safe resume (next unfinished stage) | `python scripts/replication/extensions/a7_a8_pad/run.py resume --go` |

**Checks on every `--go` stage.** Each one first verifies:
- the original queue is finished: no orchestrator or worker processes, the sentinels `AFTER_DONE LANE_G_DONE CBD_DONE HAM16_DONE AM12_DONE D7_DONE PADSTAR_DONE` are in `/workspace/logs/final.log`, and no GPU compute process is running;
- spend plus the stage estimate plus a margin of max(US$1, 15 %) stays at or below US$25;
- the nonblocking lock `/workspace/data/extensions/a7_a8_pad/run.lock` is free.

If any check fails, the stage exits with code 2 and prints the exact blocker.

**Scoring.** Scores refuse to run on choices that are not frozen on the remote, on a changed protocol, or on a completed marker. An interrupted score with identical frozen inputs resumes.

**Private storage.** Private outputs (per-image predictions, PAD extension renders and features) live under `/workspace/data/extensions/a7_a8_pad/`. The repository holds aggregates only.
