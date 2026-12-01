# P8 DISC faithfulness gate (A46, A49, A59) — machine 3

Their released pipeline (DISC @ d9865a8 + `torch2_port.patch`), their `scripts/isic.sh` commands, **one shared `--root_dir`**, order ERM 1→5 then DISC 1→5; ERM trap set 1 built the shared image cache (verified row by row; cache hash unchanged at the end). Per set: test ROC-AUC (618 images, DISC's split, A35) at the epoch with the highest validation ROC-AUC (154 images).

| method | set 1 | set 2 | set 3 | set 4 | set 5 | 5-set mean | published | Δ | within 0.05 | within 0.03 |
|---|---|---|---|---|---|---|---|---|---|---|
| ERM | 0.513 (ep 84) | 0.309 (ep 13) | 0.385 (ep 10) | 0.410 (ep 8) | 0.406 (ep 8) | 0.405 ± 0.073 | 0.364 | +0.041 | yes | no |
| DISC | 0.344 (ep 0) | 0.189 (ep 1) | stopped unscored | stopped unscored | not run | — | 0.551 | — | — | — |

**Gate: FAILED — decided by futility after 2 of 5 DISC sets (A59).** A DISC 5-set mean ≥ 0.501 (within 0.05 of 0.551) needs sets 3–5 to sum ≥ 5 × 0.501 − (0.344 + 0.189) = 1.972, i.e. to average **≥ 0.657**, above every DISC trap-set result seen on this benchmark (0.451–0.525 with the correct cache, A37) and above the published mean 0.551. DISC sets 3 and 4 were stopped unscored (epochs 22 and 20); set 5 never started.

**Consequence:** P8 stays **second-tier** (A37/A46); the existing descriptive comparison (correct cache; `arms/comparison.md`) stands; no formal verdict.

**Reading:** the shared-cache bug of the released code explains the published **ERM** value (0.405 vs 0.364, within 0.05; correct cache 0.507) but not the published **DISC** value (sets 1–2 fall further, 0.344 / 0.189). The likely source of the DISC gap is an unreleased internal configuration ("Owl": last-epoch ERM initialisation, 500-image concept bank) and an unknown cache-building set (their scripts run ERM with GROUP=5): `docs/P8_DISC_GAP_AUDIT.md`. The authors were re-contacted on 2026-12-01.

Runs not used: the first DISC 1–3 attempts (killed by the system OOM killer on 2026-11-30 10:50, no result); DISC 3 and 4 stopped unscored by A59. Per-epoch logs of the scored runs: `faithfulness_runs/`.
