# P9 machine-5 run ledger (regenerated after every finished run)

Updated 2026-12-01 12:32 UTC; spend US$6.89 (rate US$0.578/h since 00:37:25 UTC; bandwidth added at the end).
Counter = AUROC on the counter-shortcut half of test_counter (A49), written once by their code; clean = clean half. Final-stage minutes = the ERM-on-cleaned-data step (debiaser and cleaning steps are in /workspace/logs/p9m5/steps.jsonl). Configurations: rd = released defaults, a49 = paper settings, a52 = paper cleaning, loc / rdloc = location variant.

| finished (UTC) | cfg | setting | seed | method | selected clean-val AUROC | counter | clean | final-stage min |
|---|---|---|---|---|---|---|---|---|
| 2026-12-01 01:23:46 | rd | pnu_spatial | 10 | SLVR (Spatial) | 0.9857 | 0.7759 | 0.9669 | 5.6 |
| 2026-12-01 01:42:27 | rd | pnu_spectral | 10 | SLVR (Spectral) | 0.9824 | 0.7402 | 0.9413 | 5.8 |
| 2026-12-01 02:13:43 | rd | pnu_both | 10 | SLVR (Both) | 0.9621 | 0.0008 | 0.8999 | 5.5 |
| 2026-12-01 02:32:32 | rd | pnu_spatial | 11 | SLVR (Spatial) | 0.9796 | 0.0414 | 0.9377 | 5.8 |
| 2026-12-01 02:50:55 | rd | pnu_spatial | 12 | SLVR (Spatial) | 0.9800 | 0.0099 | 0.9471 | 5.6 |
| 2026-12-01 03:09:20 | rd | pnu_spectral | 11 | SLVR (Spectral) | 0.9788 | 0.6957 | 0.9443 | 5.6 |
| 2026-12-01 03:27:46 | rd | pnu_spectral | 12 | SLVR (Spectral) | 0.9698 | 0.6818 | 0.9179 | 5.6 |
| 2026-12-01 03:46:08 | rd | pnu_spatial | 10 | SLVR (Spectral) | 0.9745 | 0.0011 | 0.9163 | 5.6 |
| 2026-12-01 04:04:32 | rd | pnu_spatial | 11 | SLVR (Spectral) | 0.9761 | 0.0009 | 0.9265 | 5.6 |
| 2026-12-01 04:23:02 | rd | pnu_spatial | 12 | SLVR (Spectral) | 0.9785 | 0.0004 | 0.9360 | 5.6 |
| 2026-12-01 04:41:10 | rd | pnu_spatial | 10 | SLVR (Both) | 0.9838 | 0.0113 | 0.9527 | 5.6 |
| 2026-12-01 04:59:19 | rd | pnu_spatial | 11 | SLVR (Both) | 0.9872 | 0.2337 | 0.9202 | 5.6 |
| 2026-12-01 05:17:27 | rd | pnu_spatial | 12 | SLVR (Both) | 0.9805 | 0.0001 | 0.9511 | 5.6 |
| 2026-12-01 05:36:02 | rd | pnu_spectral | 10 | SLVR (Spatial) | 0.9678 | 0.5038 | 0.9031 | 5.6 |
| 2026-12-01 05:54:43 | rd | pnu_spectral | 11 | SLVR (Spatial) | 0.9716 | 0.4711 | 0.9062 | 5.5 |
| 2026-12-01 06:37:12 | rd | pnu_spectral | 12 | SLVR (Spatial) | 0.9718 | 0.4418 | 0.8957 | 5.5 |
| 2026-12-01 06:55:40 | rd | pnu_spectral | 10 | SLVR (Both) | 0.9728 | 0.6483 | 0.9133 | 5.6 |
| 2026-12-01 07:14:03 | rd | pnu_spectral | 11 | SLVR (Both) | 0.9793 | 0.6769 | 0.9321 | 5.5 |
| 2026-12-01 07:32:22 | rd | pnu_spectral | 12 | SLVR (Both) | 0.9644 | 0.6253 | 0.8954 | 5.5 |
| 2026-12-01 07:53:02 | a52 | pnu_spectral | 10 | SLVR (Spectral) | 0.9638 | 0.5368 | 0.9152 | 7.3 |
| 2026-12-01 08:21:57 | a52 | pnu_both | 10 | SLVR (Both) | 0.9783 | 0.0027 | 0.9216 | 7.3 |
| 2026-12-01 08:42:07 | a49 | pnu_both | 10 | SLVR (Both) | 0.9803 | 0.0087 | 0.9110 | 7.3 |
| 2026-12-01 09:31:22 | rdloc | pnu_spatial_loc | 10 | ERM | 0.9748 | 0.0000 | 0.9254 | 11.3 |
| 2026-12-01 09:31:22 | rdloc | pnu_spatial_loc | 10 | SLVR (Both) | 0.9770 | 0.0029 | 0.9358 | 5.6 |
| 2026-12-01 10:02:47 | rdloc | pnu_spatial_loc | 11 | ERM | 0.9803 | 0.0002 | 0.9232 | 11.1 |
| 2026-12-01 10:02:47 | rdloc | pnu_spatial_loc | 11 | SLVR (Both) | 0.9740 | 0.0338 | 0.9201 | 5.5 |
| 2026-12-01 10:34:11 | rdloc | pnu_spatial_loc | 12 | ERM | 0.9748 | 0.0000 | 0.9103 | 11.3 |
| 2026-12-01 10:34:11 | rdloc | pnu_spatial_loc | 12 | SLVR (Both) | 0.9724 | 0.1426 | 0.9453 | 5.6 |
| 2026-12-01 11:13:04 | rd | pnu_spatial | 10 | ERM — added by machine 5, not registered | 0.9719 | 0.0003 | 0.9272 | 22.5 |
| 2026-12-01 11:18:48 | rd | pnu_spatial | 11 | ERM — added by machine 5, not registered | 0.9821 | 0.0000 | 0.9186 | 22.8 |
| 2026-12-01 11:24:29 | rd | pnu_spatial | 12 | ERM — added by machine 5, not registered | 0.9832 | 0.0255 | 0.9278 | 22.4 |

## Queue decisions (A59 futility, A60 budget / crash / memory)

- {"event": "futility check", "cfg": "rd", "setting": "pnu_spatial", "variant": "spatial", "seed": 10, "counter_auc": 0.7759, "published": 0.93, "threshold": 0.68, "result": "continues", "utc": "2026-12-01 01:23:49", "spend_usd": 0.447}
- {"event": "futility check", "cfg": "rd", "setting": "pnu_spectral", "variant": "spectral", "seed": 10, "counter_auc": 0.7402, "published": 0.97, "threshold": 0.72, "result": "continues", "utc": "2026-12-01 01:42:27", "spend_usd": 0.627}
- {"event": "futility check", "cfg": "rd", "setting": "pnu_both", "variant": "spectral_then_spatial", "seed": 10, "counter_auc": 0.0008, "published": 0.94, "threshold": 0.69, "result": "failed by futility after 1 seed", "utc": "2026-12-01 02:13:43", "spend_usd": 0.928}
- {"event": "item finished", "cfg": "rd", "survivors": ["pnu_spatial", "pnu_spectral"], "utc": "2026-12-01 07:32:22", "spend_usd": 3.998}
- {"event": "futility check", "cfg": "a52", "setting": "pnu_spectral", "variant": "spectral", "seed": 10, "counter_auc": 0.5368, "published": 0.97, "threshold": 0.72, "result": "failed by futility after 1 seed", "utc": "2026-12-01 07:53:05", "spend_usd": 4.198}
- {"event": "futility check", "cfg": "a52", "setting": "pnu_both", "variant": "spectral_then_spatial", "seed": 10, "counter_auc": 0.0027, "published": 0.94, "threshold": 0.69, "result": "failed by futility after 1 seed", "utc": "2026-12-01 08:21:57", "spend_usd": 4.476}
- {"event": "item finished", "cfg": "a52", "survivors": [], "utc": "2026-12-01 08:21:57", "spend_usd": 4.476}
- {"event": "futility check", "cfg": "a49", "setting": "pnu_both", "variant": "spectral_then_spatial", "seed": 10, "counter_auc": 0.0087, "published": 0.94, "threshold": 0.69, "result": "failed by futility after 1 seed", "utc": "2026-12-01 08:42:09", "spend_usd": 4.671}
- {"event": "item finished", "cfg": "a49", "survivors": [], "utc": "2026-12-01 08:42:09", "spend_usd": 4.671}
- {"event": "location configuration (A59 item 5)", "chosen": {"cfg": "rd", "variant": "spectral_then_spatial", "n_seeds": 3, "mean_val": 0.9838409821192423, "source": "this machine"}, "rule": "3-seed mean", "candidates": [{"cfg": "a49", "variant": "spatial", "n_seeds": 3, "mean_val": 0.9700652956962585, "source": "gate_pnu_spatial.json (machine 3)"}, {"cfg": "a49", "variant": "spectral", "n_seeds": 3, "mean_val": 0.9744983116785685, "source": "gate_pnu_spatial.json (machine 3)"}, {"cfg": "a49", "variant": "spectral_then_spatial", "n_seeds": 3, "mean_val": 0.9802302122116089, "source": "gate_pnu_spatial.json (machine 3)"}, {"cfg": "rd", "variant": "spatial", "n_seeds": 3, "mean_val": 0.981767495473226, "source": "this machine"}, {"cfg": "rd", "variant": "spectral", "n_seeds": 3, "mean_val": 0.9763811628023783, "source": "this machine"}, {"cfg": "rd", "variant": "spectral_then_spatial", "n_seeds": 3, "mean_val": 0.9838409821192423, "source": "this machine"}], "utc": "2026-12-01 08:42:54"}
