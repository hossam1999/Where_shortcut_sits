# P6b A58 — PLDG with the recovered trap protocol (**EXPLORATORY**; no verdict, no gate; machine 4) — stopped after 2 of 5 seeds (A61)

Protocol (A58, recovered from the authors' `trap_train_ept.cpython-38.pyc`): epoch = int(min artifact-domain size / 26) = 13 steps at bias 1 (100 epochs = 1,300 steps, `--steps 1301`), class-balanced sampling over the pooled training set (batch 130), validation on `val_bias_1_1` once per epoch in that unit, patience 22, best-validation checkpoint, hard stop at epoch 105 (not reached within 1,301 steps), clustering at epochs 0 and 10 in that unit. Everything else = the registered P6b runs (PLDG's released method code). Patch: `third_party/pldg/a58_trap_protocol.patch`.

| seed | test_bias_1_1 | test_bias_0_1 (clean) | validations | best val (epoch) | early stop |
|---|---|---|---|---|---|
| 0 | 0.577 | 0.892 | 101 | 0.9492 (84) | no |
| 1 | 0.565 | 0.887 | 101 | 0.9522 (84) | no |

**Mean 0.571 (SD 0.008); distance from 0.714: -0.143.** **A58 stopped by the author after 2 of 5 seeds (A61): no reading is applied** (the A58 reading was defined for five seeds). Registered P6b runs (A44): mean 0.595.
