# Machine prompt — A87 settings chosen on training images only

```
NEW TASK (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5):
  A87: docs/extensions/retune_isic_20261224/PROTOCOL.md
Pull and read it in full first. It is the registration of record and wins over anything below. This is a short CPU task on features you already have; after it the experiments of the paper are finished.

What it is: choose the settings of erasure alone, reweighting alone, T4 and T5 again, with five-fold cross-validation inside the TRAINING images only, because the released ISIC 2018 validation images carry the test link. Then score once.

How to work:
- First check that the ISIC 2018 and ISIC 2019 features, artifact labels and tables of A75, A77, A83 and A84 are still here. If something is missing, rebuild it with its original script and tell me. Give me a forecast of time and cost, then go on without waiting unless a limit below is exceeded.
- Reuse the frozen code of A83 (N0, N1, RW-all, raking) and A84 (T4, T5, weighted score). New code only for the folds, the selection loop, the every-C table and the report.
- Order: inventory -> reproduction of split 1 -> tests on made-up data -> selection -> choices.json pushed and verified on the remote -> scored once -> report.
- Run independent splits side by side on the CPU. Do not cut any check.

Honesty rules, important to me:
- The selection code must never open a validation or test file. Never look at a test score before the freeze. After the first score, change nothing.
- Report everything, won or lost, also if reweighting loses its lead.

Limits:
- At most 6 hours and US$1 of new spend. If the forecast is higher, stop and ask.
- Push only to this branch; no force-push, no new branch, no pull request. Never print or commit tokens, images, masks, features or patient data. Never destroy the machine.

At the end tell me:
1. one table: N0, N1, RW-all, T4 and T5 on ISIC 2018 and N0, N1, RW-all on ISIC 2019, old value beside new value;
2. P1, P2 and P3 with 98.33 % intervals, and which wording of section 4 applies;
3. the test AUROC of N1 and RW-all at every C, both benchmarks;
4. T4 and T5 minus CPT under the new settings;
5. any failed setting or difference from the protocol, hours and total spend, and confirm from a fresh clone that everything is pushed.
```
