# Machine prompt — A85 external benchmark

```
NEW TASK (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5):
  A85: docs/extensions/external_benchmark_20261224/PROTOCOL.md
Pull and read it in full first. It is the registration of record and wins over anything below.

What it is: train on ISIC 2019 (bias 0, split 1), test ONCE on Derm7pt dermoscopic, Derm7pt clinical, PAD-UFES-20 (the benchmark's 531 images) and PH2. Compare T5 with the published numbers in the protocol; the best is APDG with a mean of 85.77.

How to work:
- First an inventory: which images, masks, features and code are already here from A77, A78 and A84. Then tell me what is missing and your forecast of hours and cost, and go on without waiting unless a limit below is exceeded.
- Derm7pt: I approve the Kaggle copy menakamohanakumar/derm7pt with my own token. PAD-UFES-20: use the files of A84. PH2: only from a source without a login or licence click; if there is none, tell me and I will get it. Go on with everything else meanwhile.
- Reuse the frozen code of A84 (T5, T4, reweighting, balanced validation score) and of A78 (ViT-B/16 features). New code only for the test lists, the near-duplicate check and the report.
- Order: data and near-duplicates -> tests on made-up data -> features, hashes pushed -> settings -> choices.json pushed and verified on the remote -> all four collections scored once -> report.
- Use the machine fully: GPU features and CPU fits side by side, no idle waiting. Do not cut any check.

Honesty rules, important to me:
- Never look at a test label or score before the freeze. After the first score, change nothing.
- Report all four collections, won or lost, and say plainly if the encoder and not the method explains a win.

Limits:
- At most 15 hours and US$3 of new spend. If the forecast is higher, stop and ask.
- Push only to this branch; no force-push, no new branch, no pull request. Never print or commit tokens, images, masks, features or patient data. Do not accept licences for me. Never destroy the machine.

At the end tell me:
1. one table: our eight classifiers and all published methods on the four collections and the mean, with the winner of each column;
2. P1 and P2 with 97.5 % intervals, each as pass or fail, and which wording of section 5 applies;
3. whether the plain classifier on the same encoder does as well as T5, and how T5 does on the ViT-B/16 encoder;
4. near-duplicates found, images without a lesion mask, and any difference in counts;
5. hours and total spend, and confirm from a fresh clone that everything is pushed.
```
