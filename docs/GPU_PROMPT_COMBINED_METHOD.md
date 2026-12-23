# Machine prompt — A84 one combined method

```
NEW TASK (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5):
  A84: docs/extensions/combined_method_20261223/PROTOCOL.md
Pull and read it in full first. It is the registration of record and wins over anything below.

What it is: one attempt at a method that joins T4's balanced copies with the reweighting of A83. Three versions are fixed in the protocol. ONE is chosen on training and validation data only, frozen, pushed, and scored ONCE on all sets.

How to work:
- First an inventory: which images, masks, features and saved predictions of A74 to A83, BCN20000, PAD-UFES-20, HAM10000 and the nine-class study are on this machine, by hash. Reproduce the committed T4 and RW-all numbers from results/predictions/. Then tell me what is missing and give me your forecast of hours and cost, and go on without waiting unless a limit below is exceeded.
- Reuse the committed code (A83 raking, core.PairHead, the T4 and T4-9-Z pipelines). New code only for the weights, the balanced validation score and the report.
- Order: tests on made-up data -> missing features, hashes pushed -> selection -> the one version chosen by the rule -> choices.json pushed and verified on the remote -> every part scored once -> report.
- Use the machine fully: GPU features and CPU fits side by side, several folds at once where memory allows, no idle waiting. Do not cut any check to save time.
- If the time runs short, finish the parts in the order of the protocol and report which ones are missing. Never score a part before the freeze to save time.

Honesty rules, important to me:
- Never look at a test score before the freeze. After the first test score, change nothing and add no other version.
- Report every result, including losses. I know it may not beat reweighting, and that it cannot be promised to win everywhere.
- The two versions that are not chosen are never scored on a test set.

Limits:
- At most 24 hours and US$5 of new spend. If the forecast is higher, stop and ask.
- Push only to this branch; no force-push, no new branch, no pull request. Never print or commit tokens, images, masks, features or patient data. Do not accept licences for me. Never destroy the machine.

At the end tell me:
1. which version was chosen and its validation scores against the others;
2. the four primary tests with 98.75 % intervals, and every no-loss test with its interval, each as pass or fail;
3. one table: T5, T4, reweighting and the best other method on every set, with the winner of each row, including the rows where T5 loses;
4. which row of section 5 applies;
5. hours and total spend, and confirm from a fresh clone that everything is pushed.
```
