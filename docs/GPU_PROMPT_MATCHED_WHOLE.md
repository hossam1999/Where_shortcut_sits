# Machine prompt — A86 mask against whole image on equal features

```
NEW TASK (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5):
  A86: docs/extensions/matched_whole_20261224/PROTOCOL.md
Pull and read it in full first. It is the registration of record and wins over anything below. This is the last experiment of the paper.

What it is:
- Part 1: the whole-image twin of our masked classifier (same features, only the view differs) in BCN20000, PAD-UFES-20 and HAM10000, with the disc inside and outside. HIBA already has this from A83.
- Part 2: erasure alone and reweighting alone on T0's disc-biased training, in the same three data sets.

How to work:
- First an inventory: which images, masks, disc places, features and saved predictions are still here. Tell me what is missing and your forecast of hours and cost, then go on without waiting unless a limit below is exceeded.
- Reuse the frozen code: A83 for the whole-image features and the raking weights, the A1 code for Part 1, the A8 code for T0. New code only for the glue, the two new arms and the report.
- For HAM10000 use only the corrected am. 16 rows.
- Order: inventory -> A1 and T0 reproduced -> tests on made-up data -> features, hashes pushed -> settings -> choices.json pushed and verified on the remote -> both parts scored once -> report.
- Use the machine fully: GPU features for Part 1 and CPU fits for Part 2 side by side. Do not cut any check.

Honesty rules, important to me:
- Never look at a test score before the freeze. After the first score, change nothing.
- Report all twelve tests, won or lost.

Limits:
- At most 10 hours and US$2 of new spend. If the forecast is higher, stop and ask.
- Push only to this branch; no force-push, no new branch, no pull request. Never print or commit tokens, images, masks, features or patient data. Never destroy the machine.

At the end tell me:
1. one table for Part 1: mask and whole image, disc inside and outside, all three data sets, difference with its 99.17 % interval, and which wording of section 4 applies;
2. one table for Part 2: T0, erasure alone, reweighting alone, balanced single view and T4 at the worse disc position, with the six tests;
3. any failed setting, missing file or difference from the protocol;
4. hours and total spend, and confirm from a fresh clone that everything is pushed.
```
