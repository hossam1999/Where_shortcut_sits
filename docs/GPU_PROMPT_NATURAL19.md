# Machine prompt — A77 natural artifacts on the ISIC 2019 trap sets

```
NEW TASK for this machine (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5): study A77, T4 and the value of erasure on natural artifacts (ISIC 2019 trap sets).
Pull and read docs/extensions/natural19_20261222/PROTOCOL.md in full first. It is the registration of record; if anything below disagrees, the protocol wins.

RUN IT IN PARALLEL WITH A75
- I approve running A77 beside A75. Never stop, restart or change an A75 run, file, choice or marker.
- GPU: extract A77's features as early as you can, because the CPU fits wait for them. Run them beside CPT if memory allows, or hold A75's launcher BETWEEN two of its runs, whichever finishes both studies
  sooner. Then CPT keeps the GPU while A77 fits on the CPU. Share the CPU with A75's T4 refit; stay inside the 11.5-core and 60 GB limits.
- If the two studies would compete for something, tell me the order you chose; you do not need to ask.

DO NOT RECOMPUTE WHAT WE HAVE
- No EPVT, ERM, v7L, vF-img-PD or CBDebug training or scoring. Read the committed files named in the protocol.
- In A75, if the T4 refit on the ISIC 2018 trap sets is already finished, keep it; do not run it again.
- Reuse A74's code for image reading, masks, discs, audits and features, and the existing stages.fit8. Reuse its U-Net.

LIMITS
- New spend for A77: at most US$2, including downloads and any time the machine runs only for A77. Leave a resume command if you stop.
- Push only to this branch, no force-push; never stop, destroy or resize the machine; no licence acceptance or login for me; images, masks, features and per-image predictions stay private; commit only code, tests,
  counts, hashes and aggregates.

STEP 0 — DATA
- Trap sets: clone https://github.com/alceubissoto/artifact-generalization-skin and check out 54b20fbcd53524616f64bb5b9237eebc2cb270b8.
- ISIC 2019 training images, ground truth and metadata from the official challenge bucket (isic-challenge-data.s3.amazonaws.com/2019/, no login). Check free disk first (about 9 GB zip); delete the zip after extraction. Check
  against docs/DATA_MANIFEST.md.
- Run every assertion in protocol section 2 and push the counts.

STEP 1 — CODE AND TESTS
- New code only under scripts/replication/extensions/natural19/, tests under tests/extensions/natural19/.
- Tests on synthetic data: the same originals in every arm; N0/N1 use clean rows only; T4 through your loader equals stages.fit8 called directly; labels binarised at > 0.6; test artifact labels cannot reach a fit; shuffled
  test labels change no choice; signs of the contrasts; lesion-group weights shared across splits; the EPVT comparison returns the committed 0.6963 and 0.7750 from the saved scores.
- Time one T4 fit at real size on random data and measure its memory. Forecast total time and cost for all fits (6 split-bias sets). If the forecast is over US$2, stop and ask me; otherwise go on.

STEP 2 — FEATURES
- Test images: clean only. Training and validation images: clean, disc inside, disc outside. Extract each image once for all splits. Run the render audit. Push the hashes.

STEP 3 — SELECT AND FREEZE
- Validation data only. Push choices.json (settings, validation AUROC, eligible labels, feature and input hashes, code commit) and verify it on the remote.

STEP 4 — SCORE ONCE, THEN REPORT
- Score all arms and splits once behind a start marker. Then the registered analysis.
- results/extensions/natural19_20261222/: results.csv, per_split.csv, choices.json, manifest.json. docs/extensions/natural19_20261222/REPORT.md: first Q1 and Q2 in the registered wording, then the tables, the
  statements of section 6, and any deviation. Mark every row "*".
- Rebuild the tables from the saved predictions and confirm they are identical. Push.
- Send me: Q1, Q2 with all five split values, T4 against 0.746, whether the disc copies helped (T4 - N1), what went wrong, spend, and which private files would be lost if I destroy the machine.
```
