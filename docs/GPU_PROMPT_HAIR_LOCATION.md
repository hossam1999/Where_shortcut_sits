# Machine prompt — A79 location effect with naturally occurring hair

```
NEW TASK for this machine (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5): study A79, the location effect with real hair, plus one small check on ISIC 2018. This is the last planned experiment.
Pull and read docs/extensions/hair_location_20261223/PROTOCOL.md in full first. It is the registration of record; if anything below disagrees, the protocol wins.

LIMITS
- New spend: at most US$2, all machine time from the moment you start. If your forecast is higher, stop and ask me.
- Push only to this branch, no force-push; never stop, destroy or resize the machine; no licence acceptance or login for me; images, masks, features and per-image predictions stay private; commit only code, tests, counts, hashes and aggregates.
- Do not download the 18 GB hair-mask archive. The committed table artifact_overlap.csv has what you need.
- Do not recompute anything we have. Reuse A77's images, clean and disc features, lesion masks and head code, A74's masking code, and A75's ISIC 2018 features and saved T4 predictions.

STEP 0 — COUNTS AND BALANCE (no fit)
- Build the hair groups, check them against the protocol's counts, compute any missing lesion masks, build folds and both designs. Push per-fold counts, the support check and the lesion-area balance before and after.

STEP 1 — CODE AND TESTS
- New code only under scripts/replication/extensions/hair_location/, tests under tests/extensions/hair_location/.
- Tests on synthetic data: groups never cross folds; hair rates per stratum and label; equal training sizes for the two positions; both classifiers are scored on identical images; signs of loss, I and H2; I = 0 for identical classifiers; hair labels of
  test images cannot reach a fit; shuffled test labels change no choice; the over-correction rule; masked features come from masked images.
- Time one real-size fit of each arm. Forecast total time and cost, with allowance for real features being slower than random ones.

STEP 2 — FEATURES
- Extract only what is missing: masked W features for the images used, whole-image W features and disc copies for images A77 did not cover. Push hashes.

STEP 3 — SELECT AND FREEZE
- Validation data only. Push choices.json and verify it on the remote.

STEP 4 — SCORE ONCE, REPORT
- Score behind a start marker, then the registered analysis, including Part B.
- results/extensions/hair_location_20261223/: results.csv, per_fold.csv, choices.json, manifest.json. docs/extensions/hair_location_20261223/REPORT.md: H1 and H2 first in the registered wording, then Part B, the tables, the statements of section 6 and any deviation.
  Mark every row "*". Rebuild the tables from the saved predictions and confirm they are identical. Push.

STEP 5 — BACKUP LIST
- After the report, write one private archive (no images, no credentials, no third-party weights) with the per-image predictions, fitted classifiers, split and fold tables and logs of A74, A75, A76, A77, A78 and A79. Tell me its path, size and sha256 and how to
  download it. Do not push it. I will destroy the machine myself.
- Send me: H1 and H2, whether masking helped or harmed with hair inside, erasure and T4 with hair inside, Part B, what went wrong, and spend.
```
