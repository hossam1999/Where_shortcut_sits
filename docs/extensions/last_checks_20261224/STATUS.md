# A88: status log

Times are UTC. The protocol is not edited after the first fit on real labels; later facts are written here.

| Time | Fact |
|---|---|
| 2026-12-24 19:06 | Start. Machine total US$9.94 (US$0.127 per hour). Forecast: about 2 hours and US$0.30; limits 6 hours and US$1. |
| 19:10 | **Inventory** (`inventory.json`): all 76 reused feature files, tables and saved classifiers equal the hashes frozen by A74, A83, A86 and A87. The classifiers of HIBA were never saved; they are fitted again at their recorded settings and compared with the recorded hash of their weights. |
| 19:10 | **Missing: disc features of 518 test images** (BCN20000 250, PAD-UFES-20 84, HAM10000 184). Earlier studies made disc features only for images that carried a disc in one of their sets; Part 3 gives the disc to other images too. They are extracted on the GPU with A86's code, images, masks and disc places (about 5 minutes). The protocol says "CPU" for this part. |
| 19:10 | **Search for numbers that exist already:** none of the requested numbers was found in the repository. A77 has a plain classifier (N0) on the unbiased ISIC 2019 test, but with other settings (C = 3; A87 chose C = 10), so it is not the same classifier. A87's values at C = 0.3 to 30 are used from its committed predictions, not fitted again. |
| 19:10 | **Assignment of Part 3** (`assignment.json`), before any score: a fair coin per photograph, seeded by the hash of its name only. The disc is on 49.7 % of the melanomas and 50.2 % of the other images in HIBA, 49.6 % and 51.2 % in BCN20000, 52.5 % and 47.0 % in PAD-UFES-20 (330 images), 50.5 % and 50.3 % in HAM10000. |
| 19:13 | **Readings of the protocol, fixed before any fit:** (1) Part 1 scores each whole-image classifier with the disc at its training position only, as family W needs. (2) The bootstrap of Parts 1 and 3 draws patients or lesions inside each test fold (A74's and A86's estimator) with seed 20261224. (3) Part 3 also reports, as description, the difference from unmodified images, mask minus whole image, and beside them the committed values with the reversed link. (4) Part 4 reports the differences at every C with 95 % intervals; nothing is chosen. (5) If only one of the two links of Part 1 is above 0 with the disc inside, each link gets its own sentence. |
| 19:13 | **All 16 tests on made-up data pass** (section 7, step 2): equal classifiers give 0 in all parts; the 50 % assignment does not depend on the label; other test labels and other test features change no setting. |
