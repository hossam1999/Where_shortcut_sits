# A84: status log

Times are UTC. The protocol is not edited after the first fit on real labels; later facts are written here.

| Time | Fact |
|---|---|
| 2026-12-23 21:46 | Start. Machine total US$6.71 at the start of A84. |
| 21:56 | Tests of section 6 step 2 passed on made-up data and pushed: weights of 1 give T3 and T4 back within 1e-8, weight 2 equals the same original twice, raking reaches its targets, test labels change nothing. |
| 21:55 | Not on this machine: HAM10000 images, PAD-UFES-20 images, the lesion crops of ISIC 2018, ISIC 2019, HIBA and the hair set, masks and disc renders of 3,066 ISIC 2019 images used only by the bias-0.9 sets. All but PAD-UFES-20 are being rebuilt with the committed code from the recorded sources. |
| 21:56 | HAM10000 lesion masks: the copy approved by the author for A74 (10,015 files, 10,965,060 bytes, as recorded). HAM10000 split file equal to its recorded sha256. |
| 22:00 | `inventory.json`: 41 reused files equal their frozen hashes; 51 committed numbers reproduced from `results/predictions/`, largest difference 1e-16. T4: 0.689 (ISIC 2018), 0.724 (ISIC 2019, bias 1). RW-all: 0.815, 0.746. |
| 22:01 | PAD-UFES-20: the three official image archives (Mendeley Data zr7vgbcyr2, version 1) are behind a browser check, which is not bypassed. The copy inside the benchmark archive is resized to 400 pixels and is not the registered source. The author is asked for the files. |
| 22:03 | Solver: the 15 settings of a grid are fitted side by side; each has its own L-BFGS-B run with the registered start, limits and tolerance (CPU, float64). HIBA fold 0, T4: A74's setting and validation score come back exactly (0.95752). |
| 22:09 | HAM10000: 10,015 images (2,770,215,559 bytes, as recorded). Training set after the feasibility rule equal to the recorded one: 7,837 originals, 1,537 malignant, 2,034 marked. 19,578 renders audited, no pixel changed outside the disc. Lesion groups come from the official ISIC 2019 metadata, because the earlier cluster table is not on this machine. |
| 22:18 | Lesion crops of HIBA and ISIC 2018 done. Selection fits run beside the GPU. |
| 22:25 | Scoring, publishing and statistics code pushed before any test score; rehearsed with random numbers in place of the A84 classifiers. PAD-UFES-20 image names hold patient and lesion numbers, so its committed predictions will carry image numbers instead. |
| 22:26 | Addendum 1 (place of reporting, author's decision) read; no A84 test score existed at that time. The verdict text of the code follows it; tests, limits and the choice are unchanged. |
| 22:28 | Author approved the PAD-UFES-20 images from the Kaggle mirror `mahdavi1202/skin-cancer` (CC BY 4.0), the source of the earlier study. |
| 22:35 | PAD-UFES-20 checked. `metadata.csv`: the mirror's copy has other number formats; written back in the official format it equals the recorded sha256 (`14d14523…`). Images: 2,298 of 2,298, built with the lines of `fetch.py`; total 167,057,524 bytes, equal to the recorded listing. The recorded `listing_sha1` (`98136cd7…`) could **not** be reproduced: it depends on the raw directory order of the earlier machine, no hash in sorted order was recorded, and eight natural orders were tried. File order is the likely reason but is not proven. |
| 22:37 | PAD-UFES-20 masks and disc places (retrained U-Net). Training set after the feasibility rule: 1,515 originals (recorded 1,513), 771 benign (769), 744 malignant (744), 741 marked (741). 4,328 renders audited, no pixel changed outside the disc. T3 and T4 are refitted on these same images. |
| 22:40 | The scoring code was rehearsed on parts 1, 2, 4, 5 and 6 with random classifiers in a scratch folder: it writes the expected rows and refuses a second run. No fitted A84 classifier was used. Statistics, publishing and the two-threshold measures were rehearsed with random scores. |
| 00:40 | Features done and hashed (`features.json`, 20 files): crops of HIBA, ISIC 2018, ISIC 2019 and PAD-UFES-20, W blocks of PAD-UFES-20, disc copies for ISIC 2019 bias 0.9. HAM10000 and the hair crops follow. |
| 00:40 | **Deviation in order:** the V3 selection fits of HIBA and ISIC 2018 ran before the hashes of their crops were pushed (section 6 allows only V1 and V2 to start earlier). The crop files were complete before those fits and have not been written since (file times 21:59 to 22:17 UTC). No test score exists. |
| 00:40 | Scoring rehearsed with random classifiers for all seven parts except HAM10000, whose features are not ready. |
| 02:20 | HAM10000 W blocks and lesion crops done and hashed (`features.json`, 26 files; the 20 earlier hashes unchanged). No HAM10000 fit has run yet. The hair crops follow. |
| 02:22 | Part 3 scoring, publishing and statistics rehearsed for HAM10000 with random classifiers (4-block and 6-block); a second run is refused. Every part is now rehearsed. No fitted A84 classifier was used. |
| 02:48 | Hair crops: the unmodified images are done; the disc versions stopped at the first image, before any feature was written. Cause: A79's `place.csv` leaves the disc hashes empty for images that A77 had rendered, because those hashes stand in A77's own table. `cm_feats.py` now takes them from there; the check of every input against its audited hash stays (600 sampled disc images equal). No fit used these files and no test score exists. |
