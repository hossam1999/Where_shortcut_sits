# Validation scores (A80 Part 3)

Scores of the same frozen classifiers on their own validation sets, used only for the second threshold in `results/extensions/final_outputs_20261223/binary/`. Nothing was selected with them again. Columns as in the README one folder up.

They were recomputed on 2026-12-23 because the studies had not saved them. Every classifier reproduced the validation AUROC recorded when it was selected; A74's refitted classifiers have the recorded weight hashes; A75's refitted T4 reproduces its saved test scores within 5e-12. A76 selected nothing on validation images, so for its probes this is the validation fold in the version of their training images.

| File | Rows | Images | sha256 |
|---|---|---|---|
| `A74_HIBA.csv.gz` | 7,314 | 1,219 | `e23cb334ec826f746acb7e774ed4b79a97cf6bd0fce119c3f82cba3a8a44463a` |
| `A74_MSKCC.csv.gz` | 40,908 | 6,818 | `b1a563b1d122c713a87733bd61a4041e77b1583325d6859cc411ec6765a0aec1` |
| `A76_HIBA.csv.gz` | 7,314 | 1,219 | `0675e9a66d86270e3e798f090adf3382be63bd0bee3a24ca0f96909bc86bdead` |
| `A76_MSKCC.csv.gz` | 40,908 | 6,818 | `2ece6d9775beae672878939fa559410736666c5439aa9f51bcc2f9b1e879727e` |
| `A75.csv.gz` | 4,228 | 507 | `6066237a272ca08576e668329ccb90b2fb8fed9a007c091bcbea6088717959a0` |
| `A77.csv.gz` | 121,250 | 8,883 | `10ea2e18b88ad78cc648bc22af597ad8c395741b8dfca5fb3291275ae182ddd8` |
| `A79_main_design.csv.gz` | 33,752 | 4,123 | `931bf65d198cd16baaabdf132258235c45707e3e25208cc2ee82aaca9ea70a28` |
