# A73 Amendment 3 — which benchmarks are untouched (confirmatory) and which were used before (reported)

Written and pushed **before any vF-img score** on any benchmark below. Step 3 had no score either when this was written.

**The rule (Amendment 3).** A row is "confirmatory" only if its test set had never been scored by any model of ours before vF-img.
"Our models" means every arm of this project: the September arms (a–d, U-MtE), v3 / v7 / v7L and v8–v23.

**How it was checked.** The machine compared each candidate test set against every earlier test set it holds, by ISIC image
id where ids exist:
- P16 CBDebug test splits (975 ids);
- P6 EPVT trap-set tests (11,644 ids);
- P23 Pewton test (4,058 ids);
- P26 BCN20000 test (1,242 ids);
- the HAM10000 / PAD-UFES-20 splits of E6, E7, P27 and v8–v23.

| Benchmark (Amendment 3) | Earlier scores by our models | Label |
|---|---|---|
| **HIBA** (Step 3) | none: 0 of 334 test images in any earlier test or training set | **confirmatory** |
| **MSKCC** (Step 3) | 249 of 1,664 test images were test images of P16 (CBDebug trap sets, 64) or P6 (EPVT trap sets, 234), scored by our September arms and v7L. 1,726 MSKCC images are ISIC 2018 Task 1/2 images and 1,907 are ISIC 2019 images. | **confirmatory as registered in Step 3**, with the registered sensitivity subset (test images outside ISIC 2018 Task 1/2 and ISIC 2019) reported beside; that subset excludes all 249 |
| **PATCH16** (Step 3) | none (histopathology patches; never used) | **confirmatory** |
| **Dermnet** (Step 3, A73 am. 2) | none (never used on this project) | **confirmatory** |
| HAM10000, PanDerm split `HAM_clean` (W-F1) | E6 (v7 / v7L arms R0–R7); T1 of v8–v12 | reported |
| BCN20000, PanDerm split + five lesion-disjoint re-splits | P26 (v7L and earlier arms); development of v8–v12 (BCN validation folds); E2 | reported |
| PAD-UFES-20, PanDerm's archive split (W-F1) | PAD-UFES-20 images scored in P27, E5, E7 / T3 (v8–v23) | reported |
| HAM10000 and PAD-UFES-20, DermLIP / DermFM-Zero splits (T2 / T3) | v8–v23 (about 13 versions) | reported |
| CBDebug, Bissoto trap sets 1–5 | P16 (arms a–d, U-MtE, v3, v7, v7L) | reported |
| EPVT, ISIC 2019 trap sets, bias 1 / 0.9 | P6 (arms a–d, U-MtE, v7L) | reported |
| Pewton et al., real-DCA test | P23 (arms b, c, v7L) | reported |
| B. Location: BCN20000 E2 folds | E2 (R-arms), v8 / v8L, v10 | reported |
| B. Location: PAD-UFES-20 E5 | P27, E5, v8 / v8L, v10, Step 1b / Step 2 (vF-img already scored there in Step 2) | reported |
| B. Location: CBDebug trap sets (E3 protocol) | P16 location test, E3 | reported |
| B. Location: HAM10000 DermLIP split (E5 protocol, new renders) | the test images are T2's, scored by v8–v23 (no location version before) | reported |
| B. DermLIP / CBDebug run on HIBA, MSKCC, Dermnet | competitor runs on the Step 3 test sets; vF-img's own rows there are the Step 3 confirmatory rows | reported (competitor rows) |

**Access constraints known before scoring.** These are reported as "not run" if they cannot be met without a new amendment:
- **Pewton.** The real-DCA test includes 220 Fitzpatrick17k images, which P23 took from a Kaggle mirror. The P1 rule forbids
  Fitzpatrick17k mirrors, and the P23 images are not on this machine. Only the ISIC part (its images are public) could be rebuilt.
  That would be a different test set, so it is not run unless the author amends.
- **EPVT.** The trap sets use ISIC 2019 images, which are on this machine; the trap-set CSVs come from P6's runs.
