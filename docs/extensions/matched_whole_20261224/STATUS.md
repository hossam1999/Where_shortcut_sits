# A86: status log

Times are UTC. The protocol is not edited after the first fit on real labels; later facts are written here.

| Time | Fact |
|---|---|
| 2026-12-24 11:07 | Start. Machine total US$8.88 at the start of A86. |
| 11:16 | **Inventory.** On this machine and equal to their earlier hashes: images, masks, disc places and W blocks of BCN20000, PAD-UFES-20 and HAM10000; A84's committed T4 predictions (`inventory.json`). **Missing**, because they stayed on an earlier machine and were never committed: the saved predictions of A1 in BCN20000 and PAD-UFES-20, of T0 and of C2 in all three sets, and the masked-view features. The saved predictions of A1 in HAM10000 (am. 16) are in the repository; their images and labels equal this machine's test set, row for row. |
| 11:16 | **Difference from section 1:** "its saved predictions are used" is possible only for HAM10000. By section 6, rule 1, a missing file is rebuilt by its original script: A1 in BCN20000 and PAD-UFES-20, T0 and C2 are fitted again with the original code (`ablate.Arm("A1")`, `stages.fit8`, `x1.fit_c`) **at their recorded settings**; nothing is chosen again. The check with tolerance 1e-9 is therefore possible only for the saved HAM10000 predictions against their recorded AUROC. |
| 11:16 | The masks of BCN20000 and PAD-UFES-20 come from the retrained U-Net (A74, A80, A84), so a few images differ from the first study: 9,688 to 9,705 training images per BCN20000 split (recorded 9,699 to 9,715); PAD-UFES-20 1,515 training and 330 test images (recorded 1,513 and 329). HAM10000 uses the official masks: 7,837 training images, as recorded. Mask, whole image, T0, the remedies, C2 and T4 always use the same images. |
| 11:16 | **Rule set now, before any refit was compared:** a rebuilt classifier is accepted if its AUROC is within 0.01 of the recorded one in every cell (A84's limit). If one is not, nothing new is scored and the author is asked. |
| 11:16 | The guard that stops an arm when more than half of its settings fail (A8) is not used for B1, E0 and R0: section 6, rule 5, excludes a failed setting and reports an arm as failed only if no setting is usable. |
| 11:16 | "The other position at test" is computed for BCN20000 and PAD-UFES-20, as section 1 lists, so loss and interaction are given for these two sets. |
| 11:16 | The 16 tests on made-up data pass (section 6, step 2). The visible-disc subset (A74's rule) was computed without labels (`visible.json`): the marked test images whose disc is at least half visible at both positions are 91 % (BCN20000), 93 % (PAD-UFES-20) and 50 % (HAM10000). |
| 11:16 | Masked-view features are being rebuilt on the GPU; whole-view features follow. Forecast: about 3 hours of GPU time, 4 hours and US$0.80 in all; limits 10 hours and US$2. |
