# P9 location variant — corner vs inside the lungs (machine 5; A47, A51, A59 item 5)

## PRIMARY — A51 template ROI

Counter-shortcut-half AUROC of test_counter (312 images). Corner = their pnu_spatial; inside = pnu_spatial_loc (the same letters, font and size at the A51 template's lung centroids: "R" (65.4, 111.9), "L" (164.7, 115.0)). Crossover = corner − inside, crossed seed × image bootstrap (10,000 replicates; one weight per image shared by both positions). Arms use the A51 template ROI.
SilverLining configuration (A59 item 5): rd spectral_then_spatial — 3 seed(s), mean clean-validation AUROC 0.9838 on pnu_spatial (this machine).
Descriptive (the pnu_spatial gate did not pass under any configuration, A47) unless gates.md says otherwise. A52 / A57 / A59 disclosures as in gates.md.

| method | seeds | corner | inside | crossover [corner − inside] (95 % CI) |
|---|---|---|---|---|
| ERM (their code) — corner runs at the released defaults added by machine 5, not registered | 10,11,12 | 0.009 | 0.000 | +0.009 [-0.000, +0.028] |
| SilverLining SLVR (Both) (rd) | 10,11,12 | 0.082 | 0.060 | +0.022 [-0.131, +0.183] |
| ROI masking alone (DINOv2 + linear head, template-masked) | all | 0.990 | 0.511 | +0.478 [+0.414, +0.544] |
| reference: DINOv2 + linear head, unmasked | all | 0.717 | 0.676 | +0.041 [+0.023, +0.061] |
| arm a: mask_cmc on the SilverLining classifier | 10,11,12 | 0.931 | 0.231 | +0.699 [+0.422, +0.918] |
| arm b: DINOv2 + mask_cmc | all | 0.989 | 0.786 | +0.204 [+0.158, +0.252] |
| arm c: U-MtE (label-free; information-matched) | all | 0.990 | 0.946 | +0.044 [+0.026, +0.064] |
| arm d: EfficientNet-B0 + mask_cmc | all | 0.986 | 0.005 | +0.981 [+0.967, +0.992] |

## SECONDARY — secondary, per-image PSPNet masks, no verdict (A51)

The same table with each image's own PSPNet lung mask (empty mask -> whole image) for the masked methods (ROI masking alone, arms a-d); ERM, SilverLining and the unmasked reference do not use a ROI and are repeated unchanged. No verdict (A51).

| method | seeds | corner | inside | crossover [corner − inside] (95 % CI) |
|---|---|---|---|---|
| ERM (their code) — corner runs at the released defaults added by machine 5, not registered | 10,11,12 | 0.009 | 0.000 | +0.009 [-0.000, +0.028] |
| SilverLining SLVR (Both) (rd) | 10,11,12 | 0.082 | 0.060 | +0.022 [-0.131, +0.183] |
| ROI masking alone (DINOv2 + linear head, per-image-PSPNet-masked) | all | 0.989 | 0.664 | +0.326 [+0.270, +0.382] |
| reference: DINOv2 + linear head, unmasked | all | 0.717 | 0.676 | +0.041 [+0.023, +0.061] |
| arm a: mask_cmc on the SilverLining classifier | 10,11,12 | 0.874 | 0.355 | +0.519 [+0.252, +0.786] |
| arm b: DINOv2 + mask_cmc | all | 0.986 | 0.831 | +0.155 [+0.117, +0.196] |
| arm c: U-MtE (label-free; information-matched) | all | 0.989 | 0.817 | +0.172 [+0.130, +0.217] |
| arm d: EfficientNet-B0 + mask_cmc | all | 0.983 | 0.071 | +0.912 [+0.880, +0.941] |
