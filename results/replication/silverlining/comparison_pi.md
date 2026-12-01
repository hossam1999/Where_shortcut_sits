
## SECONDARY — secondary, per-image PSPNet masks, no verdict (A51)

The same comparison with each image's own PSPNet lung mask (left ∪ right, p > 0.5; an empty mask falls back to the whole image) instead of the fixed template. A51: the per-image masks depend on the diagnosis (opacified lung left out, empty masks), so this analysis carries no verdict.

Counter-shortcut-half AUROC of test_counter (312 images; A49). Target per setting (A57): the passing configuration's best variant, else (second-tier, descriptive) the best configuration run (gates.md). Crossed seed × image bootstrap, 10,000 replicates; arm a paired seed by seed, arms b–d (one run) with every target seed. Holm family = comparisons in reproduced settings (0). Arms a, b, d use the shortcut flags at training time; SilverLining needs none, so arm c is the information-matched comparison.

| setting | target (theirs) | arm | ours | theirs | Δ [95 % CI] | Holm p | Holm-adjusted CI | verdict |
|---|---|---|---|---|---|---|---|---|
| pnu_spatial (not reproduced) | rd SLVR (Both) (seeds 10,11,12) | a: mask_cmc on the target's classifier | 0.874 | 0.082 | +0.792 [+0.667, +0.890] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spatial (not reproduced) | rd SLVR (Both) (seeds 10,11,12) | b: DINOv2 + mask_cmc | 0.986 | 0.082 | +0.905 [+0.769, +0.990] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spatial (not reproduced) | rd SLVR (Both) (seeds 10,11,12) | c: U-MtE (label-free; information-matched) | 0.989 | 0.082 | +0.908 [+0.771, +0.992] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spatial (not reproduced) | rd SLVR (Both) (seeds 10,11,12) | d: EfficientNet-B0 + mask_cmc | 0.983 | 0.082 | +0.902 [+0.765, +0.987] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spectral (not reproduced) | rd SLVR (Spectral) (seeds 10,11,12) | a: mask_cmc on the target's classifier | 0.770 | 0.706 | +0.064 [+0.014, +0.113] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spectral (not reproduced) | rd SLVR (Spectral) (seeds 10,11,12) | b: DINOv2 + mask_cmc | 0.972 | 0.706 | +0.266 [+0.201, +0.334] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spectral (not reproduced) | rd SLVR (Spectral) (seeds 10,11,12) | c: U-MtE (label-free; information-matched) | 0.971 | 0.706 | +0.265 [+0.201, +0.332] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spectral (not reproduced) | rd SLVR (Spectral) (seeds 10,11,12) | d: EfficientNet-B0 + mask_cmc | 0.825 | 0.706 | +0.119 [+0.052, +0.186] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_both (not reproduced) | a49 SLVR (Both) (seeds 10) | a: mask_cmc on the target's classifier | 0.674 | 0.009 | +0.665 [+0.602, +0.726] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_both (not reproduced) | a49 SLVR (Both) (seeds 10) | b: DINOv2 + mask_cmc | 0.977 | 0.009 | +0.969 [+0.936, +0.989] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_both (not reproduced) | a49 SLVR (Both) (seeds 10) | c: U-MtE (label-free; information-matched) | 0.974 | 0.009 | +0.965 [+0.933, +0.986] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_both (not reproduced) | a49 SLVR (Both) (seeds 10) | d: EfficientNet-B0 + mask_cmc | 0.802 | 0.009 | +0.793 [+0.736, +0.847] | — | — | secondary, per-image PSPNet masks, no verdict |

Notes:
