# A83 predictions (one row per image, classifier and test condition)

Public ISIC image IDs, labels, scores and anonymous group numbers only; no age, sex or body site. Protocol and report: `docs/extensions/final_checks_20261223/`. Hashes: `manifest.json`.

| File | Content |
|---|---|
| `part1_hiba_whole_image.csv.gz` | B1-in, B1-out (whole image), HIBA. Rows ending in "visible disc subset" repeat the images whose disc is at least half visible in both positions |
| `part2_hiba_links.csv.gz` | A1-in, A1-out (mask) for five links and five random assignments; "link 70 to 30" = disc in 70 % of melanomas and 30 % of the others in training |
| `part3_isic2018_traps.csv.gz`, `part3_isic2019_traps.csv.gz` | five balancing methods on the reversed trap tests |
| `part4_hair_PD.csv.gz`, `_DL`, `_DINO` | M0 (mask) and N0 (whole image) fitted with balance weights; PanDerm-L, DermLIP PanDerm-B, DINOv2-L. The weighted AUROCs also need the weights per image, which are not published; `part4_draws.npz` in the results folder holds the bootstrap draws |

The compared classifiers of earlier studies are in `A74_loc_confirm`, `A75_cpt`, `A77_natural19` and `A79_hair_location`. Rebuild: `python scripts/replication/extensions/final_checks/fc_run.py verify 1` (also 2 and 3) and `draws4`.
