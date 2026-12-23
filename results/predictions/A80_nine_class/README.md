# Per-image predictions of the nine-class models (A80 Part 2, BCN20000)

Committed with the author's approval of 2026-12-23. Public ISIC image IDs, labels, probabilities and anonymous group numbers only. Made by `fo_bcn.py export`; `fo_bcn.py recompute` rebuilds every table of `results/extensions/final_outputs_20261223/nine_class/` from this file alone.

`bcn20000.csv.gz`: 46,503 rows, 6,813 images, sha256 `35a26173b82b77bdfba1d9e0a06de32264bb2b3fabb290af7ed41d7b710e56dd`

| Column | Meaning |
|---|---|
| image | public ISIC image ID |
| split | test set of the released split, or of a lesion-disjoint split rs0 to rs4 |
| model | R0 (PanDerm-L probe), WZ, T4-9-Z |
| test_condition | unmodified; disc inside or disc outside (WZ and T4-9-Z, rs0 to rs4, images where both positions are possible) |
| label | 0 melanoma, 1 squamous cell carcinoma, 2 nevus, 3 basal cell carcinoma, 4 seborrheic keratosis, 5 actinic keratosis, 6 solar lentigo, 7 dermatofibroma, 8 vascular lesion |
| p0 to p8 | probability of each diagnosis, same order |
| group | lesion (bootstrap unit) as an anonymous number, in the sort order of the original names |

In the disc versions only part of the images carry the disc: `wtss.synthetic.presence_vector(ids with the suffix .JPG, label == 0, 0, "test_rev")`. The others keep their unmodified probabilities. `manifest.json` also holds each fit's settings.
