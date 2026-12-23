# Nine diagnoses on BCN20000 (A80 Part 2)

All rows are descriptive ("*"). Script: `scripts/replication/extensions/final_outputs/fo_bcn.py`. The three models were refitted at their frozen settings; nothing was selected. All three are **reproduced** under the registered limits.

| File | Content |
|---|---|
| `acceptance.json` | refitted against committed weighted F1 per split, limits, verdict, hashes of the original prediction files |
| `per_split.csv` | accuracy, balanced accuracy, weighted and macro F1 per model and split, with settings |
| `measures.csv` | the same, and recall and precision of each diagnosis, with 95 % intervals; paired differences between models |
| `confusion_matrices.csv` | raw counts (`images`) and share of the true class (`row_share`), per split and summed over the five lesion-disjoint splits |
| `disc_test.csv` | WZ and T4-9-Z with the disc inside and outside the lesion (reversed test, lesion-disjoint splits) |

- **Models.** R0: PanDerm-L linear probe. WZ: whole image and lesion crop, unmodified training images. T4-9-Z: the same input with disc copies, erasure and the pair term.
- **Released split: 1,123 of its 1,242 test images show a lesion that is also in training.** The lesion-disjoint splits have none, so they are the better guide to new lesions.
- **Intervals.** 10,000 draws, seed 20261227, lesions resampled; for the lesion-disjoint mean the five splits are resampled too. The five test sets share no image, so the summed matrix counts each of its 6,207 images once.
- **Rare diagnoses** (dermatofibroma, vascular lesion, solar lentigo) have few test images and wide intervals. An interval of 1 to 1 only means that no error occurred. `splits_defined` below 5: the precision is undefined in a split where the diagnosis was never predicted, and the mean uses the others.
- **Disc test.** Test images where both disc positions are possible (6,039 over the five splits; 4,386 carry the disc). `unmodified` uses the same images.
- **Per-image probabilities:** `results/predictions/A80_nine_class/`. `fo_bcn.py recompute` rebuilds these tables from them.
