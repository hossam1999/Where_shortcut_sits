# HIBA: sensitivity and specificity with and without the disc (post hoc, *)

Made by `scripts/replication/extensions/marked_sensitivity/marked_sensitivity.py` from the saved A74 scores; nothing was fitted. Validation thresholds are those of A80. Marked images (971, 20 melanomas) are identified from score changes, using also DermLIP (A81), which receives the whole photograph.

`matched_specificity.csv`: sensitivity on unmodified images at equal specificity (`matched_specificity.py`). The gap between the masked classifiers shrinks to 0.031 [-0.020, 0.124] at 90 % specificity, so the 40 % / 79 % in `results.csv` reflects mainly the threshold.
