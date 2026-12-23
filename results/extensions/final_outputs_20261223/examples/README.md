# Example photographs with the models' scores (A80, Part 4)

120 PNG files, 24 photographs, longer side at most 900 px. `examples.csv` gives ISIC ID, licence, attribution, ISIC diagnosis, rank, scores and sha256 of every file. Descriptive only ("*").

**Licences.** Only photographs that ISIC's public metadata list as CC-0 or CC-BY. Those from Hospital Italiano de Buenos Aires are CC-BY and need the attribution in `examples.csv`. They were modified here: downscaled, and in some versions with a black disc, a lesion mask or both.

**Selection.** Eight cells: disc in HIBA and MSKCC, natural hair inside and outside the lesion, each with melanoma and other lesions. In a cell the eligible photographs are ranked by how close their change in score is to the cell's median; the first three are shown. No photograph was opened before the selection.
- Disc: marked images of the reversed test whose disc is at least half visible at both positions. Change: masked classifier trained with the disc inside, score with the disc inside minus outside.
- Hair: all hair images of the test sets of A79's main design. Change: masked classifier trained with hair inside minus the one trained with hair outside.
- A melanoma also had to be a melanoma in ISIC's metadata. This matters in MSKCC only: there 65 of the 103 candidates with label 1 are not melanoma but other malignant tumours.

**Files.** `<cell>_<rank>_<ISIC ID>_<version>.png`; `_masked` is the lesion-masked view, `_outline` the outline of the lesion mask on a transparent background, same size as the photograph.

**Which score belongs to which picture.** The two masked classifiers read the masked view, T4 and whole-image erasure read the whole image. The scores are the saved test predictions, given in both rows of a version. The encoder uses the central square of each picture.

**To know before choosing.**
- Licensed photographs are few in the hair cells: 30 of 1,471 (inside, melanoma), 81 of 4,312 (inside, other), 5 of 236 (outside, melanoma) and 112 of 2,199 (outside, other). The rest are CC-BY-NC. The examples may therefore not be typical of the whole cell.
- In five of the six "hair outside" photographs the most visible dark marks are ruler ticks. The public hair masks may have counted them as hair.
- Two MSKCC melanomas (ISIC_0021970, ISIC_0023427) carry part of a red camera stamp (day and time). It is in the public original.
