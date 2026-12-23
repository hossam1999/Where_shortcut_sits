# Test populations (A80 Part 5)

Aggregates only. Script: `scripts/replication/extensions/final_outputs/fo_population.py`. Diagnosis, age, sex, body site, lesion and patient IDs come from ISIC's public metadata (read 2026-12-23); BCN20000's diagnoses are its own nine classes.

| File | Content |
|---|---|
| `counts.csv` | images, positives, groups, lesion and patient IDs, missing values, age quartiles |
| `distributions.csv` | diagnosis, malignancy, sex, age and body site; for A79 also by hair group |

- **No cell below 5 is shown.** Small categories are pooled so that none follows by subtraction. A category without a row for a column has no image there.
- **MSKCC's label 1 is not melanoma alone:** 1,194 of 2,386 positives are melanoma, 683 basal cell and 456 squamous cell carcinomas. 1,199 of the images are melanoma in ISIC's metadata, so 5 melanomas (all in situ) carry label 0.
- **Lesion and patient IDs** are incomplete in ISIC; `counts.csv` gives the number of images without one. "Groups used by the study" is the unit of its bootstrap.
- ISIC gives age rounded to 5 years.
