# A82 — Images for a dermatologist's review (READER-20261223-v1)

Registered by the author on 2026-12-23 (UTC), before any image was drawn for this review and before any reader saw one. Later facts go to `STATUS.md` here.

## 1. Why
No clinician has checked the lesion outlines or the hair labels. The public hair masks put hair and rulers in one channel, and in five of six example photographs of the group "hair outside" the clearest marks were ruler ticks. This review measures both problems. It does **not** ask for a diagnosis and does not judge any classifier.

## 2. Images: 150 items, plus 10 hidden repeats
| Group | Images | Source |
|---|---|---|
| Hair inside the lesion | 50 (25 melanoma, 25 other) | test images of A79's main design |
| Hair outside the lesion | 50 (25 melanoma, 25 other) | the same |
| No hair | 20 (10 / 10) | the same |
| HIBA | 30 (15 / 15) | A74's eligible images |

- Drawn at random inside each cell with seed 20261223 from the sorted image IDs. No image is replaced because of how it looks. The six photographs of A80 whose hair or rulers were already described are left out of the draw.
- **Licence:** only CC-0, CC-BY and CC-BY-NC images, read per image from ISIC's public metadata. Most ISIC 2019 hair images are CC-BY-NC: sharing them for non-commercial research with attribution is allowed. The PDF says "for non-commercial research use" and lists ID, attribution and licence of every image. Any other licence is excluded.
- 10 of the 150 images, drawn with the same seed, appear a second time later in the file, at least 40 items apart, to measure how consistent the reader is.
- The order is one random shuffle. Items carry a number only.

## 3. The PDF
- Page 1: purpose, how to answer, two worked examples (images that are not among the items), expected time, and a field for initials and date. No diagnosis, group, score, data set name or hypothesis is shown before the last pages. The text says that the reader's answers will be used in a study and that no patient can be identified.
- Then two items per page. Each item: the photograph as it is (left) and the same photograph with the lesion outline of our segmentation model as a thin line (right), at least 75 mm wide each and at least 200 dpi, colours unchanged. Discs are never drawn.
- Answers as **fillable boxes** (one choice per question unless stated):
  1. Lesion outline: good / acceptable / wrong
  2. Hair: none / on the lesion / outside the lesion / both
  3. Ruler or scale marks: none / on the lesion / outside the lesion / both
  4. Other marks (more than one allowed): ink / gel bubbles / dark corner / other / none
  5. Can the image be judged? yes / no
  6. Free text, optional
- Last pages: image ID, attribution and licence per item, headed "please do not consult before finishing". No group and no diagnosis there either.
- Plain English that a dermatologist understands without machine learning knowledge. Works in Adobe Acrobat Reader and prints on A4 for answers by pen.
- **Also:** an answer sheet `answer_sheet.csv` with one row per item and the same choices, and `READ_ME_FIRST.md` with one paragraph for the reader.
- File size below 45 MB per PDF; if needed, split into two parts and say so on page 1.

## 4. Key
`key_do_not_send_to_reader.csv`: item number, image ID, group, diagnosis, repeat of which item. It stays in a separate folder `key/` and its README says not to send it to the reader.

## 5. Checks before the push
- Every image re-read from the PDF equals the source at the drawn size; every outline equals the mask used in the study; item numbers are unique; repeats match; no EXIF or other metadata; no group, diagnosis or file name visible in text, form field names, bookmarks or PDF metadata.
- Every page is rendered and looked at once for cut or unreadable content. Fields are filled by script, saved and read back.

## 6. Analysis, fixed now (run only after a completed form is returned)
- Share of outlines rated good or acceptable, with a 95 % Wilson interval, per source.
- Agreement between the hair group and the reader (none / mostly on the lesion / outside), percentage and Cohen's kappa.
- **Share of the "hair outside" and "hair inside" groups in which the reader sees no hair but a ruler,** with a 95 % interval.
- Reader consistency on the 10 repeats. With two readers: Cohen's kappa between them for questions 1 to 3.
- Unjudgeable images are counted and left out of the rest. All results are reported, whatever they show. One reader is a check of plausibility, not a reference standard; two independent readers are preferred.

## 7. Output
`results/extensions/reader_review_20261223/reader/` (PDF, answer sheet, READ_ME_FIRST), `.../key/`, code in `scripts/replication/extensions/reader_review/`. Nothing else with images is committed.
