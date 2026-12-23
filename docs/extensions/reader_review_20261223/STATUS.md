# A82 reader review: status

All times are UTC. The answers are not analysed until a completed form comes back (protocol section 6).

- 2026-12-23 18:24: **form built and checked.** 160 items (150 photographs, 10 repeats), 84 pages, 23.9 MB.
  - **Draw:** made once with seed 20261223 from the sorted IDs; no photograph was replaced for its looks. The six photographs described in A80 were left out before the draw.
  - **Licences:** looked up in ISIC's metadata for all 13,813 candidates. Items by licence: CC-BY-NC 117, CC-BY 31, CC-0 12.
  - **Section 5 checks, all on the final file (sha256 `021ca677dba00c65c67c16a0a03b6f3d31960a5c386d0d8746a0416cc32739f9`):** 160 of 160 outlines equal the study mask; the 10 repeats are identical and at least 40 items later; all 1,602 fields were filled by script, saved and read back with two libraries; no metadata in the 152 images; no group, diagnosis, score or file name in text, field names, bookmarks or metadata.
  - **Pages looked at:** all 84, as contact sheets. After that only page 1 changed (its example pictures were made slightly smaller, because one line of text ran past the margin). Every automatic check was run again on the new file, and page 1 was looked at again.

## Deviations and notes
- **Item 83 is printed at 178 dpi, below the registered 200.** Its source is only 527 pixels wide. It was not enlarged and not replaced.
- **JPEG:** the images are stored as JPEG (quality 93), so they are not bit-identical to the source. The largest mean difference from the source is 2.3 of 255 and the largest mean colour shift 0.11.
- **Worked examples:** ISIC_0000161 and ISIC_0011215, both CC-0, neither among the items. Their answers were written by the agent, not by a clinician.
- **The image IDs in the last pages can be looked up in the ISIC archive.** The reader is asked not to open these pages before finishing.
- **Send the reader only the three files in `reader/`, never a link to the repository:** the key is in the same repository.
