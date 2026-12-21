# Correction to REPORT.md §4 (bootstrap seed) — added 2026-12-21 UTC

REPORT.md §4 states that the 20,000 paired bootstrap draws used seed 20261221. The recorded seed in
`isicx_results.json` is **20261220**. PROTOCOL.md planned 20261221; the run used 20261220. All intervals and p-values in
REPORT.md are the ones computed with the recorded seed, so no number changes. The manuscript supplement already states
"Planned seed 20261221, recorded seed 20261220".

REPORT.md is left unchanged so that it still matches SHA256SUMS; this file is the record of the correction.
