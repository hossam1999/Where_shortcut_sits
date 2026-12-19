# Reporting note for `p4_timing.json` (A7 timing, PROTOCOL.md §4) — 2026-12-19 01:12 UTC, author's instruction

`p4_timing.json` is the original result and is unchanged. Nothing was rerun or rescored for this note.

| run (same 96 PAD E5 images, same process, run in this order) | original result: wall time per image (`p4_timing.json`) | loop only, from the same run (`timing.jsonl`, private) |
|---|---|---|
| masked only (A7 lesion features) | **0.4225 s** | 0.102 s (9.83 s / 96) |
| masked + ring (A1-A6 lesion block) | **0.1854 s** | 0.185 s (17.80 s / 96) |

- The wall time spans the whole `v8feats.run` call. The masked-only run came first, so it alone includes the one-off PanDerm-L encoder load: the encoder is held in a module global, and the second run reuses it. It also includes the first-call CUDA and DataLoader start-up. Together these account for about 30.7 s of its 40.6 s.
- The loop measurement starts after the encoder is ready and covers extraction of the 96 images only. It is reported separately here, as a descriptive figure. It does not replace the original result.
- No end-to-end speed-up is claimed from either pair of numbers. The two wall times are not comparable with each other, because of the load in the first run.
- The `a7_timing` docstring ("includes model loading (one-off) in both") is inaccurate for the second run. The code is unchanged; this note is the correction of record.
