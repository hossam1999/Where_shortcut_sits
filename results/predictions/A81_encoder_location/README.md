# Per-image predictions of A81

Approved in section 7 of `docs/extensions/encoder_location_20261223/PROTOCOL.md`. Public ISIC image IDs, labels, scores and anonymous group numbers only. The columns are those of `../README.md`; `model` also names the encoder. Rows, labels, sets and group numbers equal A74's (HIBA: A1-in, A1-out) and A79's main design (M0, N0); only the score differs. Made by `el_run.py publish`; `el_run.py verify` recomputes every statistic from these files.

| File | Rows | Images | sha256 |
|---|---|---|---|
| `HIBA/DL.csv.gz` | 7,314 | 1,219 | `0ac5b9814f4fc4c703be0748354cdfb2f9fd828c6363702b0b12c9ebc936e677` |
| `hair/DL.csv.gz` | 72,184 | 12,594 | `e1a1c59d12360e7aadf9eb765263cfc95c79ff89437b6775e1437754c8553379` |
| `HIBA/DINO.csv.gz` | 7,314 | 1,219 | `27aeb79b786dec7ad8387750507ea4b9a4147d4c333b71179876edf4b855b633` |
| `hair/DINO.csv.gz` | 72,184 | 12,594 | `22bc0413f9d62508c5d05cc4ee8ece9aac65a2b646b02cf4c365bf813bcaa2e8` |
