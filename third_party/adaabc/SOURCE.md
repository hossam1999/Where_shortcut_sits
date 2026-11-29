# P10 — Ada-ABC (Luo et al., Medical Image Analysis 105 (2025) 103629) — A48, DbP only

## Code (pinned, recorded 2026-11-29 before any Ada-ABC run)
- https://github.com/LLYXC/Ada-ABC @ `f7c2e0d5cc0e7acf5e2785d04f94493f20f741cb` (HEAD, 2025-04-22). Local `/workspace/third_party/adaabc`.
- Related: https://github.com/LLYXC/PBBL @ `03841ecdb389d1b9199546b00bb680922bb75f38` (GbP / SbP CSVs only; no drain labels).
- DbP command (`run.sh`, commented): `abc.py --dataset_tag Drain_pneumothorax_case1 --lamda 1 --xrv_weight --seed 1
  --main_batch_size 8 --main_num_epochs 50 --num_heads 4 --proportion 0.8 --bias_mlp_classifier` (paper: batch 64, A48).
- Loader `data/cxr.py:54–58` reads `df['pneumothorax']` and `df['drain']`; images from `/home/luoluyang/minghao_code/NIH-cut`
  (`data/cxr.py:110–112`; "cut" suggests a pre-processed copy, not documented).

## Released split (`dataset/csv/DbP-case1/{train,valid,test}.csv`; columns `path, pneumothorax` only — no `drain`)
| split | rows | pneumothorax | healthy | ids in NIH Data_Entry | pneumothorax label agrees with NIH | healthy = "No Finding" |
|---|---|---|---|---|---|---|
| train | 1,550 | 550 | 1,000 | 1,550 | 1,550 | 1,000 |
| valid | 300 | 100 | 200 | 300 | 300 | 200 |
| test | 600 | 200 | 400 | 600 | 600 | 400 |

Table 1 needs, among the pneumothorax images, train 500 with drain / 50 without; val 50 / 50; test 100 / 100.

## Drain-label reconstruction (2026-11-29) — **does not reproduce Table 1: stopped (A48)**
- **NEATX** (zenodo 14944064, `NIH-CX14_TubeAnnotations_NonExperts_aggregated.csv`, 3,543 NIH pneumothorax images, 1,637 with
  drain): covers **0 of the 2,450 DbP images** and **0 of their patients** (NEATX appears to exclude the patients that already
  had expert drain labels). Drain counts from NEATX: undefined for all 650 DbP pneumothorax images.
- **Oakden-Rayner et al. (2020)** expert drain labels (radiologist, NIH test set, "Hidden stratification", CHIL 2020): not found
  as a public file (paper, arXiv 1909.12475, related repositories); later papers state they were provided privately. They would
  also not cover the split: 235 of the 550 training and 51 of the 100 validation pneumothorax images, and 103 of the 200 test
  pneumothorax images, are **not** in NIH's official `test_list.txt` (counts: 315 / 49 / 97 are).
- No GitHub issues exist on either repository.
- Consequence (A48): "If any count differs, stop and report (the authors are then asked for the column)." Nothing is trained.
