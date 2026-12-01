#!/bin/bash
# P11 (A62): their code, unchanged (f88bddb), through the logging-only launcher p11_train_logged.py (per-image test scores).
# 1) MedImageInsight features once into a fresh P11-only cache; 2) ERM* (standard, BCE selection, 10 final runs, seeds 42-51);
# 3) DCSM (dataset_score_matching, fairness selection, 50 GPSampler trials on validation, then 10 final runs) with the A59/A62
# futility rule: if final run 1 (index 0) has misaligned AUROC < 0.640, DCSM stops ("failed by futility after 1 run").
set -u
R=/workspace/Where_shortcut_sits; C=/workspace/third_party/kina_calibration_upstream; PY=/workspace/envs/kina/bin/python
P=/workspace/p11; L=/workspace/logs/p11.log
export MEDIMAGEINSIGHT_REPO=/workspace/models/MedImageInsights WANDB_MODE=disabled
COMMON="backbone=medimageinsight use_cached_features=true epochs=75 batch_size=64 data_dir=/workspace/data/chexpert csv_dir=$C/csv_data features_dir=$P/features_cache out_dir=$P/runs"
log(){ echo "$(date -u +%F_%T) $*" | tee -a $L; }
cd $C
if [ ! -f $P/features_cache/medimageinsight_test_misaligned.pt ]; then
  log "feature extraction start"
  $PY extract_features.py --backbone medimageinsight --data_dir /workspace/data/chexpert --csv_dir $C/csv_data --features_dir $P/features_cache \
     --batch_size 32 --num_workers 16 > $P/extract.log 2>&1 || { log "FAILED feature extraction"; exit 1; }
  log "features: $(ls $P/features_cache | tr '\n' ' ')"
fi
if [ ! -f $P/scores/erm/final_run_9.json ]; then
  log "ERM* start"
  P11_SCORES_DIR=$P/scores/erm $PY $R/scripts/replication/p11_train_logged.py --no_wandb --study_name p11_erm_star --n_trials 50 --n_eval_runs 10 \
     method=standard select_chkpt_on=bce $COMMON > $P/erm.log 2>&1 || { log "FAILED ERM*"; exit 1; }
  log "ERM* done: $(ls $P/scores/erm | wc -l) files"
fi
if [ ! -f $P/scores/dcsm/final_run_9.json ] && [ ! -f $P/scores/dcsm/FUTILITY ]; then
  log "DCSM start"
  P11_SCORES_DIR=$P/scores/dcsm $PY $R/scripts/replication/p11_train_logged.py --no_wandb --study_name p11_dcsm --n_trials 50 --n_eval_runs 10 \
     method=dataset_score_matching select_chkpt_on=fairness $COMMON > $P/dcsm.log 2>&1 &
  pid=$!
  until [ -f $P/scores/dcsm/final_run_0.json ] || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  if [ -f $P/scores/dcsm/final_run_0.json ]; then
    m=$(python3 -c "import json;print(json.load(open('$P/scores/dcsm/final_run_0.json'))['test/auroc_misaligned'])")
    log "DCSM final run 1 misaligned AUROC $m (futility threshold 0.640)"
    if python3 -c "import sys;sys.exit(0 if $m < 0.640 else 1)"; then
      kill $pid; sleep 3; pkill -P $pid 2>/dev/null; echo "$m" > $P/scores/dcsm/FUTILITY; log "DCSM FAILED BY FUTILITY after 1 run (A59/A62); runs 2-10 skipped"
    fi
  fi
  wait $pid; log "DCSM process ended rc=$? ($(ls $P/scores/dcsm | grep -c json) final runs scored)"
fi
log "COMPETITOR DONE"
