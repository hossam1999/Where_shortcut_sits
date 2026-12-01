#!/bin/bash
# Machine 5 P9 chain (A57, A59, A60). GPU jobs run one at a time (side-by-side measured: a second GPU job slowed the patch-7
# debiaser from 41 to 56 s per epoch, > 10 %, so it is not allowed); CPU-only jobs beside them are capped at 2 threads.
#   1. item 6 (released defaults; m5_p9_queue.py item6) -- already started by hand at 01:03 UTC; waited for here
#   2. item 7 diagnostics of the released-defaults debiasers
#   3. item 8 (A52 paper version: pnu_spectral, pnu_both), item 9 (A49 pnu_both)
#   4. item 7 diagnostics of the A49 / A52 debiasers trained here
#   5. item 10: location configuration chosen by m5_p9_loc_choice.py (highest 3-seed mean clean-validation AUROC on pnu_spatial),
#      location ERM + that configuration, seeds 10-12; then our arms (features b/c, arm d) for pnu_spatial, pnu_spatial_loc,
#      pnu_spectral, pnu_both (template ROI, A51 primary)
#   nohup scripts/replication/m5_p9_master.sh > /workspace/logs/p9m5/master.log 2>&1 &
R=/workspace/Where_shortcut_sits; Q=$R/scripts/replication; PY=/workspace/envs/silverlining/bin/python; V=$R/.venv/bin/python
L=/workspace/logs/p9m5; export WTSS_DATA=/workspace/data NO_ALBUMENTATIONS_UPDATE=1
export SLVR_PNU_DIR=/workspace/data/medmnist/pneumoniamnist_224.npz SLVR_LOC_CENTROIDS=/workspace/data/replication/silverlining/loc_centroids.npz
log(){ echo "$(date -u +%F_%T) $*"; }
cd $R
until grep -q "QUEUE_END item6" $L/queue_item6.log; do sleep 30; done; log "item 6 finished"
diag(){ # clone cfg root
  for s in 10 11 12; do ls $3/s$s/*_db_$s/best.pth >/dev/null 2>&1 || continue
    SLVR_CHKPT_PATH=$3/s$s/ $PY $Q/m5_p9_diagnostics.py debiasers $1 $2 $s > $L/diag_$2_s$s.log 2>&1 && log "diag $2 s$s done" || log "FAILED diag $2 s$s"
  done; }
diag /workspace/third_party/silverlining rd /workspace/runs/rd
$PY $Q/m5_p9_queue.py item8 > $L/queue_item8.log 2>&1; log "item 8 finished"
$PY $Q/m5_p9_queue.py item9 > $L/queue_item9.log 2>&1; log "item 9 finished"
diag /workspace/third_party/silverlining_a49 a49 /workspace/runs/slvr
diag /workspace/third_party/silverlining_a52 a52 /workspace/runs/slvr_a52
CHOICE=$($PY $Q/m5_p9_loc_choice.py); log "location configuration: $CHOICE"
CFG=$(echo $CHOICE | cut -d' ' -f1); VAR=$(echo $CHOICE | cut -d' ' -f2)
for s in 10 11 12; do $PY $Q/m5_p9_queue.py step $CFG pnu_spatial_loc $s erm train >> $L/queue_item10.log 2>&1; done
for s in 10 11 12; do $PY $Q/m5_p9_queue.py variant $CFG pnu_spatial_loc $s $VAR >> $L/queue_item10.log 2>&1; done
log "item 10 SilverLining / ERM runs finished"
for st in pnu_spatial pnu_spatial_loc pnu_spectral pnu_both; do
  $V $Q/p9_arms.py features_bc --setting $st --roi template > $L/arms_bc_$st.log 2>&1 && log "bc $st done" || log "FAILED bc $st"
  $V $Q/p9_arms.py armd --setting $st --roi template --workers 16 > $L/arms_d_$st.log 2>&1 && log "armd $st done" || log "FAILED armd $st"
done
log M5_MASTER_DONE
