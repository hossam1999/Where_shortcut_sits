#!/bin/bash
# Machine 5, after m5_p9_master.sh: (1) if the location configuration is the released defaults, ERM at the same defaults on pnu_spatial
# (corner, seeds 10-12) so that ERM's crossover compares like with like (machine 3's A49 ERM is reported beside); (2) gates (item 11);
# (3) arm a features (A47: mask_cmc on the SilverLining target's classifier, template ROI) for every setting whose target configuration
# was trained on this machine, and for pnu_spatial_loc from the location runs; (4) heads (CPU); (5) comparison, location, A52 coverage,
# diagnostics report, ledger.
#   nohup scripts/replication/m5_p9_after.sh > /workspace/logs/p9m5/after.log 2>&1 &
R=/workspace/Where_shortcut_sits; Q=$R/scripts/replication; PY=/workspace/envs/silverlining/bin/python; V=$R/.venv/bin/python
L=/workspace/logs/p9m5; export WTSS_DATA=/workspace/data NO_ALBUMENTATIONS_UPDATE=1
export SLVR_PNU_DIR=/workspace/data/medmnist/pneumoniamnist_224.npz SLVR_LOC_CENTROIDS=/workspace/data/replication/silverlining/loc_centroids.npz
log(){ echo "$(date -u +%F_%T) $*"; }
cd $R
until grep -q M5_MASTER_DONE $L/master.log; do sleep 30; done; log "master done"
LOCCFG=$(grep 'location configuration:' $L/master.log | tail -1 | awk '{print $4}')
if [ "$LOCCFG" = rdloc ]; then
  for s in 10 11 12; do $PY $Q/m5_p9_queue.py step rd pnu_spatial $s erm train >> $L/queue_after.log 2>&1; done; log "corner ERM (released defaults) done"
fi
$PY $Q/m5_p9_gates.py > $L/gates.log 2>&1 && log "gates done" || log "FAILED gates"
# arm a: target configuration per setting (gates.json) when its runs are on this machine
declare -A CLONE=( [rd]=/workspace/third_party/silverlining [a49]=/workspace/third_party/silverlining_a49 [a52]=/workspace/third_party/silverlining_a52 )
declare -A RUNS=( [rd]=/workspace/runs/rd [a49]=/workspace/runs/slvr [a52]=/workspace/runs/slvr_a52 )
declare -A VDIR=( ["SLVR (Spatial)"]=spatial ["SLVR (Spectral)"]=spectral ["SLVR (Both)"]=spectral_then_spatial )
for st in pnu_spatial pnu_spectral pnu_both; do
  cfg=$($V -c "import json;print(json.load(open('$R/results/replication/silverlining/gates.json'))['setting_verdict']['$st']['target_cfg'])")
  var=$($V -c "import json;print(json.load(open('$R/results/replication/silverlining/gates.json'))['setting_verdict']['$st']['target_variant'])")
  v=${VDIR[$var]}
  if [ -n "$v" ] && ls ${RUNS[$cfg]}/s*/${st}_slvr_${v}_erm_*/best.pth >/dev/null 2>&1; then
    SLVR_CLONE=${CLONE[$cfg]} SLVR_RUNS=${RUNS[$cfg]} $PY $Q/p9_features_a.py $st $v template > $L/arms_a_$st.log 2>&1 && log "arm a $st ($cfg $v) done" || log "FAILED arm a $st"
  else log "arm a $st: target $cfg $var not trained on this machine (checkpoints of machine 3 were not kept) -> not available"; fi
done
LV=$(grep 'location configuration:' $L/master.log | tail -1 | awk '{print $5}')
LR=$([ "$LOCCFG" = rdloc ] && echo /workspace/runs/rd_loc || echo /workspace/runs/slvr_loc)
LC=$([ "$LOCCFG" = rdloc ] && echo /workspace/third_party/silverlining_rd_loc || echo /workspace/third_party/silverlining_loc)
SLVR_CLONE=$LC SLVR_RUNS=$LR $PY $Q/p9_features_a.py pnu_spatial_loc $LV template > $L/arms_a_pnu_spatial_loc.log 2>&1 && log "arm a loc done" || log "FAILED arm a loc"
for st in pnu_spatial pnu_spatial_loc pnu_spectral pnu_both; do
  OMP_NUM_THREADS=8 $V $Q/p9_arms.py heads --setting $st --roi template > $L/heads_$st.log 2>&1 && log "heads $st done" || log "FAILED heads $st"
done
$V $Q/m5_p9_compare.py > $L/compare.log 2>&1 && log "comparison done" || log "FAILED comparison"
$V $Q/m5_p9_location.py > $L/location.log 2>&1 && log "location done" || log "FAILED location"
$PY $Q/m5_p9_a52_coverage.py > $L/a52cov.log 2>&1 && log "a52 coverage done" || log "FAILED a52 coverage"
$V $Q/m5_p9_diagnostics.py epochs > /dev/null 2>&1; $V $Q/m5_p9_diag_report.py > /dev/null 2>&1 && log "diagnostics report done" || log "FAILED diag report"
$V $Q/m5_p9_ledger.py > /dev/null 2>&1
log M5_AFTER_DONE
