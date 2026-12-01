#!/bin/bash
# Machine 5, author's decision 2026-12-01 (answer 4): the A51 SECONDARY analysis — the same arms with per-image PSPNet lung masks (empty
# mask -> whole image), labelled "secondary, per-image PSPNet masks, no verdict". Arms b, c, d features, arm a features (the same target
# configurations as the primary analysis), heads; then the per-image comparison and location tables.
#   nohup scripts/replication/m5_p9_secondary.sh > /workspace/logs/p9m5/secondary.log 2>&1 &
R=/workspace/Where_shortcut_sits; Q=$R/scripts/replication; PY=/workspace/envs/silverlining/bin/python; V=$R/.venv/bin/python
L=/workspace/logs/p9m5; export WTSS_DATA=/workspace/data NO_ALBUMENTATIONS_UPDATE=1
export SLVR_PNU_DIR=/workspace/data/medmnist/pneumoniamnist_224.npz SLVR_LOC_CENTROIDS=/workspace/data/replication/silverlining/loc_centroids.npz
log(){ echo "$(date -u +%F_%T) $*"; }
cd $R
for st in pnu_spatial pnu_spatial_loc pnu_spectral pnu_both; do
  $V $Q/p9_arms.py features_bc --setting $st --roi perimage > $L/arms_bc_${st}_pi.log 2>&1 && log "bc $st pi done" || log "FAILED bc $st pi"
  $V $Q/p9_arms.py armd --setting $st --roi perimage --workers 16 > $L/arms_d_${st}_pi.log 2>&1 && log "armd $st pi done" || log "FAILED armd $st pi"
done
declare -A CLONE=( [rd]=/workspace/third_party/silverlining [a49]=/workspace/third_party/silverlining_a49 [a52]=/workspace/third_party/silverlining_a52 )
declare -A RUNS=( [rd]=/workspace/runs/rd [a49]=/workspace/runs/slvr [a52]=/workspace/runs/slvr_a52 )
declare -A VDIR=( ["SLVR (Spatial)"]=spatial ["SLVR (Spectral)"]=spectral ["SLVR (Both)"]=spectral_then_spatial )
for st in pnu_spatial pnu_spectral pnu_both; do
  cfg=$($V -c "import json;print(json.load(open('$R/results/replication/silverlining/gates.json'))['setting_verdict']['$st']['target_cfg'])")
  var=$($V -c "import json;print(json.load(open('$R/results/replication/silverlining/gates.json'))['setting_verdict']['$st']['target_variant'])")
  SLVR_CLONE=${CLONE[$cfg]} SLVR_RUNS=${RUNS[$cfg]} $PY $Q/p9_features_a.py $st ${VDIR[$var]} perimage > $L/arms_a_${st}_pi.log 2>&1 && log "arm a $st pi done" || log "FAILED arm a $st pi"
done
SLVR_CLONE=/workspace/third_party/silverlining_rd_loc SLVR_RUNS=/workspace/runs/rd_loc $PY $Q/p9_features_a.py pnu_spatial_loc spectral_then_spatial perimage > $L/arms_a_loc_pi.log 2>&1 && log "arm a loc pi done" || log "FAILED arm a loc pi"
for st in pnu_spatial pnu_spatial_loc pnu_spectral pnu_both; do
  OMP_NUM_THREADS=8 $V $Q/p9_arms.py heads --setting $st --roi perimage > $L/heads_${st}_pi.log 2>&1 && log "heads $st pi done" || log "FAILED heads $st pi"
done
log M5_SECONDARY_DONE
