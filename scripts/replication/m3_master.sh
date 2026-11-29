#!/bin/bash
# Machine 3 chain (A50, A51; author 2026-11-29 ~21:15 "make parallel experiments to finish faster"). GPU memory sets what can
# share: P9's own runs use 11.6-12.8 GB of 16; P8 ERM runs 2.1 GB (started beside P9 by hand, PHASE=erm); P8 DISC runs 3.1-3.4 GB
# (do not fit beside P9); arm-feature jobs (DINOv2 inference, EfficientNet-B0 training) are small.
#   1. wait for the P9 queue (their runs, 3 settings);
#   2. in parallel: lane A = P8 DISC faithfulness (waits for the ERM phase via the queue's lock, then DISC 1->5);
#                   lane B = arms b, c, d features for pnu_spatial, pnu_spectral, pnu_both and pnu_spatial_loc, primary template ROI
#                            then the secondary per-image ROI (the location arms need only the location renders);
#   3. after both lanes (author 2026-11-30, order A): the A52 paper-version runs (3 settings), then the location variant's
#      released-code runs, then its A52 paper-version runs (all SilverLining jobs alone: 11.6-12.8 GB).
# Arm a features, heads, gates and comparisons are run by hand after each gate is reported.
#   nohup scripts/replication/m3_master.sh > /workspace/logs/m3_master.log 2>&1 &
export WTSS_DATA=${WTSS_DATA:-/workspace/data}; R=/root/Where_shortcut_sits; Q=$R/scripts/replication; V=$R/.venv/bin/python
log(){ echo "$(date -u +%F_%T) $*"; }
until grep -q P9_QUEUE_DONE /workspace/logs/m3_p9_queue.log; do
  grep -q FAILED /workspace/logs/m3_p9_queue.log && ! pgrep -f m3_p9_queue.sh >/dev/null && { log "P9 queue stopped with a failure"; exit 1; }
  sleep 60; done
log "P9 queue done; lanes start"
$Q/m3_p8_faith_queue.sh > /workspace/logs/m3_p8_faith.log 2>&1 &
LANE_A=$!
arms(){ # setting roi
  $V $Q/p9_arms.py features_bc --setting $1 --roi $2 > /workspace/logs/p9_bc_$1_$2.log 2>&1 && log "bc $1 $2 done" || { log "FAILED bc $1 $2"; return 1; }
  $V $Q/p9_arms.py armd --setting $1 --roi $2 > /workspace/logs/p9_armd_$1_$2.log 2>&1 && log "armd $1 $2 done" || { log "FAILED armd $1 $2"; return 1; }
}
for roi in template perimage; do for s in pnu_spatial pnu_spectral pnu_both pnu_spatial_loc; do arms $s $roi || exit 1; done; done
log "lane B (arm features) done; waiting for lane A (P8)"
wait $LANE_A; log "P8 faithfulness queue ended: $(tail -1 /workspace/logs/m3_p8_faith.log)"
$Q/m3_p9_a52_queue.sh pnu_spatial pnu_spectral pnu_both > /workspace/logs/m3_p9_a52_queue.log 2>&1
grep -q P9_A52_QUEUE_DONE /workspace/logs/m3_p9_a52_queue.log || { log "FAILED A52 queue"; exit 1; }; log "A52 queue (3 settings) done"
$Q/m3_p9_loc_queue.sh > /workspace/logs/m3_p9_loc_queue.log 2>&1; grep -q P9_LOC_QUEUE_DONE /workspace/logs/m3_p9_loc_queue.log || { log "FAILED loc queue"; exit 1; }
log "loc queue done"
$Q/m3_p9_a52_queue.sh pnu_spatial_loc > /workspace/logs/m3_p9_a52_loc_queue.log 2>&1
grep -q P9_A52_QUEUE_DONE /workspace/logs/m3_p9_a52_loc_queue.log || { log "FAILED A52 loc queue"; exit 1; }; log "A52 loc queue done"
log M3_MASTER_DONE
