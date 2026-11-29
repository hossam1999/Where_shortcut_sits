#!/bin/bash
# Machine 3 order (A50, A51): P9 their methods -> P9 arms b, c, d features for the 3 settings (PRIMARY template ROI, then the
# SECONDARY per-image PSPNet ROI) -> P9 location variant (their methods; letters on the template lung centroids) -> location arms
# (template, then per-image) -> P8 DISC faithfulness. Arm a features (after each gate picks the best variant), heads and
# comparisons are run by hand after each gate is reported.
#   nohup scripts/replication/m3_master.sh > /workspace/logs/m3_master.log 2>&1 &
export WTSS_DATA=${WTSS_DATA:-/workspace/data}; R=/root/Where_shortcut_sits; Q=$R/scripts/replication; V=$R/.venv/bin/python
log(){ echo "$(date -u +%F_%T) $*"; }
until grep -q P9_QUEUE_DONE /workspace/logs/m3_p9_queue.log; do
  grep -q FAILED /workspace/logs/m3_p9_queue.log && ! pgrep -f m3_p9_queue.sh >/dev/null && { log "P9 queue stopped with a failure"; exit 1; }
  sleep 60; done
arms(){ # setting roi
  $V $Q/p9_arms.py features_bc --setting $1 --roi $2 > /workspace/logs/p9_bc_$1_$2.log 2>&1 && log "bc $1 $2 done" || { log "FAILED bc $1 $2"; exit 1; }
  $V $Q/p9_arms.py armd --setting $1 --roi $2 > /workspace/logs/p9_armd_$1_$2.log 2>&1 && log "armd $1 $2 done" || { log "FAILED armd $1 $2"; exit 1; }
}
for roi in template perimage; do for s in pnu_spatial pnu_spectral pnu_both; do arms $s $roi; done; done
$Q/m3_p9_loc_queue.sh > /workspace/logs/m3_p9_loc_queue.log 2>&1; grep -q P9_LOC_QUEUE_DONE /workspace/logs/m3_p9_loc_queue.log || { log "FAILED loc queue"; exit 1; }
log "loc queue done"
for roi in template perimage; do arms pnu_spatial_loc $roi; done
$Q/m3_p8_faith_queue.sh > /workspace/logs/m3_p8_faith.log 2>&1; log "P8 faithfulness queue ended: $(tail -1 /workspace/logs/m3_p8_faith.log)"
log M3_MASTER_DONE
