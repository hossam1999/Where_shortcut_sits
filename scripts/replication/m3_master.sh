#!/bin/bash
# Machine 3 order (A50): P9 their methods -> P9 arms b, c, d features (3 settings) -> P9 location variant (their methods) ->
# location arms -> P8 DISC faithfulness. Arm a features and all heads/comparisons are run by hand after each gate is reported.
#   nohup scripts/replication/m3_master.sh > /workspace/logs/m3_master.log 2>&1 &
export WTSS_DATA=${WTSS_DATA:-/workspace/data}; R=/root/Where_shortcut_sits; Q=$R/scripts/replication; V=$R/.venv/bin/python
log(){ echo "$(date -u +%F_%T) $*"; }
until grep -q P9_QUEUE_DONE /workspace/logs/m3_p9_queue.log; do
  grep -q FAILED /workspace/logs/m3_p9_queue.log && ! pgrep -f m3_p9_queue.sh >/dev/null && { log "P9 queue stopped with a failure"; exit 1; }
  sleep 60; done
for s in pnu_spatial pnu_spectral pnu_both; do
  $V $Q/p9_arms.py features_bc --setting $s > /workspace/logs/p9_bc_$s.log 2>&1 && log "bc $s done" || { log "FAILED bc $s"; exit 1; }
  $V $Q/p9_arms.py armd --setting $s > /workspace/logs/p9_armd_$s.log 2>&1 && log "armd $s done" || { log "FAILED armd $s"; exit 1; }
done
$Q/m3_p9_loc_queue.sh > /workspace/logs/m3_p9_loc_queue.log 2>&1; grep -q P9_LOC_QUEUE_DONE /workspace/logs/m3_p9_loc_queue.log || { log "FAILED loc queue"; exit 1; }
log "loc queue done"
$V $Q/p9_arms.py render --setting pnu_spatial_loc > /dev/null 2>&1
$V $Q/p9_arms.py features_bc --setting pnu_spatial_loc > /workspace/logs/p9_bc_loc.log 2>&1 && log "bc loc done" || { log "FAILED bc loc"; exit 1; }
$V $Q/p9_arms.py armd --setting pnu_spatial_loc > /workspace/logs/p9_armd_loc.log 2>&1 && log "armd loc done" || { log "FAILED armd loc"; exit 1; }
$Q/m3_p8_faith_queue.sh > /workspace/logs/m3_p8_faith.log 2>&1; log "P8 faithfulness queue ended: $(tail -1 /workspace/logs/m3_p8_faith.log)"
log M3_MASTER_DONE
