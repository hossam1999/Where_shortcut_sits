#!/bin/bash
# P8 faithfulness, DISC 1->5 in memory-safe lanes (2026-11-30 10:50: three concurrent DISC runs were killed by the system OOM killer
# — ≈ 14 GB RSS each while training, more while loading the 58 x 200 concept images; ≈ 45 GB available). Rules: ≤ 2 runs at once; a
# run starts only when MemAvailable > 30 GB AND no other run started in the last 30 min (concept loading never overlaps). Same
# command as m3_p8_faith_queue.sh. Memory log: /workspace/logs/m3_p8_mem.log (MemAvailable and each run's RSS, every 30 s).
D=${WTSS_DATA:-/workspace/data}; Q=/root/Where_shortcut_sits/scripts/replication
running(){ ps -eo args | grep '^/workspace/envs/disc/bin/python run_expt.py' | grep -- '--disc' | grep -o -- '--seed [0-9]' | sort -u | wc -l; }
avail(){ awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
( while :; do echo "$(date -u +%T) avail $(avail) GB | $(ps -eo rss,args | grep '[r]un_expt.py' | grep -- '--disc' | awk '{for(i=2;i<=NF;i++) if($i=="--seed") s=$(i+1); a[s]+=$1} END {for(s in a) printf "set %s %.1f GB  ", s, a[s]/1048576}')"; sleep 30; done ) >> /workspace/logs/m3_p8_mem.log 2>&1 &
MEM=$!
last=0
for k in 1 2 3 4 5; do
  until [ "$(running)" -lt 2 ] && [ "$(avail)" -gt 30 ] && [ $(( $(date +%s) - last )) -ge 1800 ]; do sleep 60; done
  nohup $Q/m3_p8_disc_lanes.sh $k > /workspace/logs/m3_p8_lane_$k.log 2>&1 &
  last=$(date +%s); echo "$(date -u +%F_%T) started DISC $k (avail $(avail) GB)"; sleep 90
done
until [ "$(running)" -eq 0 ]; do sleep 60; done
kill $MEM; echo "$(date -u +%F_%T) ALL_DISC_LANES_DONE"
