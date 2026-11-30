#!/bin/bash
# Keeps at most 3 DISC lanes (author's cap; 3 lanes measured ≈ 1.9x the throughput of one, CPU load ≈ 42 / 48): starts DISC 4, then 5,
# whenever fewer than 3 DISC runs are active. Each start = m3_p8_disc_lanes.sh <k> (same command as the queue).
Q=/root/Where_shortcut_sits/scripts/replication
running(){ ps -eo args | grep '^/workspace/envs/disc/bin/python run_expt.py' | grep -- '--disc' | grep -o -- '--seed [0-9]' | sort -u | wc -l; }
for k in 4 5; do
  until [ "$(running)" -lt 3 ]; do sleep 60; done
  nohup $Q/m3_p8_disc_lanes.sh $k > /workspace/logs/m3_p8_lane_$k.log 2>&1 &
  echo "$(date -u +%F_%T) started DISC $k lane"; sleep 120
done
until [ "$(running)" -eq 0 ]; do sleep 60; done
echo "$(date -u +%F_%T) ALL_DISC_LANES_DONE"
