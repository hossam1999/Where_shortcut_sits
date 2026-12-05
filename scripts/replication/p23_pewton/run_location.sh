#!/bin/bash
cd /workspace/Where_shortcut_sits
for s in 0 1 2 3 4; do for v in outside inside; do
  [ -f results/replication/pewton/location/competitor_${v}_seed${s}.csv.gz ] || /venv/main/bin/python scripts/replication/p23_pewton/location.py competitor $v $s
done; done
echo LOC_COMPETITOR_DONE
