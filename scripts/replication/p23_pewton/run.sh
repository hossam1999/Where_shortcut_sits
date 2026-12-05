#!/bin/bash
cd /workspace/Where_shortcut_sits
for s in 0 1 2 3 4; do for k in clean realistic; do
  [ -f results/replication/pewton/${k}_seed${s}.json ] || /venv/main/bin/python scripts/replication/p23_pewton/train.py $k $s
done; done
echo GATE_RUNS_DONE
