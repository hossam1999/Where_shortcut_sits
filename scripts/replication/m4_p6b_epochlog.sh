#!/bin/bash
# timestamps every new validation line of the running PLDG run (for s/step and ETA in STATUS)
while true; do
  for d in /workspace/runs/pldg_*; do
    f=$d/out.txt; [ -f $f ] || continue
    n=$(grep -c "^Epoch" $f); o=$(cat $d/.nep 2>/dev/null || echo 0)
    if [ "$n" != "$o" ]; then echo "$(date -u +%s) $n" >> $d/epoch_times.txt; echo $n > $d/.nep; fi
  done; sleep 5
done
