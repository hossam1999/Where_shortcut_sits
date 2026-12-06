#!/bin/bash
# Round 4 queue: gate (their FT, their split) -> ours on their split -> both on lesion-disjoint re-splits 0-2.
cd /workspace/Where_shortcut_sits/scripts/replication/p26_panderm; O=/workspace/data/p26_panderm/ft; L=/workspace/logs
BCN=/workspace/data/p26_panderm/bcn/BCN20000/bcn20000.csv
./ft_run_one.sh theirs $BCN $O/their_theirs > $L/p26_ft_their_theirs.log 2>&1
/venv/main/bin/python ft_gate.py $O/their_theirs/test.csv >> $L/p26_ft_queue.log 2>&1 || { echo GATE_MISSED >> $L/p26_ft_queue.log; exit 0; }
echo GATE_PASSED >> $L/p26_ft_queue.log
./ft_run_one.sh roi $BCN $O/their_roi > $L/p26_ft_their_roi.log 2>&1; echo their_roi done >> $L/p26_ft_queue.log
for k in 0 1 2; do for A in theirs roi; do
  ./ft_run_one.sh $A $O/resplit$k.csv $O/rs${k}_$A > $L/p26_ft_rs${k}_$A.log 2>&1; echo rs${k}_$A done >> $L/p26_ft_queue.log
done; done
echo FT_QUEUE_DONE >> $L/p26_ft_queue.log
