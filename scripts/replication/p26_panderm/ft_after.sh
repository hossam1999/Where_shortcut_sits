#!/bin/bash
# After ft_queue.sh: rerun our arm on their split (first attempt crashed at the final TTA test, /dev/shm), then compare.
cd /workspace/Where_shortcut_sits/scripts/replication/p26_panderm; O=/workspace/data/p26_panderm/ft; L=/workspace/logs
until grep -q FT_QUEUE_DONE $L/p26_ft_queue.log; do sleep 60; done
rm -rf $O/their_roi; ./ft_run_one.sh roi /workspace/data/p26_panderm/bcn/BCN20000/bcn20000.csv $O/their_roi > $L/p26_ft_their_roi_rerun.log 2>&1
echo their_roi_rerun done >> $L/p26_ft_queue.log
/venv/main/bin/python ft_compare.py > $L/p26_ft_compare.log 2>&1; echo FT_COMPARE_DONE >> $L/p26_ft_queue.log
