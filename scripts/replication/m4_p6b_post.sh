#!/bin/bash
# Machine 4 P6b after training (A44/A53/A54): gate after bias 1; after the queue: lesion U-Net + ROIs (A39), arm a, heads, comparison.
R=/workspace/Where_shortcut_sits; L=/workspace/logs/post.log; OURS=$R/.venv/bin/python; PL=/workspace/envs/pldg/bin/python
export WTSS_DATA=/workspace/data WANDB_MODE=disabled PLDG_EVAL_ROOT=/workspace/third_party/bissoto_ag/trap_sets/ PLDG_IMFOLDER=/workspace/data/epvt/isic2019_plain/
log(){ echo "$(date -u +%F_%T) $*" | tee -a $L; }
push(){ cd $R; git add "$@" && git commit -q -m "P6b machine 4: $(basename $1) and results (A44/A53/A54)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; for i in 1 2 3 4; do git pull -q --no-edit origin claude/festive-bohr-95evo5 && git push -q origin HEAD:claude/festive-bohr-95evo5 && { log "pushed $*"; return 0; }; git merge --abort 2>/dev/null; sleep 30; done; log "PUSH FAILED $*"; }
cd $R
# --- gate after the five bias-1 seeds (do not wait for the author)
until [ $(ls /workspace/runs/pldg_bias1_1_seed*/pldg__test_bias_0_1.json 2>/dev/null | wc -l) -ge 5 ] || grep -q "QUEUE DONE" /workspace/logs/queue.log 2>/dev/null; do sleep 60; done
$OURS scripts/replication/p6b_pldg_arms.py --stage gate --bias 1 0.9 >> $L 2>&1 && push results/replication/pldg/gate.json results/replication/pldg/gate.md && log "GATE WRITTEN"
# --- after the queue (GPU free)
until grep -q "QUEUE DONE" /workspace/logs/queue.log 2>/dev/null; do sleep 60; done
B=$(ls -d /workspace/runs/pldg_bias0.9_1_seed* >/dev/null 2>&1 && echo "1 0.9" || echo "1")
log "post: biases with runs: $B"
if ! grep -q heldout /workspace/data/isic2019/unet/*.json 2>/dev/null; then
  $OURS scripts/data/train_lesion_unet.py --stage train >> /workspace/logs/unet.log 2>&1 || { log "FAILED unet train"; exit 1; }; fi
log "unet trained: $(cat /workspace/data/isic2019/unet/*.json | tr -d '\n' | head -c 300)"
[ $(ls /workspace/data/isic2019/unet_masks 2>/dev/null | wc -l) -ge 8000 ] || $OURS scripts/data/train_lesion_unet.py --stage predict >> /workspace/logs/unet.log 2>&1 || { log "FAILED unet predict"; exit 1; }
$OURS scripts/replication/p6_arms.py --stage cache --bias 1 0.9 >> $L 2>&1 || { log "FAILED cache"; exit 1; }
mkdir -p results/replication/pldg && cp /workspace/data/results_push/results/replication/epvt/arms/roi_sources.csv results/replication/pldg/roi_sources.csv
cp /workspace/data/isic2019/unet/*.json results/replication/pldg/UNET_REPORT.json 2>/dev/null
log "roi table: $(tr '\n' ' ' < results/replication/pldg/roi_sources.csv) | committed P6: $(tr '\n' ' ' < results/replication/epvt/arms/roi_sources.csv)"
$PL scripts/replication/p6b_pldg_arms.py --stage features_a --bias $B >> $L 2>&1 || { log "FAILED features_a"; exit 1; }
log "features_a done"
$OURS scripts/replication/p6b_pldg_arms.py --stage gate --bias 1 0.9 >> $L 2>&1
$OURS scripts/replication/p6b_pldg_arms.py --stage heads --bias $B >> $L 2>&1 || { log "FAILED heads"; exit 1; }
$OURS scripts/replication/p6b_pldg_arms.py --stage compare --bias $B >> $L 2>&1 || { log "FAILED compare"; exit 1; }
push results/replication/pldg && log "POST DONE"
