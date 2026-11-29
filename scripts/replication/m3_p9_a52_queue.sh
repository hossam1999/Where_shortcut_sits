#!/bin/bash
# P9 A52 paper-version cleaning: clone silverlining_a52 (port + paper_settings + location_variant + paper_cleaning patches),
# SLVR_PAPER_CLEAN=1, A49 settings, seeds 10/11/12, one checkpoint root per seed under /workspace/runs/slvr_a52[_loc]/.
# Author's decisions (2026-11-30): the spatial and spectral debiasers are the released runs' trained ones (best.pth COPIED into the
# A52 root; training identical, only the cleaning differs); the "Both" variant's spatial debiaser is retrained on the paper-cleaned
# spectral data. ERM (no cleaning) is not rerun: the gate's ERM row is the released run's. A failed step is retried once.
#   nohup scripts/replication/m3_p9_a52_queue.sh pnu_spatial pnu_spectral pnu_both > /workspace/logs/m3_p9_a52_queue.log 2>&1 &
#   nohup scripts/replication/m3_p9_a52_queue.sh pnu_spatial_loc > /workspace/logs/m3_p9_a52_loc_queue.log 2>&1 &
S=/workspace/third_party/silverlining_a52; PY=/workspace/envs/silverlining/bin/python
export SLVR_PNU_DIR=/workspace/data/medmnist/pneumoniamnist_224.npz SLVR_PAPER_CLEAN=1
export SLVR_LOC_CENTROIDS=${WTSS_DATA:-/workspace/data}/replication/silverlining/loc_centroids.npz
COMMON="--num_epochs 20 --k_spatial 1/128 --k_spectral 1/256 --alpha 0.95 --disable_tqdm True"
cd $S
step(){ # setting seed algo task
  local tag=$1_$2_$3_$4; [ -f $L/$tag.done ] && return 0
  for try in 1 2; do
    echo "$(date -u +%F_%T) START $tag try $try"
    if $PY train.py --dataset $1 --seed $2 --algo $3 --task $4 $COMMON > $L/$tag.log 2>&1; then
      touch $L/$tag.done; echo "$(date -u +%F_%T) DONE $tag"; return 0; fi
    echo "$(date -u +%F_%T) FAILED $tag try $try"; mv $L/$tag.log $L/$tag.fail$try.log
  done; return 1
}
for ds in "$@"; do
  if [ $ds = pnu_spatial_loc ]; then SRC=/workspace/runs/slvr_loc; DST=/workspace/runs/slvr_a52_loc; L=/workspace/logs/p9a52loc
  else SRC=/workspace/runs/slvr; DST=/workspace/runs/slvr_a52; L=/workspace/logs/p9a52; fi; mkdir -p $L
  for seed in 10 11 12; do
    export SLVR_CHKPT_PATH=$DST/s$seed/; mkdir -p $SLVR_CHKPT_PATH
    for v in spatial spectral; do   # reuse the released debiaser (copy best.pth)
      d=${ds}_slvr_${v}_db_${seed}; mkdir -p $DST/s$seed/$d
      [ -f $DST/s$seed/$d/best.pth ] || cp $SRC/s$seed/$d/best.pth $DST/s$seed/$d/best.pth || { echo "FAILED copy $d"; exit 1; }
    done
    step $ds $seed slvr_spatial_db clean_dls && step $ds $seed slvr_spatial_erm train
    step $ds $seed slvr_spectral_db clean_dls && step $ds $seed slvr_spectral_erm train
    step $ds $seed slvr_spectral_then_spatial_db train && step $ds $seed slvr_spectral_then_spatial_db clean_dls && \
      step $ds $seed slvr_spectral_then_spatial_erm train
  done; echo "$(date -u +%F_%T) SETTING_DONE $ds"
done
echo "$(date -u +%F_%T) P9_A52_QUEUE_DONE $*"
