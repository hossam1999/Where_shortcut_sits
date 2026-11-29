#!/bin/bash
# P9 SilverLining (A47, A49, A50): ERM + SLVR (Spatial / Spectral / Both) x pnu_spatial, pnu_spectral, pnu_both x seeds 10, 11, 12.
# Released code + port.patch + paper_settings.patch (patch 14); paper settings via CLI: 20 epochs, K 1/128 / 1/256, beta 0.95.
# One checkpoint root per seed (their cleaned-data paths do not contain the seed). Each run trains, selects on clean-validation
# AUROC (their code) and scores test and test_counter once. A failed step is retried once with the same seed.
#   nohup scripts/replication/m3_p9_queue.sh [settings...] > /workspace/logs/m3_p9_queue.log 2>&1 &
S=/workspace/third_party/silverlining; PY=/workspace/envs/silverlining/bin/python; L=/workspace/logs/p9; mkdir -p $L
export SLVR_PNU_DIR=/workspace/data/medmnist/pneumoniamnist_224.npz
COMMON="--num_epochs 20 --k_spatial 1/128 --k_spectral 1/256 --alpha 0.95 --disable_tqdm True"
SETTINGS=${@:-pnu_spatial pnu_spectral pnu_both}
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
for ds in $SETTINGS; do for seed in 10 11 12; do
  export SLVR_CHKPT_PATH=/workspace/runs/slvr/s$seed/; mkdir -p $SLVR_CHKPT_PATH
  step $ds $seed erm train
  for v in spatial spectral spectral_then_spatial; do
    step $ds $seed slvr_${v}_db train && step $ds $seed slvr_${v}_db clean_dls && step $ds $seed slvr_${v}_erm train
  done
done; echo "$(date -u +%F_%T) SETTING_DONE $ds"; done
echo "$(date -u +%F_%T) P9_QUEUE_DONE"
