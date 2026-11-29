#!/bin/bash
# P8 DISC faithfulness gate (A46, A49): their released pipeline (d9865a8 + torch2_port.patch), their scripts/isic.sh commands, ONE
# shared --root_dir for all trap sets, order ERM 1->5 then DISC 1->5 (ERM trap set 1 builds the shared image cache), all ten
# runs new (fresh root, fresh log dir; the earlier invalid shared-cache runs are not reused).
#   [PHASE=erm] nohup scripts/replication/m3_p8_faith_queue.sh > /workspace/logs/m3_p8_faith.log 2>&1 &
# Parallel use (author 2026-11-29 ~21:15 "make parallel experiments"): ERM runs (2.1 GB) beside P9; DISC runs (3.1-3.4 GB) do
# not fit beside P9 stages (12.5-12.8 GB) and run after P9, beside the small arm-feature jobs.
# One instance at a time (it may be started early beside P9 and again by m3_master.sh): a second call waits, then skips
# every finished run.
exec 8>/tmp/m3_p8_faith.lock; flock 8
D=${WTSS_DATA:-/workspace/data}; Q=/root/Where_shortcut_sits/scripts/replication; E=/workspace/third_party/disc; PY=/workspace/envs/disc/bin/python
F=$D/disc/faith; ROOT=$F/data/isic/; L=$F/output/
mkdir -p $ROOT $L
[ -e $ROOT/ISIC2018_Task1-2_Training_Input ] || ln -s $D/disc/isic/ISIC2018_Task1-2_Training_Input $ROOT/ISIC2018_Task1-2_Training_Input
[ -e $ROOT/trap-sets ] || ln -s $D/disc/isic/trap-sets $ROOT/trap-sets
erm_dir(){ echo "$L/ISIC/ERM/reweight_groups=0-augment=0-lr=0.001-batch_size=16-n_epochs=100-trapset_id=$1"; }
complete(){ [ -s "$1/test.csv" ] && [ $(wc -l < "$1/test.csv") -ge 101 ]; }
cd $E
for k in 1 2 3 4 5; do
  complete "$(erm_dir $k)" && continue
  echo "$(date -u +%F_%T) START ERM $k (cache exists: $([ -s $ROOT/features/feature_mat.npy ] && echo yes || echo no))"
  $PY run_expt.py -s confounder -d ISIC -t label -c hair --lr 0.001 --batch_size 16 --weight_decay 1e-5 --model resnet50 --n_epochs 100 \
    --root_dir $ROOT --log_dir $L --save_best --save_last --seed $k > $F/erm_$k.log 2>&1 || { echo "$(date -u +%F_%T) FAILED ERM $k"; exit 1; }
  echo "$(date -u +%F_%T) DONE ERM $k"
  # which trap set the shared cache holds (A46: report which run built it); informational, never blocks
  [ $k = 1 ] && { $PY $Q/p8_cache_check.py 1 --root $ROOT > $F/cache_check_set1.log 2>&1; echo "cache vs trap set 1: exit $? (0 = every row matches set 1)"; }
done
[ "${PHASE:-all}" = erm ] && { echo "$(date -u +%F_%T) P8_FAITH_ERM_PHASE_DONE"; exit 0; }   # PHASE=erm: the five ERM runs only (fit beside P9)
for k in 1 2 3 4 5; do
  d=$(ls -d $L/ISIC/DISC/*-trapset_id=$k 2>/dev/null | head -1); [ -n "$d" ] && complete "$d" && continue
  echo "$(date -u +%F_%T) START DISC $k"
  $PY run_expt.py -s confounder -d ISIC -t label -c hair --lr 5e-4 --batch_size 16 --weight_decay 1e-5 --model resnet50 --n_epochs 100 \
    --root_dir $ROOT --log_dir $L --erm_path $(erm_dir $k)/best_model.pth --concept_img_folder $D/disc/synthetic_concepts \
    --concept_categories color-texture --n_clusters 3 --save_best --save_last --seed $k --disc > $F/disc_$k.log 2>&1 || { echo "$(date -u +%F_%T) FAILED DISC $k"; exit 1; }
  echo "$(date -u +%F_%T) DONE DISC $k"
done
echo "$(date -u +%F_%T) P8_FAITH_DONE"
