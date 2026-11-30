#!/bin/bash
# P8 faithfulness (A46, A49), DISC phase as parallel lanes: DISC is CPU-bound here (≈ 5.3 min/epoch, GPU mostly idle, ≈ 16 of 48
# cores), so trap sets run side by side. The shared --root_dir and its cache (built by ERM set 1, verified) are read-only for these
# runs; each set writes its own log dir and concept-filter cache (filtered/...-trapset_id=k), so concurrency changes timing only.
# Exactly the command of m3_p8_faith_queue.sh.   scripts/replication/m3_p8_disc_lanes.sh 2 3 [4 5]
D=${WTSS_DATA:-/workspace/data}; E=/workspace/third_party/disc; PY=/workspace/envs/disc/bin/python
F=$D/disc/faith; ROOT=$F/data/isic/; L=$F/output/
erm_dir(){ echo "$L/ISIC/ERM/reweight_groups=0-augment=0-lr=0.001-batch_size=16-n_epochs=100-trapset_id=$1"; }
complete(){ [ -s "$1/test.csv" ] && [ $(wc -l < "$1/test.csv") -ge 101 ]; }
cd $E
for k in "$@"; do
  d=$(ls -d $L/ISIC/DISC/*-trapset_id=$k 2>/dev/null | head -1); [ -n "$d" ] && complete "$d" && continue
  ( echo "$(date -u +%F_%T) START DISC $k (lane)"
    $PY run_expt.py -s confounder -d ISIC -t label -c hair --lr 5e-4 --batch_size 16 --weight_decay 1e-5 --model resnet50 --n_epochs 100 \
      --root_dir $ROOT --log_dir $L --erm_path $(erm_dir $k)/best_model.pth --concept_img_folder $D/disc/synthetic_concepts \
      --concept_categories color-texture --n_clusters 3 --save_best --save_last --seed $k --disc > $F/disc_$k.log 2>&1 \
      && echo "$(date -u +%F_%T) DONE DISC $k" || echo "$(date -u +%F_%T) FAILED DISC $k" ) &
done
wait
