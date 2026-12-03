#!/bin/bash
# P6c: one training run of the paper-version PLDG (A63-P6c). usage: run.sh <mode calib|final> <seed> <c1 own|mix> <c2 global|perclass> <c3 pooled|trap> <outdir>
MODE=$1; S=$2; C1=$3; C2=$4; C3=$5; O=$6
D=${P6C_DATA:-/workspace/data/p6c}; B=${P6C_BISSOTO:-/workspace/ext/bissoto}
mkdir -p $O; cd $O
export WANDB_MODE=disabled PYTHONPATH=${P6C_PLDG:-/workspace/ext/pldg} PLDG_EVAL_ROOT=$B/trap_sets/ PLDG_IMFOLDER=$D/isic2019_plain/ \
  PLDG_SPLIT=1_1 PLDG_PATIENCE=22 PLDG_GRAD_CKPT=0 P6C_C2=$C2 P6C_C3=$C3
if [ "$MODE" = calib ]; then export P6C_VAL_CSV=$D/val_prime_bias_1_1.csv; DATA=$D/calib_bias1_1/; else unset P6C_VAL_CSV; DATA=$D/final_bias1_1/; fi
STEPS=9501   # overridden inside train_p6c.py by 100 x (this run's epoch unit) + 1
date -u +%FT%TZ > $O/start
/workspace/envs/pldg/bin/python -u $(dirname $(readlink -f $0))/train_p6c.py --data_dir=$DATA --steps $STEPS \
  --dataset DG_Dataset --test_env 0 --algorithm PaperLatentEPVT --output_dir $O --seed $S \
  --hparams "{\"lr\": 5e-6, \"lr_classifier\": 5e-5,\"batch_size\":130,\"wd_classifier\": 1e-2, \"prompt_dim\":4, \"p6c_prompt\": \"$C1\"}" \
  --exp p6c --clustering True --use_domain_labels False --loss-disc-weight --num-clustering 4 > $O/stdout.log 2>&1
rc=$?; date -u +%FT%TZ > $O/end; echo $rc > $O/rc; exit $rc
