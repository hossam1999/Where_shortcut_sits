#!/bin/bash
# P6b A58 (EXPLORATORY): one PLDG run with the recovered trap protocol (pldg_a58 tree = registered port + a58_trap_protocol.patch; PLDG_A58=1; 1,301 steps = 100 epochs of 13 + 1)
# batch 130 without activation checkpointing (fits on 20 GB), patience 22.  usage: run_pldg.sh <bias> <seed>
B=$1; S=$2; R=pldg_a58_bias${B}_1_seed${S}; O=/workspace/runs_a58/$R; STEPS=1301
mkdir -p $O; cd $O
export WANDB_MODE=disabled PLDG_EVAL_ROOT=/workspace/third_party/bissoto_ag/trap_sets/ PLDG_IMFOLDER=/workspace/data/epvt/isic2019_plain/ \
  PLDG_SPLIT=${B}_1 PLDG_PATIENCE=22 PLDG_GRAD_CKPT=0 PYTHONPATH=/workspace/third_party/pldg_a58 PLDG_A58=1
date -u +%FT%TZ > $O/start
/workspace/envs/pldg/bin/python -u ${PLDG_LAUNCH:--m domainbed.scripts.train_latent_epvt} --data_dir=/workspace/data/pldg/bias${B}_1/ --steps $STEPS \
  --dataset DG_Dataset --test_env 0 --algorithm Latent_EPVT --output_dir $O --seed $S \
  --hparams '{"lr": 5e-6, "lr_classifier": 5e-5,"batch_size":130,"wd_classifier": 1e-2, "prompt_dim":4}' --exp pldg --clustering True \
  --use_domain_labels False --loss-disc-weight --num-clustering 4 > $O/stdout.log 2>&1
rc=$?; date -u +%FT%TZ > $O/end; echo $rc > $O/rc; exit $rc
