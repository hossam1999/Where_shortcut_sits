#!/bin/bash
# P12 (A63-P12): one run of their code = `run.sh`'s GroupDRO command (arguments as registered), trap set bias 1, split $1, seed $1.
# Port: paths only (third_party/bissoto_dg/port.patch), workers, OOD block skipped, per-replica test probabilities dumped.
K=$1; R=/workspace/p12/runs/groupdro_bias1_split$K; mkdir -p $R; cd $R
export BISSOTO_ROOT=/workspace/third_party/bissoto_ag BISSOTO_WORKERS=24 BISSOTO_DUMP=$R/test_replicas.npz WANDB_MODE=disabled
TS=/workspace/third_party/bissoto_ag/trap_sets
date -u +%FT%TZ > $R/start
/workspace/envs/bissoto/bin/python -u /workspace/third_party/bissoto_dg/run_expt.py with cfg.seed=$K cfg.batch_size=128 cfg.shift_type=confounder \
  cfg.dataset=Skin cfg.target_name=label cfg.model=resnet50 cfg.weight_decay=0.01 cfg.lr=0.0001 cfg.n_epochs=100 cfg.save_step=50 cfg.save_best=True \
  cfg.save_last=True cfg.reweight_groups=True cfg.robust=True cfg.alpha=0.01 cfg.gamma=0.1 cfg.generalization_adjustment=0 \
  cfg.train_csv=$TS/train_bias_1_$K.csv cfg.val_csv=$TS/val_bias_1_$K.csv cfg.test_csv=$TS/test_bias_1_$K.csv cfg.exp_desc=GroupDRO \
  cfg.train_from_scratch=False cfg.root_dir=/workspace/data/isic2019_512/ cfg.log_dir=$R/logs \
  cfg.exp_name=groupdro_bias1_split$K > $R/stdout.log 2>&1
rc=$?; date -u +%FT%TZ > $R/end; echo $rc > $R/rc; exit $rc
