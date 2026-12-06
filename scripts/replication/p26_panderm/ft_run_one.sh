#!/bin/bash
# usage: ft_run_one.sh <arm: theirs|roi> <csv> <out_dir> [extra args]  — their README / finetune_train.sh recipe (README round 4)
ARM=$1 CSV=$2 OUT=$3; shift 3; mkdir -p $OUT
ARM=$ARM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /venv/main/bin/python -W ignore \
  /workspace/Where_shortcut_sits/scripts/replication/p26_panderm/ft_port.py \
  --model PanDerm_Large_FT --pretrained_checkpoint /workspace/data/p26_panderm/ckpt/panderm_ll_data6_checkpoint-499.pth \
  --nb_classes 9 --batch_size 32 --update_freq 4 --lr 5e-4 --warmup_epochs 10 --epochs 50 --layer_decay 0.65 --drop_path 0.2 \
  --weight_decay 0.05 --mixup 0.8 --cutmix 1.0 --weights --monitor acc --sin_pos_emb --no_auto_resume \
  --exp_name ft --imagenet_default_mean_and_std --wandb_name ft --output_dir $OUT --log_dir $OUT \
  --csv_path $CSV --root_path /workspace/data/p26_panderm/bcn/BCN20000/images/ --seed 0 --TTA --num_workers 12 "$@"
