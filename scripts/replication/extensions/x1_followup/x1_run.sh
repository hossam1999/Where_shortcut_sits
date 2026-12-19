#!/bin/bash
# X1 exploratory follow-up launcher (AMENDMENT_X1.md). usage: x1_run.sh <cmd> ; GPU commands get the GPU lane (2 threads), others the CPU lane (4 threads)
cmd=$1; source /venv/main/bin/activate; cd /workspace/wt_ext; L=/workspace/logs/x1.log
case $cmd in a10_extract|a11_extract|a9_extract|p6_extract) n=2 ;; *) n=4; export CUDA_VISIBLE_DEVICES= ;; esac
export OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n NUMEXPR_NUM_THREADS=$n
echo "$(date -u +%H:%M) X1_START $cmd" >> $L
python scripts/replication/extensions/x1_followup/x1.py "$@" >> /workspace/logs/x1_$cmd.log 2>&1; rc=$?; echo "$(date -u +%H:%M) X1_EXIT $cmd rc $rc" >> $L; exit $rc
