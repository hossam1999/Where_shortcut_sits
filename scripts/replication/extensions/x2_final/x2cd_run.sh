#!/bin/bash
# X2-C / X2-D runner: CPU only, 4 BLAS threads; logs START / EXIT to /workspace/logs/x2cd.log and output to /workspace/logs/x2cd_<cmd>.log
cd "$(dirname "$0")/../../../.." || exit 1
source /venv/main/bin/activate >/dev/null
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${THREADS:-4} OPENBLAS_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
L=/workspace/logs/x2cd.log; echo "$(date -u +%H:%M) X2CD_START $1" >> $L
python scripts/replication/extensions/x2_final/x2cd_run.py "$1" > /workspace/logs/x2cd_$1.log 2>&1; rc=$?
echo "$(date -u +%H:%M) X2CD_EXIT $1 rc $rc" >> $L; exit $rc
