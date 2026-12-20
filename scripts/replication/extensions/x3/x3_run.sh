#!/bin/bash
# X2-C / X2-D runner: CPU only, 4 BLAS threads; logs START / EXIT to /workspace/logs/x3.log and output to /workspace/logs/x2cd_<cmd>.log
cd "$(dirname "$0")/../../../.." || exit 1
source /venv/main/bin/activate >/dev/null
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${THREADS:-4} OPENBLAS_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
L=/workspace/logs/x3.log; echo "$(date -u +%H:%M) X3_START $1" >> $L
python scripts/replication/extensions/x3/x3_run.py "$1" > /workspace/logs/x3_$1.log 2>&1; rc=$?
echo "$(date -u +%H:%M) X3_EXIT $1 rc $rc" >> $L; exit $rc
