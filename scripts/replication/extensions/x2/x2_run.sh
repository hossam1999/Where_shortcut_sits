#!/bin/bash
# X2 launcher (docs/extensions/x2/REGISTRATION.md): CPU only, 4 BLAS threads (the P1B scoring environment), CUDA hidden.
cmd=$1; source /venv/main/bin/activate; cd /workspace/wt_ext; L=/workspace/logs/x2.log
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
echo "$(date -u +%H:%M) X2_START $cmd" >> $L
python scripts/replication/extensions/x2/x2_run.py "$@" >> /workspace/logs/x2_$cmd.log 2>&1; rc=$?; echo "$(date -u +%H:%M) X2_EXIT $cmd rc $rc" >> $L; exit $rc
