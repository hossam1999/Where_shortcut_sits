#!/bin/bash
# Machine 4 P6b queue (A53/A54): bias 1 seeds 0-4 always; then bias 0.9 seeds while spend + one measured run <= US$10.
R=/workspace/Where_shortcut_sits; L=/workspace/logs/queue.log; PY=/workspace/envs/pldg/bin/python
DPH=0.22114145982227057; T0=1795992977.9; BW_GB=21.5; BW_USD=0.0026041666666666665
export WANDB_MODE=disabled PLDG_EVAL_ROOT=/workspace/third_party/bissoto_ag/trap_sets/ PLDG_IMFOLDER=/workspace/data/epvt/isic2019_plain/ PYTHONPATH=/workspace/third_party/pldg
log(){ echo "$(date -u +%F_%T) $*" | tee -a $L; }
spend(){ python3 -c "import time;print(round((time.time()-$T0)/3600*$DPH+$BW_GB*$BW_USD,3))"; }
maxrun_usd(){ python3 - <<PY
import glob,datetime as d
m=0
for s in glob.glob('/workspace/runs/*/start'):
    e=s[:-5]+'end'
    try: a=d.datetime.fromisoformat(open(s).read().strip().replace('Z','+00:00')); b=d.datetime.fromisoformat(open(e).read().strip().replace('Z','+00:00'))
    except Exception: continue
    m=max(m,(b-a).total_seconds())
print(round(m/3600*$DPH+0.02,3))
PY
}
push(){ # $1 = run name
  local O=/workspace/runs/$1 D=$R/results/replication/pldg/runs/$1
  mkdir -p $D; cp $O/out.txt $O/err.txt $O/results.jsonl $D/ 2>/dev/null; cp $O/pldg__*.csv.gz $O/pldg__*.json $D/ 2>/dev/null
  cp $O/start $O/end $D/ 2>/dev/null
  cd $R && for i in 1 2 3; do git pull -q --no-edit origin claude/festive-bohr-95evo5 && git add results/replication/pldg/runs/$1 && \
    git commit -q -m "P6b machine 4: PLDG run $1 finished and scored (A44/A54)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q origin HEAD:claude/festive-bohr-95evo5 && break; sleep 20; done
  log "pushed $1"
}
one(){ # $1 bias $2 seed
  local N=pldg_bias$1_1_seed$2 O=/workspace/runs/pldg_bias$1_1_seed$2
  [ -s $O/pldg__test_bias_0_1.json ] && { log "skip $N (done)"; return 0; }
  log "start $N (spend so far \$$(spend))"
  if [ ! -f $O/done ]; then /workspace/Where_shortcut_sits/scripts/replication/m4_p6b_run.sh $1 $2 || { log "FAILED $N rc=$(cat $O/rc)"; return 1; }; fi
  log "trained $N: $(grep -c 'Epoch' $O/out.txt) validations; $(grep -i 'early stopping' $O/out.txt)"
  for t in test_bias_$1_1.csv test_bias_0_1.csv; do
    PLDG_SPLIT=$1_1 $PY $R/scripts/replication/p6b_pldg_score.py --ckpt $O/pldg.pkl --test $t >> $O/score.log 2>&1 || { log "FAILED score $N $t"; return 1; }
  done
  log "scored $N: $(cat $O/pldg__test_bias_$1_1.json)"
  push $N
}
for s in 0 1 2 3 4; do one 1 $s || one 1 $s; done   # a failed run is rerun once with the same seed (section 0)
for s in 0 1 2 3 4; do
  sp=$(spend); mr=$(maxrun_usd)
  if python3 -c "import sys;sys.exit(0 if $sp+$mr<=10 else 1)"; then log "bias 0.9 seed $s: spend \$$sp + one run \$$mr <= \$10 -> start"; one 0.9 $s || one 0.9 $s
  else log "bias 0.9 seed $s: spend \$$sp + one run \$$mr > \$10 -> not started (A54)"; break; fi
done
log "QUEUE DONE"
