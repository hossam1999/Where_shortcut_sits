#!/bin/bash
# P6b A58 (EXPLORATORY) queue: after the registered P6b work (queue v4 "QUEUE DONE"), seeds 0-4 of the recovered trap protocol,
# each scored once on test_bias_1_1 and test_bias_0_1 and pushed; budget: spend + one measured run <= US$14 (A55/A58).
R=/workspace/Where_shortcut_sits; L=/workspace/logs/queue.log; PL=/workspace/envs/pldg/bin/python; OURS=$R/.venv/bin/python
DPH=0.22114145982227057; T0=1795992977.9; CAP=14
export WANDB_MODE=disabled PLDG_EVAL_ROOT=/workspace/third_party/bissoto_ag/trap_sets/ PLDG_IMFOLDER=/workspace/data/epvt/isic2019_plain/
log(){ echo "$(date -u +%F_%T) $*" | tee -a $L; }
spend(){ python3 -c "import time;print(round((time.time()-$T0)/3600*$DPH+21.5*0.0026,3))"; }
lastrun(){ python3 - <<PY
import glob,datetime as d
m=0.6   # prior estimate (US$) before the first A58 run: 1,301 steps + 101 validations + scoring ~ 2 h
for s in glob.glob('/workspace/runs_a58/*/start'):
    try:
        a=d.datetime.fromisoformat(open(s).read().strip().replace('Z','+00:00')); b=d.datetime.fromisoformat(open(s[:-5]+'end').read().strip().replace('Z','+00:00'))
        m=max(m if m!=0.6 else 0,((b-a).total_seconds()+300)/3600*$DPH)
    except Exception: pass
print(round(m,3))
PY
}
gpush(){ cd $R; git add "$@" && git commit -q -m "$MSG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || true
  for i in 1 2 3 4 5; do git pull -q --no-edit origin claude/festive-bohr-95evo5 && git push -q origin HEAD:claude/festive-bohr-95evo5 && { log "pushed: $MSG"; return 0; }; git merge --abort 2>/dev/null; sleep 30; done; log "PUSH FAILED: $MSG"; }
until grep -q "QUEUE DONE" $L; do sleep 60; done
log "A58 (EXPLORATORY) queue started (spend \$$(spend))"
for s in 0 1 2 3 4; do
  N=pldg_a58_bias1_1_seed$s; O=/workspace/runs_a58/$N; D=$R/results/replication/pldg/a58/runs/$N
  if [ ! -s $O/pldg__test_bias_0_1.json ]; then
    sp=$(spend); mr=$(lastrun)
    python3 -c "import sys;sys.exit(0 if $sp+$mr<=$CAP else 1)" || { log "A58 seed $s: spend \$$sp + one run \$$mr > \$$CAP -> not started"; break; }
    if [ ! -f $O/done ]; then log "A58 start $N (spend \$$sp)"; /workspace/Where_shortcut_sits/scripts/replication/m4_p6b_a58_run.sh 1 $s || { log "A58 FAILED $N rc=$(cat $O/rc)"; continue; }; fi
    grep -q "A58: steps_per_epoch 13" $O/out.txt || { log "A58 FAILED $N: steps_per_epoch is not 13"; continue; }
    for t in test_bias_1_1.csv test_bias_0_1.csv; do $PL $R/scripts/replication/p6b_pldg_score.py --ckpt $O/pldg.pkl --test $t >> $O/score.log 2>&1 || log "A58 FAILED score $N $t"; done
    log "A58 scored $N: $(cat $O/pldg__test_bias_1_1.json | cut -c1-160)"
  fi
  mkdir -p $D; cp $O/out.txt $O/err.txt $O/results.jsonl $O/pldg__*.csv.gz $O/pldg__*.json $O/start $O/end $D/ 2>/dev/null
  cd $R && $OURS scripts/replication/p6b_a58_summary.py > /dev/null 2>>/workspace/logs/post.log
  MSG="P6b A58 (EXPLORATORY): run $N scored" gpush results/replication/pldg/a58
done
cd $R && $OURS scripts/replication/p6b_a58_summary.py >> /workspace/logs/post.log 2>&1; MSG="P6b A58 (EXPLORATORY): summary" gpush results/replication/pldg/a58
log "A58 DONE (spend \$$(spend))"
