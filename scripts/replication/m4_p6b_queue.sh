#!/bin/bash
# Machine 4 P6b orchestrator v3 (A55 order + A56 gate branch, author 2026-11-30): bias 1 seeds 0-4 -> gate -> lesion U-Net/ROIs -> arm a (bias 1)
# -> interim comparison (bias 1) -> bias 0.9 seeds while spend + one measured run <= US$14 -> arm a (0.9) -> final gate/comparison.
R=/workspace/Where_shortcut_sits; L=/workspace/logs/queue.log; PL=/workspace/envs/pldg/bin/python; OURS=$R/.venv/bin/python
DPH=0.22114145982227057; T0=1795992977.9; BW_GB=21.5; BW_USD=0.0026041666666666665; CAP=14
export WTSS_DATA=/workspace/data WANDB_MODE=disabled PLDG_EVAL_ROOT=/workspace/third_party/bissoto_ag/trap_sets/ PLDG_IMFOLDER=/workspace/data/epvt/isic2019_plain/
log(){ echo "$(date -u +%F_%T) $*" | tee -a $L; }
spend(){ python3 -c "import time;print(round((time.time()-$T0)/3600*$DPH+$BW_GB*$BW_USD,3))"; }
maxrun_usd(){ python3 - <<PY
import glob,datetime as d
m=0
for s in glob.glob('/workspace/runs/*/start'):
    try:
        a=d.datetime.fromisoformat(open(s).read().strip().replace('Z','+00:00')); b=d.datetime.fromisoformat(open(s[:-5]+'end').read().strip().replace('Z','+00:00'))
    except Exception: continue
    m=max(m,(b-a).total_seconds()+300)   # + scoring
print(round(m/3600*$DPH,3))
PY
}
gpush(){ # commit given paths and push; retries with merge pulls
  cd $R; git add "$@" && git commit -q -m "$MSG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || true
  for i in 1 2 3 4 5; do git pull -q --no-edit origin claude/festive-bohr-95evo5 && git push -q origin HEAD:claude/festive-bohr-95evo5 && { log "pushed: $MSG"; return 0; }; git merge --abort 2>/dev/null; sleep 30; done
  log "PUSH FAILED: $MSG"; }
one(){ # $1 bias $2 seed
  local N=pldg_bias$1_1_seed$2 O=/workspace/runs/pldg_bias$1_1_seed$2 D=$R/results/replication/pldg/runs/pldg_bias$1_1_seed$2
  if [ ! -s $O/pldg__test_bias_0_1.json ]; then
    if [ ! -f $O/done ]; then log "start $N (spend so far \$$(spend))"; PLDG_LAUNCH="$LAUNCH" /workspace/Where_shortcut_sits/scripts/replication/m4_p6b_run.sh $1 $2 || { log "FAILED $N rc=$(cat $O/rc)"; return 1; }; fi
    log "trained $N: $(grep -c '^Epoch' $O/out.txt) validations; $(grep -i 'early stopping' $O/out.txt)"
    for t in test_bias_$1_1.csv test_bias_0_1.csv; do
      $PL $R/scripts/replication/p6b_pldg_score.py --ckpt $O/pldg.pkl --test $t >> $O/score.log 2>&1 || { log "FAILED score $N $t"; return 1; }
    done
    log "scored $N: $(cat $O/pldg__test_bias_$1_1.json)"
  fi
  [ -s $D/pldg__test_bias_0_1.json ] && cmp -s $O/epoch_times.txt $D/epoch_times.txt && return 0
  mkdir -p $D; cp $O/out.txt $O/err.txt $O/results.jsonl $O/pldg__*.csv.gz $O/pldg__*.json $O/start $O/end $O/epoch_times.txt $O/test_curve.jsonl $D/ 2>/dev/null; for c in $O/clusters_*.npz; do [ -f $c ] && $PL -c "import numpy as np,sys,json;z=np.load(sys.argv[1]);print(json.dumps({'sizes':np.bincount(z['clusters'].astype(int)).tolist()}))" $c > $D/$(basename $c .npz)_sizes.json 2>/dev/null; done
  MSG="P6b machine 4: PLDG run $N finished and scored (A44/A54/A55)" gpush results/replication/pldg/runs/$N
}
armstage(){ # $@ = biases; $INTERIM set for the bias-1 interim comparison
  cd $R
  if ! grep -q heldout /workspace/data/isic2019/unet/*.json 2>/dev/null; then
    log "lesion U-Net train"; $OURS scripts/data/train_lesion_unet.py --stage train >> /workspace/logs/unet.log 2>&1 || { log "FAILED unet train"; return 1; }; fi
  if [ $(ls /workspace/data/isic2019/unet_masks 2>/dev/null | wc -l) -lt 8000 ]; then
    log "lesion U-Net predict"; $OURS scripts/data/train_lesion_unet.py --stage predict >> /workspace/logs/unet.log 2>&1 || { log "FAILED unet predict"; return 1; }; fi
  if [ ! -s /workspace/data/p6_arms/cache224/ids.txt ]; then
    $OURS scripts/replication/p6_arms.py --stage cache --bias 1 0.9 >> /workspace/logs/post.log 2>&1 || { log "FAILED cache"; return 1; }; fi
  mkdir -p results/replication/pldg; cp /workspace/data/results_push/results/replication/epvt/arms/roi_sources.csv results/replication/pldg/roi_sources.csv
  cp /workspace/data/isic2019/unet/*.json results/replication/pldg/UNET_REPORT.json 2>/dev/null
  log "U-Net: $(tr -d '\n ' < results/replication/pldg/UNET_REPORT.json | head -c 200); ROI table: $(tr '\n' ' ' < results/replication/pldg/roi_sources.csv) | committed P6: $(tr '\n' ' ' < results/replication/epvt/arms/roi_sources.csv)"
  $PL scripts/replication/p6b_pldg_arms.py --stage features_a --bias "$@" >> /workspace/logs/post.log 2>&1 || { log "FAILED features_a $*"; return 1; }
  $OURS scripts/replication/p6b_pldg_arms.py --stage heads --bias "$@" >> /workspace/logs/post.log 2>&1 || { log "FAILED heads $*"; return 1; }
  $OURS scripts/replication/p6b_pldg_arms.py --stage compare --bias "$@" $INTERIM >> /workspace/logs/post.log 2>&1 || { log "FAILED compare $*"; return 1; }
  log "comparison ($* $INTERIM): $(grep '^| ' results/replication/pldg/comparison.md | tail -n +3 | cut -d'|' -f2-12 | tr '\n' ';')"
  MSG="P6b machine 4: arm a and comparison, bias $* ${INTERIM:+(interim)} (A44/A53/A55)" gpush results/replication/pldg
}

LAUNCH=""
while pgrep -f "domainbed.scripts.train_latent_epvt|m4_p6b_train_logged" >/dev/null; do sleep 30; done
log "queue v3 (A55 order, A56 gate branch, cap US\$$CAP) started"
for s in 0 1; do one 1 $s || one 1 $s; done
# A56 items 2-3 logging for seeds 2-4: check first that the logging launcher leaves training unchanged (3 steps, seed 2, plain vs logged)
C=/workspace/runs_check
if [ ! -f $C/verdict ]; then
  rm -rf $C; mkdir -p $C
  PLDG_RUNROOT=$C/plain PLDG_STEPS=3 /workspace/Where_shortcut_sits/scripts/replication/m4_p6b_run.sh 1 2
  PLDG_RUNROOT=$C/logged PLDG_STEPS=3 PLDG_LAUNCH="$R/scripts/replication/m4_p6b_train_logged.py" /workspace/Where_shortcut_sits/scripts/replication/m4_p6b_run.sh 1 2
  python3 - > $C/verdict <<PY
import json
a=[json.loads(l) for l in open('$C/plain/pldg_bias1_1_seed2/results.jsonl')]; b=[json.loads(l) for l in open('$C/logged/pldg_bias1_1_seed2/results.jsonl')]
keys=['loss_dp','loss_a','loss_w']
d=max(abs(x[k]-y[k]) for x,y in zip(a,b) for k in keys) if len(a)==len(b)==2 else 9
import glob
ok = d < 1e-4 and len(glob.glob('$C/logged/pldg_bias1_1_seed2/clusters_*.npz'))==1 and sum(1 for _ in open('$C/logged/pldg_bias1_1_seed2/test_curve.jsonl'))==2
print('PASS' if ok else 'FAIL', 'max |loss diff| over', len(a), 'logged evaluations:', d, [(x['loss_dp'],y['loss_dp']) for x,y in zip(a,b)])
PY
fi
log "logging-launcher neutrality check: $(cat $C/verdict)"
grep -q '^PASS' $C/verdict && LAUNCH="$R/scripts/replication/m4_p6b_train_logged.py" || log "logging launcher NOT used (check failed); seeds 2-4 run plain"
for s in 2 3 4; do one 1 $s || one 1 $s; done
LAUNCH=""
cd $R && $OURS scripts/replication/p6b_pldg_arms.py --stage gate --bias 1 0.9 >> /workspace/logs/post.log 2>&1
G=$(python3 -c "import json;g=json.load(open('$R/results/replication/pldg/gate.json'))['1'];print(g['pass_0.05'])")
log "GATE bias 1: $(python3 -c "import json;g=json.load(open('$R/results/replication/pldg/gate.json'))['1'];print(g['test_auroc_per_seed'], 'mean', round(g['mean'],4), 'gap', round(g['gap'],4), 'pass', g['pass_0.05'], 'within0.03', g['within_0.03'])")"
MSG="P6b machine 4: gate, bias 1 (A44/A56)" gpush results/replication/pldg/gate.json results/replication/pldg/gate.md
if [ "$G" = "True" ]; then
  INTERIM=--interim armstage 1 || log "arm stage bias 1 failed (continuing with bias 0.9, A54)"
  for s in 0 1 2 3 4; do
    sp=$(spend); mr=$(maxrun_usd)
    if python3 -c "import sys;sys.exit(0 if $sp+$mr<=$CAP else 1)"; then log "bias 0.9 seed $s: spend \$$sp + one run \$$mr <= \$$CAP -> start"; one 0.9 $s || one 0.9 $s
    else log "bias 0.9 seed $s: spend \$$sp + one run \$$mr > \$$CAP -> not started (A55)"; break; fi
  done
  cd $R && $OURS scripts/replication/p6b_pldg_arms.py --stage gate --bias 1 0.9 >> /workspace/logs/post.log 2>&1 && \
    MSG="P6b machine 4: gate, bias 1 and 0.9 (A44/A55)" gpush results/replication/pldg/gate.json results/replication/pldg/gate.md
  if ls /workspace/runs/pldg_bias0.9_1_seed*/pldg__test_bias_0_1.json >/dev/null 2>&1; then INTERIM= armstage 1 0.9; fi
  log "QUEUE DONE (gate passed; spend \$$(spend))"
else
  log "GATE FAILED -> A56: no bias-0.9 run; diagnostic checklist, then arm a and the second-tier bias-1 comparison"
  cd $R && { $PL scripts/replication/p6b_pldg_diagnostics.py --stage gpu >> /workspace/logs/diag.log 2>&1; $OURS scripts/replication/p6b_pldg_diagnostics.py --stage report >> /workspace/logs/diag.log 2>&1; } || log "FAILED diagnostics (see diag.log)"
  MSG="P6b machine 4: A56 diagnostic checklist (gate failed)" gpush results/replication/pldg
  INTERIM= armstage 1 || log "arm stage bias 1 failed"
  log "QUEUE DONE (gate failed; A56 decision pending review of diagnostics.md; spend \$$(spend))"
fi
