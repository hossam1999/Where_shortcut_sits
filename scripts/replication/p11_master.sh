#!/bin/bash
# P11 machine (A62): extract + preflight 4(a,b,d) -> competitor (features, ERM*, DCSM + futility) -> gate -> ROIs -> arms -> compare.
# Each stage commits/pushes; any preflight failure stops P11 before training (A62). Budget: P11 spend clock (12:09:41 UTC 1 Dec).
R=/workspace/Where_shortcut_sits; L=/workspace/logs/p11.log; OURS=$R/.venv/bin/python; KINA=/workspace/envs/kina/bin/python
export WTSS_DATA=/workspace/data MEDIMAGEINSIGHT_REPO=/workspace/models/MedImageInsights
log(){ echo "$(date -u +%F_%T) $*" | tee -a $L; }
spend(){ python3 -c "import time;print(round((time.time()-1796126981)/3600*0.22114145982227057+13.2*0.0026,3))"; }
gpush(){ cd $R; git add "$@" && git commit -q -m "$MSG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || true
  for i in 1 2 3 4 5; do git pull -q --no-edit origin claude/festive-bohr-95evo5 && git push -q origin HEAD:claude/festive-bohr-95evo5 && { log "pushed: $MSG"; return 0; }; git merge --abort 2>/dev/null; sleep 30; done; log "PUSH FAILED: $MSG"; }
until grep -q "ZIP_DONE\|ZIP_FAILED" /workspace/logs/p11_zip.log; do sleep 30; done
grep -q ZIP_FAILED /workspace/logs/p11_zip.log && { log "STOP: CheXpert archive download failed"; exit 1; }
if [ ! -f /workspace/p11/preflight_4abd.json ]; then
  $OURS /workspace/p11/extract_needed.py > /workspace/logs/p11_extract.log 2>&1 || { log "STOP: extraction failed"; exit 1; }
fi
python3 - <<'PY' || { log "STOP: preflight 4(a/b/d) failed (A62) - see /workspace/p11/preflight_4abd.json"; exit 1; }
import json,sys
r=json.load(open('/workspace/p11/preflight_4abd.json'))
ok = r['csv_data_paths_missing']==0 and r['resolves_after_extraction']==r['csv_data_unique_paths'] and r['image_size_median_wh'][0]<=420 and r['image_size_median_wh'][1]<=420
print(r); sys.exit(0 if ok else 1)
PY
rm -f /workspace/data/chexpert_zip/chexpert.zip && log "archive deleted after extraction (rebuildable); free disk $(df -h / | tail -1 | awk '{print $4}')"
mkdir -p $R/results/replication/kina && cp /workspace/p11/preflight_4abd.json $R/results/replication/kina/preflight_4abd.json
MSG="P11: preflight 4(a,b,d) passed (data counts, paths, image sizes)" gpush results/replication/kina/preflight_4abd.json
log "competitor start (spend \$$(spend))"
$R/scripts/replication/p11_competitor.sh || { log "STOP: competitor stage failed"; exit 1; }
mkdir -p $R/results/replication/kina/scores && cp /workspace/p11/scores/erm/final_run_*.* $R/results/replication/kina/scores/ 2>/dev/null
for f in /workspace/p11/scores/erm/final_run_*; do cp $f $R/results/replication/kina/scores/erm_$(basename $f); done
for f in /workspace/p11/scores/dcsm/final_run_* /workspace/p11/scores/dcsm/FUTILITY; do [ -f $f ] && cp $f $R/results/replication/kina/scores/dcsm_$(basename $f); done
rm -f $R/results/replication/kina/scores/final_run_*
cp /workspace/p11/erm.log $R/results/replication/kina/erm_star_train.log; cp /workspace/p11/dcsm.log $R/results/replication/kina/dcsm_train.log
cd $R && $OURS scripts/replication/p11_gate_compare.py gate >> $L 2>&1 || log "FAILED gate"
MSG="P11: ERM* and DCSM final runs (per-image scores), gate (A62)" gpush results/replication/kina
log "GATE: $(grep -m1 'Gate:\|futility' $R/results/replication/kina/gate.md)"
log "arms start (spend \$$(spend))"
for roi in template perimage; do
  [ $roi = template ] && { $OURS scripts/replication/p11_arms.py rois >> /workspace/logs/p11_arms.log 2>&1 || { log "FAILED rois"; break; }; }
  (cd $R && $KINA scripts/replication/p11_arms.py features_a --roi $roi >> /workspace/logs/p11_arms.log 2>&1) || log "FAILED features_a $roi"
  $OURS scripts/replication/p11_arms.py features_bc --roi $roi >> /workspace/logs/p11_arms.log 2>&1 || log "FAILED features_bc $roi"
  $OURS scripts/replication/p11_arms.py armd --roi $roi >> /workspace/logs/p11_arms.log 2>&1 || log "FAILED armd $roi"
  $OURS scripts/replication/p11_arms.py heads --roi $roi >> /workspace/logs/p11_arms.log 2>&1 || log "FAILED heads $roi"
  $OURS scripts/replication/p11_gate_compare.py compare --roi $roi >> $L 2>&1 || log "FAILED compare $roi"
  MSG="P11: arms and comparison, ROI $roi (A62)" gpush results/replication/kina
  log "arms $roi done (spend \$$(spend))"
done
log "P11 MASTER DONE (spend \$$(spend))"
