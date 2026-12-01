#!/bin/bash
# P11 machine heartbeat in docs/REPLICATION_STATUS.md every 2 h (stage, spend, ETA).
R=/workspace/Where_shortcut_sits
while true; do
  sleep 7200
  [ -f /workspace/p11/STOP_HEARTBEAT ] && exit 0
  SP=$(python3 -c "import time;print('%.2f'%((time.time()-1796126981)/3600*0.22114145982227057+13.2*0.0026))")
  ST=$(tail -1 /workspace/logs/p11.log 2>/dev/null | cut -c1-220)
  N=$(ls /workspace/p11/scores/dcsm 2>/dev/null | grep -c json); E=$(ls /workspace/p11/scores/erm 2>/dev/null | grep -c json)
  cd $R && git pull -q --no-edit origin claude/festive-bohr-95evo5
  printf '\n### %s — P11 machine heartbeat\n- stage: %s\n- final runs scored: ERM* %s/10, DCSM %s/10; spend **US$%s** of US$5 (P11 clock since 12:09:41 UTC 1 Dec); ETA: competitor ≈ 1–2 h after data, arms ≈ 2–3 h after that\n' \
    "$(date -u '+%F %H:%M UTC')" "$ST" "$E" "$N" "$SP" >> docs/REPLICATION_STATUS.md
  git add docs/REPLICATION_STATUS.md && git commit -q -m "P11 machine heartbeat

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q origin HEAD:claude/festive-bohr-95evo5
done
