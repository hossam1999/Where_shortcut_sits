#!/bin/bash
# Machine 4 heartbeat in docs/REPLICATION_STATUS.md every 2 h (A54 step 12)
R=/workspace/Where_shortcut_sits; DPH=0.22114145982227057; T0=1795992977.9
gitpush(){ cd $R; for i in 1 2 3; do git pull -q --no-edit origin claude/festive-bohr-95evo5 && git push -q origin HEAD:claude/festive-bohr-95evo5 && return 0
  git merge --abort 2>/dev/null; sleep 30; done; return 1; }
while true; do
  sleep 7200
  [ -f /workspace/work/STOP_HEARTBEAT ] && exit 0
  T=$(python3 /workspace/work/hb.py)
  cd $R && printf '\n### %s — Machine 4 heartbeat\n%s\n' "$(date -u '+%F %H:%M UTC')" "$T" >> docs/REPLICATION_STATUS.md && \
    git add docs/REPLICATION_STATUS.md && git commit -q -m "Machine 4 heartbeat (P6b)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && gitpush
done
