#!/bin/bash
# Push from the detached extension worktree to the existing branch (pull first; backoff; never force). Usage: push.sh "msg" paths...
set -u; cd /workspace/wt_ext; msg="$1"; shift; git add -- "$@" && git commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || { echo "nothing to commit"; }
for i in 1 2 3 4 5; do
  git pull -q --no-edit origin claude/festive-bohr-95evo5 && git push -q origin HEAD:claude/festive-bohr-95evo5 && { git log -1 --format=%h; exit 0; }
  sleep $((i * 15))
done; echo PUSH_FAILED; exit 1
