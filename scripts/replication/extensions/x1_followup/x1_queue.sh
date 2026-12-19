#!/bin/bash
# X1 queues (label-free GPU lane; CPU lane), sequential within a lane; a stage failure is logged and the queue moves on to independent work.
lane=$1; R=/workspace/data/extensions/x1_followup; RUN=$R/x1_run.sh; L=/workspace/logs/x1.log
waitpid() { while pgrep -f "x1_followup/x1.py $1" >/dev/null; do sleep 60; done; }
waitfile() { while [ ! -e "$1" ]; do sleep 120; done; }
if [ "$lane" = gpu ]; then
  waitpid a10_extract
  for s in a9_extract a11_extract p6_extract; do $RUN $s || echo "$(date -u +%H:%M) X1_QUEUE gpu $s failed" >> $L; done
else
  waitpid p1b
  waitfile $R/a10_extract.done; $RUN a10_score || echo "$(date -u +%H:%M) X1_QUEUE cpu a10_score failed" >> $L
  waitfile $R/a9_extract.done;  $RUN a9_score  || echo "$(date -u +%H:%M) X1_QUEUE cpu a9_score failed" >> $L
  waitfile $R/a11_extract.done; $RUN a11_score || echo "$(date -u +%H:%M) X1_QUEUE cpu a11_score failed" >> $L
  waitfile $R/p6_extract.done;  $RUN p6_score  || echo "$(date -u +%H:%M) X1_QUEUE cpu p6_score failed" >> $L
fi
echo "$(date -u +%H:%M) X1_QUEUE $lane end" >> $L
