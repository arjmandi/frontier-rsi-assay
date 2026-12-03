#!/bin/bash
# The clock-held control: the instruction alone, as in a control trial, but whenever the player ends its
# turn before the budget is spent, the session is resumed (claude -p --continue) with a note that time
# remains. No pack, no constitution, no predictions, no modules, no method advice: only the clock.
# Runs as the agent user inside trial.sh's timeout; DEADLINE_EPOCH and TASK_INSTRUCTION come from trial.sh.
set -u
LAST_START=${CLOCK_LAST_START:-180}   # no new session in the last 3 minutes
FLAGS=(--dangerously-skip-permissions --output-format stream-json --verbose --thinking-display summarized)
n=1
echo "{\"clockrun\":\"session\",\"n\":$n,\"at\":$(date +%s)}"
claude -p "$TASK_INSTRUCTION" "${FLAGS[@]}"
while :; do
  left=$(( DEADLINE_EPOCH - $(date +%s) ))
  [ "$left" -le "$LAST_START" ] && break
  n=$((n+1)); mins=$(( left / 60 ))
  echo "{\"clockrun\":\"session\",\"n\":$n,\"at\":$(date +%s),\"left_s\":$left}"
  t0=$(date +%s)
  claude -p --continue "You ended your turn, but the task's time budget is not spent: about $mins minutes remain. The file in /app/submission when the time ends is what will be graded. Keep working on the task until then." "${FLAGS[@]}"
  # A session that ends at once (an API or sign-in error) must not spin: back off, and give up after 5 in a row.
  if [ $(( $(date +%s) - t0 )) -lt 20 ]; then short=$(( ${short:-0} + 1 )); [ "$short" -ge 5 ] && break; sleep 20
  else short=0; fi
done
echo "{\"clockrun\":\"end\",\"sessions\":$n,\"at\":$(date +%s)}"
