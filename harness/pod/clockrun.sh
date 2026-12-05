#!/bin/bash
# The clock-held control: the instruction alone, as in a control trial, but whenever the player ends its
# turn before the budget is spent, the session is resumed (claude -p --continue) with a note that time
# remains. No pack, no constitution, no predictions, no modules, no method advice: only the clock.
# Runs as the agent user inside trial.sh's timeout; DEADLINE_EPOCH and TASK_INSTRUCTION come from trial.sh.
# CLOCK_HOLD=1 (the full-clock control): the same note, but short sessions never end the trial; the player is
# resumed until the budget ends, as ASSAY's stop gate refuses every stop with time left, with a 5-minute wait
# after each session under a minute (from 2026-12-04 08:10 UTC; the 20-second cadence used up the usage window).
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
  took=$(( $(date +%s) - t0 ))
  if [ "${CLOCK_HOLD:-0}" = 1 ]; then
    # Full-clock control: a session under a minute (the player declined) is followed by a 5-minute wait before
    # the next note, so the player is told every few minutes that time remains without a resume every 20 s.
    [ "$took" -lt 60 ] && sleep 300
  elif [ "$took" -lt 20 ]; then short=$(( ${short:-0} + 1 )); [ "$short" -ge 5 ] && break; sleep 20
  else short=0; fi
done
echo "{\"clockrun\":\"end\",\"sessions\":$n,\"at\":$(date +%s)}"
