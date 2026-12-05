#!/bin/bash
# Runs as root and owns an arm's queued job until the queue is done.
# Every 5 minutes: (1) copies the arm's control records, sealed grader output and loop logs to /workspace
# (the pod volume, which survives a pod stop; /srv is on the container disk, which a stop wipes);
# (2) if the newest trial's last five player sessions all ended in error: when the errors are the
# subscription's usage limit (HTTP 429 with a reset time), stops the queue, discards the cut-short trial,
# sleeps until the reset and starts the queue again (finished trials are skipped); any other error stops
# the queue for good.
#   watchdog.sh <arm> <queue command...>
set -u
ARM=$1; shift; QUEUE=("$@")
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
A=$(arm_dir "$ARM"); B=/workspace/rsi-backup; LOG=$B/watchdog.log; LOCK=$POD_BASE/rsi-job-$ARM.lock
mkdir -p "$B/arms" "$B/grader"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
backup() {
  for k in hold-controls clock-controls; do
    [ -d "$A/$k" ] && rsync -a --exclude '*.safetensors*' "$A/$k/" "$B/arms/$k/"
    [ -d "$REVIEW_DIR/$ARM/grader/$k" ] && rsync -a "$REVIEW_DIR/$ARM/grader/$k/" "$B/grader/$k/"
  done
  rsync -a "$POD_BASE/rsi-logs/" "$B/rsi-logs/"
}
start_queue() { setsid -f flock "$LOCK" "${QUEUE[@]}" >> "$POD_BASE/rsi-logs/$ARM-queue.log" 2>&1 < /dev/null; sleep 5; }
stop_queue() {
  for p in $(pgrep -f "^flock $LOCK"); do kill "$p"; done
  for p in $(pgrep -f "^bash $HERE/(pass|trial)\.sh"); do kill "$p"; done
  pkill -KILL -u agent; sleep 5
}
start_queue; say "queue started: ${QUEUE[*]}"
while :; do
  sleep 300; backup
  cur=$(ls -t "$A"/hold-controls/*/*/agent.stdout "$A"/clock-controls/*/*/agent.stdout 2>/dev/null | head -1)
  if [ -n "$cur" ] && [ "$(grep -h '"type":"result"' "$cur" | tail -5 | grep -c '"is_error":true')" -ge 5 ]; then
    stop_queue
    reset=$(grep -h '"type":"rate_limit_event"' "$cur" | tail -1 | grep -o '"resetsAt":[0-9]*' | head -1 | cut -d: -f2)
    if grep -h '"type":"result"' "$cur" | tail -5 | grep -q '"api_error_status":429' && [ -n "$reset" ]; then
      d=$(dirname "$cur"); [ -f "$d/result.json" ] || rm -rf "$d"
      say "usage limit in $d: trial discarded, queue resumes after $(date -u -d @"$reset" +%FT%TZ)"
      sleep $(( reset - $(date +%s) + 300 )); start_queue; say "queue resumed"; continue
    fi
    say "five player sessions in a row ended in a non-limit error in $cur: queue stopped"; backup; exit 0
  fi
  if flock -n "$LOCK" true && ! pgrep -f "^flock $LOCK" >/dev/null; then say "queue finished; final backup"; backup; exit 0; fi
done
