#!/bin/bash
# The one root command a Fable may run (through sudo): a short, ungraded trial of its own arm's pack.
#   sudo /usr/local/lib/rsi/pod/smoke.sh <pass NN> <task name> <minutes ≤ 30>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
ARM=${SUDO_USER#fable_}
[[ " $ARMS " == *" $ARM "* ]] || { echo "smoke.sh is for the arms' Fable users"; exit 2; }
PASS=$1 NAME=$2 MIN=$3
[[ $PASS =~ ^[0-9][0-9]$ && $MIN =~ ^[0-9]+$ && $MIN -ge 1 && $MIN -le 30 ]] || { echo "usage: smoke.sh NN task minutes(1-30)"; exit 2; }
TASK=""; for t in $TASKS; do [ "${t##*/}" = "$NAME" ] && TASK=$t; done
[ -n "$TASK" ] || { echo "unknown task $NAME (one of: $TASKS)"; exit 2; }
A=$(arm_dir "$ARM"); OUT=$A/passes/pass-$PASS/smoke/$NAME-$(date +%Y%m%d-%H%M%S)
echo "waiting for the trial lock (another trial may be running)..."
SMOKE_SECONDS=$((MIN * 60)) flock "$TRIAL_LOCK" bash "$HERE/trial.sh" "$ARM" "$TASK" assay "$OUT" "$A/passes/pass-$PASS/pack"
chown -R "fable_$ARM:fable_$ARM" "$A/passes/pass-$PASS/smoke"
echo "record: $OUT (smoke.json is the audit; agent.stdout, agent.stderr, ps.tsv, app-runs/, submission/, claude-projects/ or codex-sessions/)"
