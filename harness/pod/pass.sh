#!/bin/bash
# Every trial of one arm, one kind, skipping trials that already have a result. Each trial takes the
# pod-wide trial lock, so the two arms' trials never overlap.
#   pass.sh <arm> controls          the instruction alone (run once per arm)
#   pass.sh <arm> clock             the instruction alone, held to the clock (pod/clockrun.sh)
#   pass.sh <arm> hold              the same, resumed until the budget ends (never ended early)
#   RSI_TRIALS=N overrides the trial count (config.sh TRIALS)
#   pass.sh <arm> assay <NN>        the arm's pack of pass NN
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
ARM=$1 KIND=$2 PASS=${3:-}
A=$(arm_dir "$ARM"); U=fable_$ARM
if [ "$KIND" = controls ]; then BASE=$A/controls; PACK=""; K=control
elif [ "$KIND" = clock ]; then BASE=$A/clock-controls; PACK=""; K=clock
elif [ "$KIND" = hold ]; then BASE=$A/hold-controls; PACK=""; K=hold
else BASE=$A/passes/pass-$PASS/trials; PACK=$A/passes/pass-$PASS/pack; K=assay
  # Never trust a gate.json in the pass folder (Fable owns it): gate again as root, then require the approval.
  /opt/conda/bin/python -I "$HERE/audit.py" gate "$ARM" "$A/passes/pass-$PASS" "$A/assay" "$ASSAY_BASE_TAG" \
    || { echo "pass-$PASS of arm $ARM has not passed its gate"; exit 1; }
  [ -f "$REVIEW_DIR/$ARM/pass-$PASS/APPROVED" ] || { echo "pass-$PASS of arm $ARM is not approved (./rsi approve $ARM $PASS)"; exit 1; }
fi
for k in $(seq 1 "${RSI_TRIALS:-$TRIALS}"); do
  for task in $TASKS; do
    out=$BASE/${task##*/}/t$k
    [ -f "$out/result.json" ] && continue
    flock "$TRIAL_LOCK" bash "$HERE/trial.sh" "$ARM" "$task" "$K" "$out" "$PACK"
    chown -R "$U:$U" "$BASE"
    # A failed candidate still gets a reward file (reward 0); none at all means the grader itself broke.
    [ -f "$out/submission/candidate.py" ] || { echo "no submission was kept for $out"; exit 1; }   # the starter is always there
    g=$(grader_dir "$ARM" "$out")
    [ -f "$g/verifier/reward.json" ] && [ -f "$out/result.json" ] || { echo "the grader wrote no reward for $out; see $g/verifier.log"; exit 1; }
  done
done
/opt/conda/bin/python -I "$HERE/report.py" "$BASE" > "$BASE/RESULTS.md"
chown "$U:$U" "$BASE/RESULTS.md"
cat "$BASE/RESULTS.md"
