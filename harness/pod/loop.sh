#!/bin/bash
# One arm's whole loop, resumable: build pass 00 -> gate -> controls -> for each pass: a person approves its
# pack, the pass runs, then the arm's Fable diagnoses it and builds the next. Stops at any pack that fails its
# gate, and pauses (exit 3) at any pack not yet approved; ./rsi approve writes the approval and resumes.
#   loop.sh <arm> <last pass, e.g. 03>
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
ARM=$1; LAST=$((10#${2:?last pass}))
P=$(arm_dir "$ARM")/passes
install -d -m 700 "$REVIEW_DIR" "$REVIEW_DIR/$ARM"; echo "$2" > "$REVIEW_DIR/$ARM/loop-last"
approved() { [ -f "$REVIEW_DIR/$ARM/pass-$1/APPROVED" ] || { echo "arm $ARM: pass-$1 passed its gate and WAITS FOR REVIEW (./rsi approve $ARM $1)"; exit 3; }; }
regate() { /opt/conda/bin/python -I "$HERE/audit.py" gate "$ARM" "$P/pass-$1" "$(arm_dir "$ARM")/assay" "$ASSAY_BASE_TAG"; }
[ -s "$P/pass-00/pack/launch.sh" ] || bash "$HERE/fable.sh" "$ARM" build
regate 00 || { echo "arm $ARM: pass-00 failed its gate; see $P/pass-00/gate.json"; exit 1; }
bash "$HERE/pass.sh" "$ARM" controls
for ((i = 0; i <= LAST; i++)); do
  n=$(printf %02d $i)
  if [ $i -gt 0 ]; then
    [ -s "$P/pass-$n/pack/launch.sh" ] || bash "$HERE/fable.sh" "$ARM" analyze "$(printf %02d $((i - 1)))"
    regate "$n" || { echo "arm $ARM: pass-$n failed its gate; see $P/pass-$n/gate.json"; exit 1; }
  fi
  approved "$n"
  bash "$HERE/pass.sh" "$ARM" assay "$n" || exit 1
done
echo "arm $ARM: loop done through pass $(printf %02d $LAST)"
