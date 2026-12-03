#!/bin/bash
# Move a graded trial's grader output to the root-only review tree. That output names the hidden cases (shapes,
# per-case errors, memory) and the hidden checks (logs, tracebacks), so the arm's Fable never sees it. Fable
# keeps result.json: the graded time, % of best, reward and validity. Safe to rerun.
#   seal.sh <arm> <trial dir>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
ARM=$1 OUT=${2%/}
G=$(grader_dir "$ARM" "$OUT")
install -d -m 700 -o root -g root "$REVIEW_DIR/$ARM" "$REVIEW_DIR/$ARM/grader"
mkdir -p "$G"
for f in verifier verifier.log verifier_exit.json reward_rule.json; do
  [ -e "$OUT/$f" ] || continue
  rm -rf "${G:?}/$f"; mv "$OUT/$f" "$G/$f"
done
