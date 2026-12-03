#!/bin/bash
# Run one arm's Fable on the pod as that arm's user, headless, from a fresh home (no memory carried between
# sessions or across arms; the session's transcript is kept in the pass's fable/ directory).
#   fable.sh <arm> build              write the arm's pass-00 pack (ASSAY branch rsi-frontier/<arm>/pass-00)
#   fable.sh <arm> analyze <NN>       read pass NN, write pass NN+1 (branch rsi-frontier/<arm>/pass-NN+1)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
ARM=$1 ROLE=$2
A=$(arm_dir "$ARM"); U=fable_$ARM; G="sudo -u $U git -C $A/assay"
# Fable never sees the grader's output, and nothing of an earlier session survives outside the records.
/opt/conda/bin/python -I "$HERE/audit.py" sealed "$A" || { echo "arm $ARM: grader output in the arm's tree; not starting Fable"; exit 1; }
clean_user() { pkill -KILL -u "$U" 2>/dev/null; sleep 1; find /tmp /var/tmp /dev/shm -xdev -user "$U" -delete 2>/dev/null; }
clean_user
if [ "$ROLE" = build ]; then PASS=00; NEXT=00
else PASS=$3; NEXT=$(printf %02d $((10#$PASS + 1)))
  $G checkout -q -B "rsi-frontier/$ARM/pass-$NEXT" "rsi-frontier/$ARM/pass-$PASS"
fi
D=$A/passes/pass-$NEXT
[ -s "$D/pack/launch.sh" ] && { echo "arm $ARM pass-$NEXT already has a pack; delete it to rebuild"; exit 1; }
sudo -u "$U" mkdir -p "$D/pack" "$D/fable"
TS=$(date +%Y%m%d-%H%M%S); H=/home/$U/session-$TS
sudo -u "$U" mkdir -p "$H"
BRIEF=$(sed -e "s/{{ARM}}/$ARM/g" -e "s/{{HOST}}/$(arm_host "$ARM")/g" -e "s/{{MODEL}}/$(arm_model "$ARM")/g" \
  -e "s/{{EFFORT}}/$(arm_effort "$ARM")/g" -e "s/{{PASS}}/$PASS/g" -e "s/{{NEXT}}/$NEXT/g" \
  -e "s@{{ARMDIR}}@$A@g" -e "s@{{PUBLIC}}@$POD_ROOT/public@g" -e "s@{{POD_ROOT}}@$POD_ROOT@g" "$HERE/../briefs/rules.md" "$HERE/../briefs/$ROLE.md")
printf '%s\n' "$BRIEF" | sudo -u "$U" tee "$D/fable/BRIEF-$ROLE.md" >/dev/null
( cd "$A" && timeout --kill-after=60 $((FABLE_HOURS * 3600)) setpriv --reuid="$U" --regid="$U" --init-groups \
    env -i HOME="$H" USER="$U" LOGNAME="$U" SHELL=/bin/bash LANG=C.UTF-8 TERM=xterm-256color \
    PATH=/opt/conda/bin:/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES= DISABLE_AUTOUPDATER=1 \
    bash "$HERE/tokenexec" claude -p --model "$FABLE_MODEL" --effort "$FABLE_EFFORT" --dangerously-skip-permissions \
      --output-format stream-json --verbose --thinking-display summarized \
) >"$D/fable/$ROLE-$TS.jsonl" 2>"$D/fable/$ROLE-$TS.stderr" <"$D/fable/BRIEF-$ROLE.md" 3<"$POD_PRIVATE/claude_oauth_token"
# The brief goes in on stdin, never as an argument: a pkill -f in a pack's dry run must not match this session.
echo "fable $ARM $ROLE exit $?"
cp -a "$H/.claude/projects" "$D/fable/claude-projects-$TS" 2>/dev/null
rm -rf "$H"; clean_user
$G log --oneline "$ASSAY_BASE_TAG..HEAD" > "$D/fable/assay-commits.txt"
$G status --porcelain > "$D/fable/assay-uncommitted.txt"
chown -R "$U:$U" "$D"
/opt/conda/bin/python -I "$HERE/audit.py" gate "$ARM" "$D" "$A/assay" "$ASSAY_BASE_TAG"
