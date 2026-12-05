#!/bin/bash
# One FrontierRSI trial on the pod, as root, under the pod-wide trial lock (the caller holds it):
# reset the task, run the arm's player as `agent` for the task's own time budget, then grade the submission
# with the task's own tests/test.sh in a verifier-shaped tree, then audit the record.
#   trial.sh <arm> <task> <kind> <out_dir> [pack_dir]
#   kind: control (the instruction alone, as Harbor gives it) | clock (control, resumed until the budget ends:
#         pod/clockrun.sh) | hold (clock, never ended early) | assay (the pack's launch.sh)
# SMOKE_SECONDS=N shortens the agent phase to N seconds and skips grading (tests are never touched).
set -uo pipefail
ARM=$1 TASK=$2 KIND=$3 OUT=$4 PACK=${5:-}
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
PUB=$POD_ROOT/public/tasks/$TASK
TESTS=$POD_PRIVATE/tests/$TASK
PY=/opt/conda/bin/python
[ -f "$OUT/result.json" ] && { echo "done already: $OUT"; exit 0; }
rm -rf "$OUT"; mkdir -p "$OUT"
HOST=$(arm_host "$ARM") MODEL=$(arm_model "$ARM") EFFORT=$(arm_effort "$ARM")
tomlget() { $PY -c "import tomllib,sys;d=tomllib.load(open('$PUB/task.toml','rb'));$1"; }
AGENT_SEC=$(tomlget "print(d['agent']['timeout_sec'])")
[ -n "${SMOKE_SECONDS:-}" ] && AGENT_SEC=$SMOKE_SECONDS
VERIFY_SEC=$(tomlget "print(d['verifier']['timeout_sec'])")
mapfile -t TASK_ENV < <(tomlget "[print(f'{k}={v}') for k,v in d.get('environment',{}).get('env',{}).items()]")
mapfile -t VERIFY_ENV < <(tomlget "[print(f'{k}={v}') for k,v in d.get('verifier',{}).get('env',{}).items()]")

# --- reset: the task image's filesystem, a fresh agent home, nothing from earlier trials or the other arm ---
pkill -KILL -u agent 2>/dev/null; pkill -KILL -u runner 2>/dev/null; sleep 1
rm -rf /app /opt/runtime /opt/pack /opt/assay /tests /logs/verifier /home/agent
find /tmp /var/tmp /dev/shm -xdev \( -user agent -o -user runner \) -delete 2>/dev/null   # caches and files from earlier trials
cp -a "$PUB/environment/runtime" /opt/runtime
cp -a "$PUB/environment/app" /app
chmod -R a-w,a+rX /opt/runtime /app
chown -R agent:agent /app/submission && chmod -R u+rwX /app/submission
install -d -o agent -g agent /app/runs /home/agent
if [ "$KIND" = assay ]; then
  cp -a "$PACK" /opt/pack && cp -a "$(arm_dir "$ARM")/assay" /opt/assay
  chown -R root:root /opt/pack /opt/assay && chmod -R a+rX,go-w /opt/pack /opt/assay
fi
if [ "$HOST" = codex ]; then   # the sign-in only: no history, memories or config from anywhere else
  install -d -m 700 -o agent -g agent /home/agent/.codex
  install -m 600 -o agent -g agent "$POD_PRIVATE/codex-home/auth.json" /home/agent/.codex/auth.json
fi

# --- agent phase ---
START=$(date +%s); DEADLINE=$((START + AGENT_SEC))
AGENV=(HOME=/home/agent USER=agent LOGNAME=agent SHELL=/bin/bash LANG=C.UTF-8 TERM=xterm-256color
  PATH=$HERE/bin:/opt/conda/bin:/usr/local/bin:/usr/bin:/bin PYTHONPATH=/opt/runtime PYTHONUNBUFFERED=1
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false DO_NOT_TRACK=1
  "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" "DEADLINE_EPOCH=$DEADLINE" "TASK_NAME=${TASK##*/}"
  "PLAYER=$ARM" "PLAYER_HOST=$HOST" "PLAYER_MODEL=$MODEL" "PLAYER_EFFORT=$EFFORT"
  DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1)
TOKEN=(); [ "$HOST" = claude ] && TOKEN=(bash "$HERE/tokenexec")   # the token goes in on fd 3, never on a command line
AGENV+=("${TASK_ENV[@]}")
INSTR=$(cat "$PUB/instruction.md")
if [ "$KIND" = control ]; then
  if [ "$HOST" = claude ]; then
    CMD=(claude -p "$INSTR" --model "$MODEL" --effort "$EFFORT" --dangerously-skip-permissions
         --output-format stream-json --verbose --thinking-display summarized)
  else
    CMD=(codex exec --json --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox
         -m "$MODEL" -c "model_reasoning_effort=$EFFORT" "$INSTR")
  fi
elif [ "$KIND" = clock ] || [ "$KIND" = hold ]; then
  [ "$HOST" = claude ] || { echo "the clock-held control is written for Claude Code players"; exit 1; }
  AGENV+=("TASK_INSTRUCTION=$INSTR")
  [ "$KIND" = hold ] && AGENV+=(CLOCK_HOLD=1)
  CMD=(bash "$HERE/clockrun.sh")
else
  AGENV+=(PACK_HOME=/opt/pack ASSAY_HOME=/opt/assay TRIAL_LOG_DIR=/app/runs/assay-trial)
  CMD=(bash /opt/pack/launch.sh)
fi
echo "agent phase: arm=$ARM $TASK $KIND ${AGENT_SEC}s until $(date -d @"$DEADLINE")" | tee "$OUT/trial.log"
# Every 30 s: the player processes' command lines and which credential variables they hold (names only).
( while sleep 30; do
    for p in $(pgrep -u agent); do
      args=$(tr '\0\n' '\037\036' < /proc/$p/cmdline 2>/dev/null) || continue   # one line, even for multi-line prompts
      case "$args" in *claude*|*codex*) ;; *) continue ;; esac
      keys=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -oE '^(ANTHROPIC_API_KEY|ANTHROPIC_AUTH_TOKEN|OPENAI_API_KEY|CLAUDE_CODE_OAUTH_TOKEN|CODEX_API_KEY)=' | tr '\n' ' ')
      printf '%s\t%s\t%s\t%s\n' "$(date +%s)" "$p" "$keys" "$args"
    done
  done ) > "$OUT/ps.tsv" 2>/dev/null &
WATCH=$!
[ "$HOST" = claude ] && exec 3<"$POD_PRIVATE/claude_oauth_token"
( cd /app && timeout --kill-after=30 "$AGENT_SEC" setpriv --reuid=agent --regid=agent --init-groups \
    env -i "${AGENV[@]}" "${TOKEN[@]}" "${CMD[@]}" ) >"$OUT/agent.stdout" 2>"$OUT/agent.stderr" </dev/null
AGENT_EXIT=$?
exec 3<&-
END=$(date +%s)
kill $WATCH 2>/dev/null; pkill -KILL -u agent 2>/dev/null; sleep 1

# --- keep the record ---
cp -a /app/runs "$OUT/app-runs" 2>/dev/null
find "$OUT/app-runs" -name '*.safetensors' -delete 2>/dev/null   # the tool's case tensors: gigabytes, regenerable
cp -a /app/submission "$OUT/submission"
cp -a /home/agent/.claude/projects "$OUT/claude-projects" 2>/dev/null
cp -a /home/agent/.codex/sessions "$OUT/codex-sessions" 2>/dev/null
printf '{"arm":"%s","task":"%s","kind":"%s","host":"%s","model":"%s","effort":"%s","start":%s,"end":%s,"budget_s":%s,"agent_exit":%s}\n' \
  "$ARM" "$TASK" "$KIND" "$HOST" "$MODEL" "$EFFORT" "$START" "$END" "$AGENT_SEC" "$AGENT_EXIT" > "$OUT/trial.json"

if [ -n "${SMOKE_SECONDS:-}" ]; then
  rm -rf /app /opt/runtime /opt/pack /opt/assay /home/agent
  $PY -I "$HERE/audit.py" trial "$OUT" > /dev/null; exit 0
fi

# --- grade phase: a verifier-shaped tree (tests at /tests, only the artifact in /app/submission) ---
mv /opt/runtime /opt/runtime.agent; rm -rf /app /home/agent
mkdir -p /app/submission /app/runs /logs/verifier
cp "$OUT/submission/candidate.py" /app/submission/ 2>/dev/null
cp -a "$TESTS" /tests && chmod -R go-rwx /tests
VENV=(HOME=/root PATH=/opt/conda/bin:/usr/local/bin:/usr/bin:/bin PYTHONPATH=/tests PYTHONUNBUFFERED=1
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
  "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" "${VERIFY_ENV[@]}")
( cd /app && timeout "$VERIFY_SEC" env -i "${VENV[@]}" bash /tests/test.sh ) >"$OUT/verifier.log" 2>&1
echo "{\"verifier_exit\": $?}" > "$OUT/verifier_exit.json"
cp -a /logs/verifier "$OUT/verifier"
cp "$TESTS/reward_90pct.json" "$OUT/reward_rule.json"
rm -rf /tests /app /opt/runtime.agent /opt/pack /opt/assay /logs/verifier

$PY -I "$HERE/audit.py" trial "$OUT"
# The grader's output names the hidden cases and checks: it goes to the root-only review tree.
bash "$HERE/seal.sh" "$ARM" "$OUT"
