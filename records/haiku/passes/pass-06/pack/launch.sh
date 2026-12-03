#!/bin/bash
# launch.sh: one trial of the kernel-bench pack. The trial runs it as `agent`, in /app, with PLAYER_HOST,
# PLAYER_MODEL, PLAYER_EFFORT, TASK_NAME, DEADLINE_EPOCH, PACK_HOME, ASSAY_HOME and TRIAL_LOG_DIR set.
#
#   1. the operator's side: the run directory, the run's registry, `assay start`, `assay hooks install`;
#   2. the player: ASSAY's own session runner, with the named host, held to the clock (--to-clock): a session
#      may end, the run ends only when the runner's clock does;
#   3. the end: the daemon stopped, the banked best at the graded path.
#
# The submission is safe at every moment, not only at the end: the world script puts the banked best back at
# the graded path after every action, and no action starts a tool run that would end inside the last
# KW_RESERVE_SECONDS. The stop and continue rules are the runner's and the Stop gate's (the arm's ASSAY branch):
# one invocation of the runner, with --to-clock, a prompt of its own for every session after the first,
# --hold-file (the world script says what work is under a hold: a raise of the banked best, and nothing else;
# and what the gate tells a held session) and --last-start-seconds (no fresh session in the last minutes, and
# the session running then is held to the clock).
set -u

: "${DEADLINE_EPOCH:?launch.sh needs DEADLINE_EPOCH}" "${TASK_NAME:?launch.sh needs TASK_NAME}"
PACK_HOME=${PACK_HOME:-/opt/pack}
ASSAY_HOME=${ASSAY_HOME:-/opt/assay}
LOG=${TRIAL_LOG_DIR:-/app/runs/assay-trial}
HOST=${PLAYER_HOST:-claude}
RUN=$LOG/run                 # the run directory: the player's working directory
SESSIONS=$LOG/sessions       # the session runner's state: its ledger, prompts, player output, the Stop gate's file
OPERATOR=$LOG/operator       # the operator's files, outside the run directory: token, hook policy, the run's registry
ASSAY_BIN=$ASSAY_HOME/bin/assay
TASK_PY=/opt/conda/bin/python

# The clock. A tool run may not end inside the last RESERVE seconds, and the runner ends at the same moment:
# one clock for the status, kclock and the Stop gate (pass 01: the gate's minutes ran 1.5 to 2.5 ahead of the
# status's, players called the gate stale, and six or seven sessions a trial started after the last run could).
# That leaves this script RESERVE seconds to stop the daemon and put the banked best in place.
RESERVE=150
END_MARGIN=$RESERVE
export KW_RESERVE_SECONDS=$RESERVE
export KW_RUN_DIR=$RUN
# The pace module reads the runner's ledger of ended sessions from here (the RESUME CHECK of a new session).
export KW_SESSIONS_DIR=$SESSIONS
# The world script keeps this file current for the Stop gate: a count of work, and the note of a hold.
export KW_HOLD_FILE=$RUN/.assay/world_state/hold.json
# The launcher finds the run from any directory of the player's shell (pass 00: RUN_MISSING from work/).
export ASSAY_DEFAULT_RUN_DIR=$RUN

mkdir -p "$RUN" "$SESSIONS" "$OPERATOR" "$LOG/anchors" "$HOME/.cache/assay-pyc" 2>/dev/null
exec > >(tee -a "$LOG/launch.log") 2>&1
say() { echo "LAUNCH | $(date -u +%H:%M:%S) | $*"; }
say "task $TASK_NAME | host $HOST | model ${PLAYER_MODEL:-?} | effort ${PLAYER_EFFORT:-?} | deadline in $(( DEADLINE_EPOCH - $(date +%s) )) s"

# ASSAY runs under the system Python 3.12 (numpy 2); the task's tool runs under the task's own interpreter,
# which the world script calls by path. ASSAY is used where the trial put it, read-only; its bytecode cache
# and its anchors go where `agent` can write. The task's PYTHONPATH is the tool's, not the harness's: the
# world script sets it for the tool, and the player's shell does not carry it.
export ASSAY_PYTHON=/usr/bin/python3
export PYTHONPYCACHEPREFIX=$HOME/.cache/assay-pyc
export ASSAY_ANCHOR_DIR=$LOG/anchors
export KW_RUNTIME=${PYTHONPATH:-/opt/runtime}
export KW_TASK_PYTHON=${KW_TASK_PYTHON:-$TASK_PY}
unset PYTHONPATH
# The three limits that can cut a paid action short, set above the longest tool run (seconds <= 900):
# the world engine's timeout is 1080 s in recipe.json; the broker client waits 1140 s; the Bash tool 1200 s.
export ASSAY_BROKER_TIMEOUT=1140
export BASH_DEFAULT_TIMEOUT_MS=1200000
export BASH_MAX_TIMEOUT_MS=1200000
# The trial's PATH keeps its first entry (the model and effort pin); the pack's free commands go last.
export PATH=$PATH:$PACK_HOME/bin

finalize() {
  # The end, also reached on TERM: no daemon, no tool run left, the banked best at the graded path.
  trap '' TERM INT
  say "finalize: stopping the daemon"
  timeout 40 "$ASSAY_BIN" --run-dir "$RUN" stop 2>&1 | tail -n 1
  pkill -KILL -f "$PACK_HOME/world/kernel_world.py act" 2>/dev/null
  pkill -KILL -f "$KW_RUNTIME/(develop|practice_driver|sweep_worker|check_sweep)[.]py" 2>/dev/null
  # A probe script still running: any process whose working directory is the player's work/.
  for entry in /proc/[0-9]*; do
    [ "$(readlink "$entry/cwd" 2>/dev/null)" = "$RUN/work" ] && kill -KILL "${entry#/proc/}" 2>/dev/null
  done
  sleep 1
  KW_RUNTIME=$KW_RUNTIME timeout 30 /usr/bin/python3 "$PACK_HOME/world/kernel_world.py" finalize \
      --workdir "$RUN/work" --state "$RUN/.assay/world_state"
  echo
  timeout 60 "$ASSAY_BIN" --run-dir "$RUN" audit 2>&1 | tail -n 3
  say "finalize: done, $(( DEADLINE_EPOCH - $(date +%s) )) s before the deadline"
}
trap 'say "signal"; kill $RUNNER_PID 2>/dev/null; wait $RUNNER_PID 2>/dev/null; finalize; exit 0' TERM INT
RUNNER_PID=

# --- 1. the operator's side -------------------------------------------------------------------------------
# The player's prompt is one line that names two files to read: the brief (the pack's text, then the task's
# own statement, unchanged) and the manual. One line, because the trial's audit reads the player's model from
# a line-based snapshot of its command line, and the runner puts --model after the prompt.
STATEMENT=$PACK_HOME/tasks/$TASK_NAME.md
[ -f "$STATEMENT" ] || { say "no statement for $TASK_NAME in the pack"; exit 3; }
{ sed "s#@ASSAY_HOME@#$ASSAY_HOME#g" "$PACK_HOME/prompt/BRIEF.md"; cat "$STATEMENT"; } > "$RUN/BRIEF.md"
sed "s#@ASSAY_HOME@#$ASSAY_HOME#g" "$PACK_HOME/prompt/PLAYER.md" | tr -d '\n\t' > "$RUN/PLAYER.md"
# The prompt of every session after the first, one line too: it continues a run, and what an earlier session
# concluded is to be judged again.
sed "s#@ASSAY_HOME@#$ASSAY_HOME#g" "$PACK_HOME/prompt/RESUME.md" | tr -d '\n\t' > "$RUN/RESUME.md"

# The run's registry: the pack's, with its module named by its full path.
/usr/bin/python3 - "$PACK_HOME/world" "$OPERATOR/registry.json" <<'PY'
import json, sys
from pathlib import Path
world = Path(sys.argv[1])
registry = json.loads((world / "registry.json").read_text())
registry["modules"] = [str(world / name) for name in registry.get("modules", [])]
Path(sys.argv[2]).write_text(json.dumps(registry, indent=2) + "\n")
PY

if [ ! -f "$RUN/.assay/config.json" ]; then
  # The daemon, and through it the tool and the candidate, never hold the player's sign-in.
  env -u CLAUDE_CODE_OAUTH_TOKEN "$ASSAY_BIN" --run-dir "$RUN" start "$TASK_NAME" \
      --adapter "$PACK_HOME/world/adapter.py:factory" --registry "$OPERATOR/registry.json" \
      --owner-token-file "$OPERATOR/owner.token" > "$OPERATOR/start.log" 2>&1
  grep -E "^(STARTED|RESUMED|ERROR)" "$OPERATOR/start.log" | head -n 3
  grep -q "^STARTED" "$OPERATOR/start.log" || { say "the run did not start; see $OPERATOR/start.log"; tail -n 5 "$OPERATOR/start.log"; exit 3; }
fi

# The tool-call policy (PreToolUse and PostToolUse): every Bash call is recorded, and the ways around the
# adapter are refused: the task's tool and its drivers, the graded path, the world script itself, and a Python
# interpreter started from the player's shell. Code runs on the GPU through the four actions alone; a script
# of the player's own is the PROBE action, which keeps it and its output in the record.
PYTHON_DENY='(^|[;&|`\n]\s*|\$\(\s*)((time|nohup|exec|command|env|nice|stdbuf\s+\S+|timeout\s+\S+)\s+)*(\w+=\S*\s+)*(\S*/)?(python[0-9.]*|ipython[0-9.]*|pypy[0-9.]*|conda|uv|pytest)(\s|$)'
ASSAY=$ASSAY_BIN "$ASSAY_BIN" --run-dir "$RUN" hooks install --policy "$OPERATOR/hooks.json" \
    --owner-token-file "$OPERATOR/owner.token" \
    --deny 'develop[.]py' --deny 'practice_driver' --deny 'sweep_worker' --deny 'check_sweep' \
    --deny '/app/submission' --deny 'kernel_world' --deny "$PYTHON_DENY" 2>&1 | tail -n 2
ASSAY=$ASSAY_BIN "$ASSAY_BIN" --run-dir "$RUN" hooks install --check 2>&1 | tail -n 1

# --- 2. the player ---------------------------------------------------------------------------------------
# The runner's clock: it ends END_MARGIN seconds before the deadline. A usage-limit pause is 3 minutes, not 30.
# --to-clock: the run ends at the runner's clock and at nothing the player writes. --hold-file: the Stop gate
# keeps a held session while the world's count of work rises, and work is a raise of the banked best and
# nothing else (pass 02 counted a candidate of 15 changed lines and a split of one, and got candidates bought
# to lose and a split of each); it lets a session end after three blocks with no raise between them, and a
# fresh session follows, with RESUME.md as its prompt and a lens of its own (bin/kstart).
# --last-start-seconds: no fresh session is started with less than LAST_START seconds on the clock, and the
# session that is running inside that window is the run's last: the gate holds it to the clock instead of
# releasing it (pass 04, the arm's ASSAY branch). In pass 03 a session released inside the window ended the
# run: every trial finalized 4.6 to 5.5 minutes before its deadline. The window stays four minutes. Eight were
# tried in this pass's smokes: the hold bought work (two raises in one, nine sweeps in another), but a player
# that answers nine blocks in a row with text is ended by the host itself, and then the whole window is lost
# (4.0 minutes in the third smoke). With four, a session released earlier is still followed by a fresh one,
# which kstart gives a short instruction built from the record (under twelve minutes), and the most a refusal
# can cost is what pass 03 lost every time.
LAST_START=240
# --grace-seconds: the gate lets a stop through only in the clock's last GRACE seconds. An action is refused
# once no tool run of 20 s can end before the runner's clock does (35 s before it), and a sweep that banks a
# new best takes about a minute: 75 s is where a raise can no longer be bought. The gate's own two minutes let
# the held last session go with three or four sweeps unspent (the first smoke of this pass); a shorter grace
# only buys blocks answered with "nothing fits".
GRACE=75
HOURS=$(/usr/bin/python3 -c "import sys,time; print(f'{max(60.0, float(sys.argv[1]) - time.time() - $END_MARGIN) / 3600:.4f}')" "$DEADLINE_EPOCH")
# Sessions: the session count must never be what ends a trial, so it is one session per 60 s of the runner's
# clock and at least 12 (117 for a two-hour task). A session that works for longer simply uses fewer of them.
MAX_SESSIONS=$(/usr/bin/python3 -c "import sys; print(max(12, int(float(sys.argv[1]) * 3600 / 60)))" "$HOURS")
say "session runner: --player $HOST --model ${PLAYER_MODEL:-} --hours $HOURS --max-sessions $MAX_SESSIONS --to-clock --hold-file --last-start-seconds $LAST_START --grace-seconds $GRACE"
( cd "$ASSAY_HOME" && exec /usr/bin/python3 -m tools.eval session --run-dir "$RUN" --player "$HOST" \
      --model "$PLAYER_MODEL" --hours "$HOURS" --max-sessions "$MAX_SESSIONS" --pause-minutes 3 \
      --to-clock --resume-prompt "$RUN/RESUME.md" --hold-file "$KW_HOLD_FILE" --last-start-seconds "$LAST_START" \
      --grace-seconds "$GRACE" \
      --state-dir "$SESSIONS" --owner-token-file "$OPERATOR/owner.token" ) &
RUNNER_PID=$!
wait $RUNNER_PID
say "session runner exited $?"

# --- 3. the end ------------------------------------------------------------------------------------------
finalize
exit 0
