# One place for every setting of the loop. Sourced by ./rsi (Mac) and by pod/*.sh (pod).

BENCH_COMMIT=a426885
TASKS="gpu-kernels/kernel-causal-attention gpu-kernels/kernel-masked-attention"
TRIALS=2

ASSAY_REPO=https://github.com/arjmandi/assay
ASSAY_BASE_TAG=v1.5.1

# Arms. Each arm is one player and its own RSI loop: its own Fable, its own pack, its own ASSAY branch,
# its own control trials. Arms share nothing but the pod and the sign-ins.
ARMS="haiku sol"
HAIKU_HOST=claude
HAIKU_MODEL=claude-haiku-5-5
HAIKU_EFFORT=medium
SOL_HOST=codex
SOL_MODEL=gpt-6.2-sol
SOL_EFFORT=high

# Fable writes each arm's pack (pass 00) and analyzes and improves it (pass 01 onward).
FABLE_MODEL=claude-fable-5-2
FABLE_EFFORT=high
FABLE_HOURS=4

# Pod layout. Everything lives on the container disk under /srv: RunPod's /workspace volume ignores
# chmod and chown, so it cannot keep arms apart or hide the tests. The container disk is lost if the pod
# stops or restarts, so ./rsi backup copies the records to the Mac. Keep nothing on /workspace.
POD_BASE=/srv
POD_ROOT=$POD_BASE/rsi
POD_PRIVATE=$POD_BASE/.private
TRIAL_LOCK=$POD_BASE/rsi-trial.lock
REVIEW_DIR=$POD_BASE/rsi-review        # root only: a person's APPROVED and GATE-OVERRIDE per pass (audit.py reads it too)   # one trial (or smoke) at a time: tasks use fixed paths (/app, /opt/runtime)

arm_host()   { local v=${1^^}_HOST;   echo "${!v}"; }
arm_model()  { local v=${1^^}_MODEL;  echo "${!v}"; }
arm_effort() { local v=${1^^}_EFFORT; echo "${!v}"; }
arm_dir()    { echo "$POD_ROOT/arms/$1"; }
# Where a trial's grader output lives (root only): grader_dir <arm> <trial dir under the arm>.
grader_dir() { echo "$REVIEW_DIR/$1/grader/${2#"$(arm_dir "$1")"/}"; }
