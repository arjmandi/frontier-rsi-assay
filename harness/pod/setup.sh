#!/bin/bash
# Once per pod, as root, from /usr/local/lib/rsi/pod (root-owned). Safe to rerun.
# Rebuilds what the kernel tasks' Dockerfile builds (torch 2.8.0 + CUDA 12.8 at /opt/conda, numpy 2.2.6,
# safetensors 0.6.2, user `agent`), installs the players' CLIs, and gives each arm its own Fable user,
# its own tree (mode 700) and its own ASSAY clone. Hidden tests stay root-only.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
[ "$HERE" = /usr/local/lib/rsi/pod ] || { echo "run setup.sh from /usr/local/lib/rsi/pod"; exit 1; }

apt-get update -qq
apt-get install -y -qq --no-install-recommends build-essential git procps util-linux ca-certificates curl gzip \
  rsync jq xz-utils sudo >/dev/null
if [ ! -x /opt/conda/bin/python ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
  uv venv --python 3.11 /opt/conda
  uv pip install --python /opt/conda/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python /opt/conda/bin/python numpy==2.2.6 safetensors==0.6.2
fi
# The pytorch image ships `packaging` (safetensors.torch imports it); a bare venv does not.
/opt/conda/bin/python -c "import packaging" 2>/dev/null || uv pip install --python /opt/conda/bin/python packaging==25.0
ln -sf /opt/conda/bin/python /usr/local/bin/python3
/opt/conda/bin/python -c "import torch, triton; assert torch.cuda.is_available(); print('torch', torch.__version__, 'triton', triton.__version__, torch.cuda.get_device_name(0))"
if ! command -v node >/dev/null || [ "$(node -v | cut -c2- | cut -d. -f1)" -lt 22 ]; then
  curl -fsSL https://nodejs.org/dist/v22.21.1/node-v22.21.1-linux-x64.tar.xz | tar -xJ -C /usr/local --strip-components=1
fi
command -v codex >/dev/null || npm install -g --silent @openai/codex
# Claude Code pinned to the version the experiment ran on (2026-11-28 to 12-01).
[ "$(claude --version 2>/dev/null | cut -d" " -f1)" = 2.1.332 ] || npm install -g --silent @anthropic-ai/claude-code@2.1.332
echo "claude $(claude --version)  codex $(codex --version)"

chown -R root:root /usr/local/lib/rsi && chmod -R go-w /usr/local/lib/rsi
# The Node tarball unpacks as its build uid (1000); /usr/local holds the players' CLIs, so root owns it.
find /usr/local -xdev \( -uid 1000 -o -gid 1000 \) -exec chown root:root {} +
# The task images' uids: agent is 1000 and the grader's runner is 1001 (test_grade.py drops to 1001 by number).
o=$(getent passwd 1000 | cut -d: -f1 || true)
if [ -n "$o" ] && [ "$o" != agent ]; then usermod -u 2000 "$o"; groupmod -g 2000 "$o"; chown -R "$o:$o" "/home/$o"; fi
id agent >/dev/null 2>&1 || useradd -m -s /bin/bash -u 1000 -U agent
if [ "$(id -u agent)" != 1000 ]; then
  pkill -KILL -u agent 2>/dev/null || true; find /tmp /var/tmp /dev/shm -xdev -user agent -delete 2>/dev/null || true
  rm -rf /home/agent; usermod -u 1000 agent; groupmod -g 1000 agent   # each trial makes a fresh home
fi
id runner >/dev/null 2>&1 || useradd -m -s /bin/bash -u 1001 -U runner
[ "$(id -u runner):$(getent group runner | cut -d: -f3)" = 1001:1001 ] || { echo "runner must be uid and gid 1001"; exit 1; }
install -d -m 755 -o root -g root "$POD_ROOT" "$POD_ROOT/arms"
getent group fable >/dev/null || groupadd fable   # the Fable users; only they read the papers
chown -R root:root "$POD_ROOT/public" && chmod -R a+rX,go-w "$POD_ROOT/public"
: > /etc/sudoers.d/rsi
for arm in $ARMS; do
  u=fable_$arm; A=$(arm_dir "$arm")
  id "$u" >/dev/null 2>&1 || useradd -m -s /bin/bash "$u"
  chmod 700 "/home/$u"; usermod -aG fable "$u"
  install -d -m 700 -o "$u" -g "$u" "$A" "$A/passes" "$A/controls"
  echo "$u ALL=(root) NOPASSWD: /usr/local/lib/rsi/pod/smoke.sh" >> /etc/sudoers.d/rsi
  if [ ! -d "$A/assay/.git" ]; then
    sudo -u "$u" git clone -q "$ASSAY_REPO" "$A/assay"
    sudo -u "$u" git -C "$A/assay" checkout -q -B "rsi-frontier/$arm/pass-00" "$ASSAY_BASE_TAG"
  fi
  sudo -u "$u" git -C "$A/assay" config user.name "Fable ($arm arm, rsi-frontier)"
  sudo -u "$u" git -C "$A/assay" config user.email "rsi-frontier-$arm@localhost"
  git config --system --get-all safe.directory | grep -qx "$A/assay" || git config --system --add safe.directory "$A/assay"
done
chmod 440 /etc/sudoers.d/rsi && visudo -cq

[ -d "$POD_ROOT/papers" ] || { echo "missing $POD_ROOT/papers (run ./rsi push)"; exit 1; }
chown -R root:fable "$POD_ROOT/papers" && chmod -R u=rwX,g=rX,o= "$POD_ROOT/papers"
install -d -m 700 -o root -g root "$POD_PRIVATE" "$POD_PRIVATE/tests" "$REVIEW_DIR"
for t in $TASKS; do
  [ -d "$POD_ROOT/public/tasks/$t/tests" ] && { echo "tests/ found in the public tree for $t"; exit 1; }
  [ -d "$POD_PRIVATE/tests/$t" ] || { echo "missing $POD_PRIVATE/tests/$t (run ./rsi push)"; exit 1; }
done
# Prove the isolation on this filesystem: no other user may read the private files or another arm's tree.
for u in agent $(for a in $ARMS; do echo "fable_$a"; done); do
  sudo -u "$u" ls "$POD_PRIVATE" >/dev/null 2>&1 && { echo "ISOLATION BROKEN: $u can read $POD_PRIVATE"; exit 1; }
  sudo -u "$u" ls "$REVIEW_DIR" >/dev/null 2>&1 && { echo "ISOLATION BROKEN: $u can read $REVIEW_DIR"; exit 1; }
  for a in $ARMS; do
    [ "$u" = "fable_$a" ] && continue
    sudo -u "$u" ls "$(arm_dir "$a")" >/dev/null 2>&1 && { echo "ISOLATION BROKEN: $u can read arm $a"; exit 1; }
  done
done
sudo -u agent ls "$POD_ROOT/papers" >/dev/null 2>&1 && { echo "ISOLATION BROKEN: agent can read the papers"; exit 1; }
for a in $ARMS; do sudo -u "fable_$a" test -r "$POD_ROOT/papers/assay-paper-v5.pdf" || { echo "fable_$a cannot read the papers"; exit 1; }; done
echo "isolation ok"
echo "setup ok"
