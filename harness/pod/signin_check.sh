#!/bin/bash
# One tiny call per arm's player, run exactly as a trial runs it (user `agent`, env -i, the stored sign-in,
# no API key), to prove before any trial: the model id exists, the effort flag is accepted, and the call is
# billed to the subscription sign-in (Claude reports apiKeySource "none"; Codex reports a ChatGPT login).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
T=$(mktemp -d); chown agent:agent "$T"
BASE=(HOME=$T USER=agent PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 DISABLE_AUTOUPDATER=1)
for arm in $ARMS; do
  host=$(arm_host "$arm") model=$(arm_model "$arm") effort=$(arm_effort "$arm")
  echo "== $arm: $host $model effort=$effort"
  if [ "$host" = claude ]; then
    setpriv --reuid=agent --regid=agent --init-groups env -i "${BASE[@]}" \
      bash "$HERE/tokenexec" claude -p "Reply with the word ok." --model "$model" --effort "$effort" --output-format stream-json --verbose 3<"$POD_PRIVATE/claude_oauth_token" </dev/null \
      | jq -c 'if .type=="system" and .subtype=="init" then {model, apiKeySource} elif .type=="result" then {result, is_error, subtype} else empty end'
  else
    install -d -m 700 -o agent -g agent "$T/.codex"
    install -m 600 -o agent -g agent "$POD_PRIVATE/codex-home/auth.json" "$T/.codex/auth.json"
    setpriv --reuid=agent --regid=agent --init-groups env -i "${BASE[@]}" codex login status
    jq -r '"auth_mode: \(.auth_mode // "unknown")"' "$T/.codex/auth.json"
    (cd "$T" && setpriv --reuid=agent --regid=agent --init-groups env -i "${BASE[@]}" \
      codex exec --json --skip-git-repo-check -m "$model" -c "model_reasoning_effort=$effort" "Reply with the word ok." </dev/null) \
      | jq -c 'select(.type=="item.completed" or .type=="turn.completed" or .type=="error")'
    find "$T/.codex/sessions" -name '*.jsonl' -exec jq -c 'select(.type=="turn_context") | .payload | {model, effort}' {} \; 2>/dev/null | sort -u
  fi
done
echo "== fable: claude $FABLE_MODEL effort=$FABLE_EFFORT"
setpriv --reuid=agent --regid=agent --init-groups env -i "${BASE[@]}" \
  bash "$HERE/tokenexec" claude -p "Reply with the word ok." --model "$FABLE_MODEL" --effort "$FABLE_EFFORT" --output-format stream-json --verbose 3<"$POD_PRIVATE/claude_oauth_token" \
  | jq -c 'if .type=="system" and .subtype=="init" then {model, apiKeySource} elif .type=="result" then {result, is_error, subtype} else empty end'
rm -rf "$T"
