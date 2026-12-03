"""digest.py TRIAL_DIR OUT_DIR: one readable text file per session of a trial, from the Claude Code transcripts.
Each line is stamped with minutes since the trial's start. Tool results are cut (head and tail kept)."""
import json, sys
from pathlib import Path
from datetime import datetime

trial, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
start = json.load(open(trial / "result.json"))["start"]
ledger = json.load(open(trial / "app-runs/assay-trial/sessions/sessions.json"))
by_id = {((s.get("report") or {}).get("session_id")): s["session"] for s in ledger}
CUT = int(sys.argv[3]) if len(sys.argv) > 3 else 1800

def cut(text, n=CUT):
    text = text if isinstance(text, str) else json.dumps(text)
    if len(text) <= n:
        return text
    return text[: n * 2 // 3] + f"\n   ...[{len(text) - n} chars cut]...\n" + text[-n // 3:]

def stamp(ts):
    try:
        return f"[{(datetime.fromisoformat(ts.replace('Z', '+00:00')).timestamp() - start) / 60:6.1f}m]"
    except Exception:
        return "[   ?  ]"

files = sorted(trial.glob("claude-projects/*/*.jsonl"), key=lambda p: p.stat().st_size)
index = []
for path in files:
    rows = [json.loads(line) for line in open(path)]
    first = next((r.get("timestamp") for r in rows if r.get("timestamp")), None)
    number = by_id.get(path.stem)
    index.append((first or "", number, path, rows))
index.sort(key=lambda item: item[0])
unknown = 0
for position, (first, number, path, rows) in enumerate(index, 1):
    label = f"s{number:02d}" if number else f"s{position:02d}x"
    lines = [f"# session {label} | transcript {path.name} | first record {stamp(first)}"]
    n = 0
    for r in rows:
        kind = r.get("type")
        if kind not in ("assistant", "user", "system"):
            continue
        n += 1
        t = stamp(r.get("timestamp", ""))
        message = r.get("message") or {}
        content = message.get("content")
        if kind == "system":
            text = r.get("content") or r.get("subtype") or ""
            lines.append(f"{t} L{n} SYSTEM {cut(str(text), 1500)}")
            continue
        if isinstance(content, str):
            lines.append(f"{t} L{n} {kind.upper()} TEXT: {cut(content, 4000)}")
            continue
        for block in content or []:
            b = block.get("type")
            if b == "text":
                lines.append(f"{t} L{n} {kind.upper()} TEXT: {cut(block.get('text', ''), 6000)}")
            elif b == "thinking":
                th = block.get("thinking") or ""
                if th:
                    lines.append(f"{t} L{n} THINKING: {cut(th, 3000)}")
            elif b == "tool_use":
                inp = block.get("input") or {}
                name = block.get("name")
                if name == "Bash":
                    lines.append(f"{t} L{n} TOOL Bash: {cut(inp.get('command', ''), 2500)}")
                elif name in ("Write",):
                    body = inp.get("content", "")
                    lines.append(f"{t} L{n} TOOL Write {inp.get('file_path')} ({len(body.splitlines())} lines): {cut(body, 700)}")
                elif name in ("Edit",):
                    lines.append(f"{t} L{n} TOOL Edit {inp.get('file_path')}\n   OLD: {cut(inp.get('old_string', ''), 500)}\n   NEW: {cut(inp.get('new_string', ''), 900)}")
                else:
                    lines.append(f"{t} L{n} TOOL {name}: {cut(json.dumps(inp), 400)}")
            elif b == "tool_result":
                c = block.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                lines.append(f"{t} L{n} RESULT{' (error)' if block.get('is_error') else ''}: {cut(c or '')}")
    (out / f"{label}.txt").write_text("\n".join(lines) + "\n")
    print(label, path.name, len(lines), "lines", sum(len(x) for x in lines), "chars")
