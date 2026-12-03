"""p03b.py TRIAL_DIR: probes after a session's first block; whether each later session ran kstart first; small follow-ups after a large raise."""
import json, sys, csv
from pathlib import Path
from datetime import datetime
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"; run = t / "run"
start = json.load(open(trial / "result.json"))["start"]
def ts(s): return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
led = json.load(open(t / "sessions/sessions.json"))
gl = [json.loads(l) for l in open(t / "sessions/stop_gate.log.jsonl")]
rows = list(csv.DictReader(open(run / "runs.tsv"), delimiter="\t"))
first_block = {}
for g in gl:
    if not g["allow"]: first_block.setdefault(g["session_id"], (ts(g["at"]) - start) / 60)
after = before = 0; cuts_after = 0
for s in led:
    sid = (s.get("report") or {}).get("session_id"); a, b = (ts(s["started"]) - start) / 60, (ts(s["ended"]) - start) / 60
    fb = first_block.get(sid, b)
    for r in rows:
        m = float(r["min"])
        if r["action"] == "PROBE" and a <= m <= b:
            if m >= fb: after += 1
            else: before += 1
        if r.get("raw_ms") and a <= m <= b and m >= fb: cuts_after += 1
kfirst = 0; later = 0
for path in trial.glob("claude-projects/*/*.jsonl"):
    first_cmd = None; sid = path.stem
    sess = next((s for s in led if (s.get("report") or {}).get("session_id") == sid), None)
    if not sess or sess["session"] == 1: continue
    later += 1
    for line in open(path):
        d = json.loads(line)
        if d.get("type") == "assistant":
            for blk in (d.get("message") or {}).get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "tool_use" and blk.get("name") == "Bash":
                    first_cmd = blk["input"].get("command", ""); break
        if first_cmd is not None: break
    kfirst += 1 if first_cmd and "kstart" in first_cmd else 0
# after each raise from a change of 15+ lines (edit), a candidate of <=3 novel lines within ten paid actions
big = [i for i, r in enumerate(rows) if r["rank"] == "best" and int(r["edit"] or 0) >= 15]
follow = sum(1 for i in big if any(r["rank"] and not r["same_as"] and int(r["novel"] or 99) <= 3 for r in rows[i + 1:i + 11]))
dl = start + 7200
print(f"== {trial.parent.name} {trial.name}: probes before a session's first block {before}, after {after}; cuts after a block {cuts_after}; "
      f"later sessions with kstart as first command {kfirst} of {later}; raises of 15+ lines {len(big)}, followed by a <=3-line candidate within ten actions {follow}; "
      f"finalized {dl - json.load(open(t / 'final.json'))['at']:.0f} s before the deadline")
