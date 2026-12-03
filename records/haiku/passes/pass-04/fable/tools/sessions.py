"""sessions.py TRIAL_DIR: per session, from the raw transcript, the ledger and the journal: start minute, length,
minutes to the first paid action, paid actions, Stop-gate blocks, raises of the banked best, output tokens."""
import json, sys, re
from pathlib import Path
from datetime import datetime
trial = Path(sys.argv[1])
start = json.load(open(trial / "result.json"))["start"]
t = trial / "app-runs/assay-trial"
ledger = json.load(open(t / "sessions/sessions.json"))
events = [json.loads(l) for l in open(t / "run/.assay/events.jsonl")]
def ts(s): return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
paid = [(ts(e["timestamp"]), e) for e in events if e.get("counts_action")]
tot_overhead = 0; tot_idle_tail = 0
print(f"{'s':>3} {'start':>6} {'len':>5} {'first':>5} {'paid':>4} {'blocks':>6} {'raises':>6} {'tail':>5}  first_action / last text")
for s in ledger:
    a, b = ts(s["started"]), ts(s["ended"])
    mine = [(x, e) for x, e in paid if a <= x <= b + 1]
    sid = (s.get("report") or {}).get("session_id")
    blocks = 0; block_times = []
    path = next(iter(trial.glob(f"claude-projects/*/{sid}.jsonl")), None) if sid else None
    if path:
        for line in open(path):
            if "ASSAY stop gate" in line:
                d = json.loads(line)
                if d.get("type") in ("user", "system", "attachment"):
                    blocks += 1; block_times.append(ts(d["timestamp"]) if d.get("timestamp") else None)
    raises = sum(1 for x, e in mine if e.get("level_before") is not None and e["levels_completed"] != e["level_before"])
    first = (mine[0][0] - a) / 60 if mine else None
    tail = (b - mine[-1][0]) / 60 if mine else (b - a) / 60
    if first is not None and s["session"] > 1: tot_overhead += first
    tot_idle_tail += tail
    fa = mine[0][1]["action"] + " " + json.dumps(mine[0][1].get("data"))[:50] if mine else "-"
    print(f"{s['session']:>3} {(a-start)/60:6.1f} {(b-a)/60:5.1f} {('%5.1f' % first) if first is not None else '    -'} {len(mine):>4} {blocks:>6} {raises:>6} {tail:5.1f}  {fa}")
print(f"minutes from session start to first paid action, sessions after the first: {tot_overhead:.1f}; minutes between last paid action and session end, all: {tot_idle_tail:.1f}")
