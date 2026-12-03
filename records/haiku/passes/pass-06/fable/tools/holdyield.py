"""holdyield.py TRIAL_DIR: for each session, minutes before its first Stop-gate block and under hold, and the gain
banked in each phase; for each NEW BEST the number of blocks its session had seen before it."""
import json, sys, csv
from pathlib import Path
from datetime import datetime
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"
start = json.load(open(trial / "result.json"))["start"]
def ts(s): return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
ledger = json.load(open(t / "sessions/sessions.json"))
gl = [json.loads(l) for l in open(t / "sessions/stop_gate.log.jsonl")]
rows = list(csv.DictReader(open(t / "run/runs.tsv"), delimiter="\t"))
bests = [(float(r["min"]), float(r["gain"] or 0), r["exp"]) for r in rows if r["rank"] == "best"]
free_gain = hold_gain = free_min = hold_min = 0.0
print("==", trial.parent.name, trial.name)
for s in ledger:
    a, b = (ts(s["started"]) - start) / 60, (ts(s["ended"]) - start) / 60
    sid = (s.get("report") or {}).get("session_id")
    bl = sorted((ts(g["at"]) - start) / 60 for g in gl if g["session_id"] == sid and not g["allow"])
    first = bl[0] if bl else b
    fg = sum(g for m, g, _ in bests if a <= m < first); hg = sum(g for m, g, _ in bests if first <= m <= b)
    if s["session"] > 1 or True:
        free_gain += fg if s["session"] > 1 else 0; hold_gain += hg; free_min += (first - a) if s["session"] > 1 else 0; hold_min += b - first
    det = [(e, round(g, 2), sum(1 for x in bl if x < m)) for m, g, e in bests if a <= m <= b]
    print(f"  s{s['session']:>2} {a:6.1f}-{b:6.1f} first block at {first:6.1f} ({first - a:4.1f} min free, {b - first:4.1f} held, {len(bl)} blocks) gain free {fg:6.2f} held {hg:5.2f} {det if s['session'] > 1 or hg else ''}")
print(f"  later sessions: free {free_min:.1f} min gain {free_gain:.2f}; all sessions under hold {hold_min:.1f} min gain {hold_gain:.2f}")
