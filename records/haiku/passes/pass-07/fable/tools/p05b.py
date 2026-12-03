"""p05b.py TRIAL_DIR: floor, range readings, menu counts, open items in gate notes, lenses (pass-05 predictions)."""
import csv, json, re, sys
from pathlib import Path
from datetime import datetime
from collections import Counter
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"; run = t / "run"
res = json.load(open(trial / "result.json")); start = res["start"]
ts = lambda s: datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
mn = lambda s: round((ts(s) - start) / 60, 1)
ev = [json.loads(l) for l in open(run / ".assay/events.jsonl")]
rows = list(csv.DictReader(open(run / "runs.tsv"), delimiter="\t"))
print("==", trial.parent.name, trial.name)
# floor
first = None
for e in ev:
    tr = (e.get("observation") or {}).get("trail") or {}
    if isinstance(tr, str): tr = json.loads(tr)
    if tr.get("floor") and first is None:
        first = (e["id"], mn(e["timestamp"]), tr["floor"])
fails = [(r["exp"], r["min"], r["raw_ms"]) for r in rows if r["cases"] == "all" and r["raw_ms"]]
print(" timed wrong files (cuts):", len(fails), "first", fails[:3], "| smallest raw:", min(fails, key=lambda x: float(x[2])) if fails else None)
print(" first trail.floor at event", first)
# range readings
for e in ev:
    o = e.get("observation") or {}
    if e.get("action") == "PROFILE" and (e.get("data") or {}).get("by") == "range":
        r = o.get("range") or {}
        if isinstance(r, str): r = json.loads(r)
        print(f"  by=range e{e['id']} min {mn(e['timestamp']) if e.get('timestamp') else '?'} low {r.get('low')} high {r.get('high')} lines {str(r.get('lines'))[:400]}")
# keys of an event
e = ev[-1]
print(" event keys", list(e.keys()))
tr = (e.get("observation") or {}).get("trail") or {}
if isinstance(tr, str): tr = json.loads(tr)
print(" final trail:", json.dumps(tr)[:1500])
# lenses
try:
    print(" lenses:", json.load(open(t / "sessions/lenses.json")))
except Exception as x:
    print(" lenses: ?", x)
# gate notes: which items named
g = [json.loads(l) for l in open(t / "sessions/stop_gate.log.jsonl")]
c = Counter()
for d in g:
    w = d.get("why", "")
    for key, pat in (("kmenu", "kmenu"), ("range", "by=range|slow path|range panel"), ("floor", "floor"), ("ties", "tie"), ("first build", "first build"), ("kstart next", "kstart next"), ("price", "price of a sweep rose|dearer")):
        if re.search(pat, w): c[key] += 1
print(" gate msgs", len(g), "blocks", sum(1 for d in g if not d["allow"]), dict(c))
