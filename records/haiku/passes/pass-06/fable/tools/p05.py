"""p05.py TRIAL_DIR: timeline of a pass-05 trial from runs.tsv, sessions.json, stop_gate log."""
import csv, json, sys
from pathlib import Path
from collections import Counter
t = Path(sys.argv[1]); R = t / "app-runs/assay-trial"
res = json.load(open(t / "result.json")); start = res["start"]
rows = list(csv.DictReader(open(R / "run/runs.tsv"), delimiter="\t"))
print("graded", res.get("raw"), {k: res.get(k) for k in ("pct_best", "percent_of_best", "reward", "valid")})
print("actions", len(rows), Counter(r["action"] + ":" + r["cases"] for r in rows).most_common())
print("ranks", Counter(r["rank"] for r in rows).most_common())
print("status", Counter(r["status"] for r in rows).most_common())
best = None
print("-- bankings (exp, min, ms, gain, band, rank, lines, novel, note)")
for r in rows:
    if r["banked"] == "True":
        print("  ", r["exp"], r["min"], r["ms"], r["gain"], r["band"], r["rank"], "lines", r["lines"], "novel", r["novel"], "edit", r["edit"], "sec", r["seconds"], (r["note"] or "")[:100])
# per 20-minute windows
print("-- per 20 min: actions, new candidates measured all, raises, seconds in actions")
for w in range(0, 120, 20):
    rr = [r for r in rows if w <= float(r["min"]) < w + 20]
    print(f"  {w:3d}-{w+20:3d}: n={len(rr):3d} all={sum(1 for r in rr if r['cases']=='all'):3d} raises={sum(1 for r in rr if r['banked']=='True'):2d} sec={sum(float(r['seconds'] or 0) for r in rr):6.0f} failed={sum(1 for r in rr if r['status']!='passed'):3d}")
ses = json.load(open(R / "sessions/sessions.json"))
print("-- sessions")
for s in ses:
    rep = s.get("report") or {}
    print("  ", s.get("session"), {k: s.get(k) for k in s if k not in ("report", "command", "prompt")} if len(str(s)) < 600 else {k: s.get(k) for k in ("started", "ended", "seconds", "exit", "reason", "stop_reason", "blocks") if k in s}, {k: rep.get(k) for k in ("num_turns", "duration_ms", "total_cost_usd", "subtype") if k in rep})
