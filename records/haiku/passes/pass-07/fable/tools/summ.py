import json, sys, csv, collections
from pathlib import Path
from datetime import datetime
root = Path(sys.argv[1])
t = root / "app-runs/assay-trial"
res = json.load(open(root / "result.json"))
start = res["start"]
print("==", root, "raw", res["raw"], "pct", (round(res["pct_of_best"]*100,1) if res["pct_of_best"] else None), "valid", res["valid"])
ss = json.load(open(t / "sessions/sessions.json"))
for s in ss:
    st = datetime.fromisoformat(s["started"]).timestamp()
    print(f"  s{s['session']:>2} start {(st-start)/60:6.1f} min  dur {s['wall_seconds']/60:5.1f}  paid_at_exit {s['paid_at_exit']:>4} decl={str(s.get('declaration'))[:60]!r} out_tok {(s.get('tokens') or {}).get('output')}")
ev = [json.loads(l) for l in open(t / "run/.assay/events.jsonl")]

prev=None
kinds=collections.Counter()
for e in ev:
    if not e.get("counts_action"): continue
    ts=datetime.fromisoformat(e["timestamp"]).timestamp()
    b=(e["observation"].get("best") or {})
    l=e["observation"].get("last") or {}
    if b.get("sha")!=prev and b.get("tier")==3:
        print(f"  BEST at e{e['id']} {(ts-start)/60:6.1f} min: {b.get('ms')} ms exp {b.get('exp')} nrmse {b.get('nrmse')} edit {l.get('edit')}")
        prev=b.get("sha")
last=ev[-1]; ts=datetime.fromisoformat(last["timestamp"]).timestamp()
print(f"  last event e{last['id']} at {(ts-start)/60:.1f} min")

rows = list(csv.DictReader(open(t / "run/runs.tsv"), delimiter="\t"))
c = collections.Counter((r["action"], r["status"]) for r in rows)
print("  ", dict(c))
