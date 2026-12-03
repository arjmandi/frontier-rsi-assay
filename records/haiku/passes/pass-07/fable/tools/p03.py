"""p03.py TRIAL_DIR: counts for the pass-03 ledger's predictions."""
import json, sys, csv, re, collections
from pathlib import Path
from datetime import datetime
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"; run = t / "run"
start = json.load(open(trial / "result.json"))["start"]
rows = list(csv.DictReader(open(run / "runs.tsv"), delimiter="\t"))
def f(x):
    try: return float(x)
    except Exception: return None
print("==", trial.parent.name, trial.name)
cuts = [r for r in rows if r.get("raw_ms")]
print(" cuts (raw_ms):", len(cuts), [(r["exp"], r["min"], r["raw_ms"]) for r in cuts][:12])
probes = [r for r in rows if r["action"] == "PROBE"]
print(" probes:", len(probes), "after min 30:", sum(1 for r in probes if f(r["min"]) > 30), "tool min", round(sum(f(r["seconds"]) or 0 for r in probes) / 60, 1))
cands = [r for r in rows if r["rank"] in ("tie", "slower", "best", "unconfirmed") and not r["same_as"]]
late = [r for r in cands if f(r["min"]) > 40]
print(" candidates after min 40:", len(late), "under 15 novel:", sum(1 for r in late if (f(r["novel"]) or 0) < 15), "<=3:", sum(1 for r in late if (f(r["novel"]) or 0) <= 3))
for lo, hi in ((0, 40), (40, 80), (80, 120)):
    sub = [r for r in cands if lo <= f(r["min"]) < hi]
    def y(sel): 
        s = [r for r in sub if sel(f(r["novel"]) or 0)]
        return f"{sum(1 for r in s if r['rank']=='best')}/{len(s)} (+{sum(f(r['gain']) or 0 for r in s if r['rank']=='best'):.2f})"
    print(f"   min {lo}-{hi}: <=3: {y(lambda n: n<=3)}  4-14: {y(lambda n: 3<n<15)}  >=15: {y(lambda n: n>=15)}")
retry = sorted(p.parent.name for p in (run / "exp").glob("*/retry"))
beside = sorted(p.parent.name for p in (run / "exp").glob("*/beside"))
rk = {r["exp"]: r for r in rows}
print(" second looks (retry dirs):", len(retry), "of which ended best:", [e for e in retry if rk.get(e, {}).get("rank") == "best"], "beside:", len(beside))
ties = [r for r in rows if r["rank"] == "tie"]
print(" ties:", len(ties), "tool-min in tie actions:", round(sum(f(r["seconds"]) or 0 for r in ties) / 60, 1), "median s", sorted(f(r["seconds"]) for r in ties)[len(ties)//2] if ties else None)
bests = [r for r in rows if r["rank"] == "best"]
print(" NEW BEST actions:", len(bests), "median s", sorted(f(r["seconds"]) for r in bests)[len(bests)//2], "by range:", sum(1 for r in rows if "range" in (r.get("note") or "") and r["rank"] == "best"))
sl = [r for r in rows if r["rank"] == "slower"]
print(" slower:", len(sl), "median s", sorted(f(r["seconds"]) for r in sl)[len(sl)//2] if sl else None, "| failed MEASUREs:", sum(1 for r in rows if r["action"] == "MEASURE" and r["status"] in ("failed", "source_rejected", "timed_out") and not r.get("raw_ms")), "tool-min", round(sum(f(r["seconds"]) or 0 for r in rows if r["status"] in ("failed","source_rejected","timed_out") and not r.get("raw_ms")) / 60, 1))
notes = (run / ".assay/NOTES.md").read_text(errors="replace")
print(" notes chars:", len(notes))
# module lines on receipts
mod = collections.Counter()
for p in (run / ".assay/receipts").glob("*"):
    try: txt = p.read_text(errors="replace")
    except Exception: continue
    for m in re.finditer(r"MODULE pace[^\n]*?\b(model|unbanked|no_bank)\b", txt): mod[m.group(1)] += 1
print(" receipt module lines:", dict(mod))
# sessions
led = json.load(open(t / "sessions/sessions.json"))
def ts(s): return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
dl = start + 7200 - 150
print(" session starts with <10 min left:", [(s["session"], round((dl - ts(s["started"])) / 60, 1), s["paid_at_exit"]) for s in led if dl - ts(s["started"]) < 600])
last_paid = max(f(r["min"]) for r in rows)
print(" last paid action at min", last_paid, "| last session ended", round((ts(led[-1]["ended"]) - start) / 60, 1), "| usable clock ends 117.5")
# kstart first
act = [json.loads(l) for l in open(run / ".assay/activity.jsonl")]
print(" activity kinds:", dict(collections.Counter(a.get("kind") for a in act)))
