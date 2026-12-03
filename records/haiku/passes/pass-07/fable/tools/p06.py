"""p06.py TRIAL_DIR: counts behind the pass-06 predictions (readings, gate, large candidates, cuts, late sessions)."""
import csv, json, re, sys, statistics
from pathlib import Path
from datetime import datetime
from collections import Counter
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"; run = t / "run"
res = json.load(open(trial / "result.json")); start = res["start"]
ts = lambda s: datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
mn = lambda s: round((ts(s) - start) / 60, 1)
ev = [json.loads(l) for l in open(run / ".assay/events.jsonl")]
rows = list(csv.DictReader(open(run / "runs.tsv"), delimiter="\t"))
F = lambda x: float(x) if x not in ("", None) else None
print("==", trial.parent.name, trial.name, "graded", res["raw"], "valid", res["valid"])
# readings
L = json.load(open(t / "sessions/lenses.json")) if (t / "sessions/lenses.json").exists() else []
print(" readings handed:", len(L), [(l["name"][:12], l["session"], round((l["at"] - start) / 60, 1), l["round"]) for l in L])
# large candidates
cand = [r for r in rows if r["action"] == "MEASURE" and r["cases"] == "all" and r["rank"] in ("best", "tie", "slower", "unconfirmed")]
def nov(r):
    try: return int(r["novel"])
    except Exception: return None
big = [r for r in cand if (nov(r) or 0) >= 15 and F(r["min"]) > 45]
print(" candidates:", len(cand), "| >=15 lines after min 45:", len(big), [(r["exp"], r["min"], r["rank"], r["gain"], r["novel"]) for r in big])
small_after60 = [r for r in cand if (nov(r) is not None and nov(r) <= 3) and F(r["min"]) > 60]
allafter60 = [r for r in cand if F(r["min"]) > 60]
print(" after min 60: candidates", len(allafter60), "of <=3 lines", len(small_after60), "raises", sum(1 for r in allafter60 if r["rank"] == "best"),
      "ms gained", round(sum(F(r["gain"]) for r in allafter60 if r["rank"] == "best"), 2))
# best over the clock
best = None; marks = {15: None, 30: None, 45: None, 60: None, 90: None, 999: None}
for r in rows:
    if r["banked"] == "True" and r["ms"]:
        for m in marks:
            if F(r["min"]) <= m: marks[m] = r["ms"] if True else None
bests = [(F(r["min"]), F(r["ms"])) for r in rows if r["banked"] == "True" and r["ms"]]
def at(m):
    v = [b for a, b in bests if a <= m]
    return v[-1] if v else None
print(" best at 15/30/45/60/90/end:", [at(m) for m in (15, 30, 45, 60, 90, 999)])
# cuts
cuts = [r for r in rows if r["action"] == "MEASURE" and r["cases"] == "all" and r["status"] == "failed" and r["raw_ms"]]
pc = 0
byid = {e.get("id"): e for e in ev}
cutpred = []
for e in ev:
    o = e.get("observation") or {}
    last = o.get("last") or {}
    if e.get("action") == "MEASURE" and last.get("cut_ms") is not None:
        p = e.get("predict") or ""
        m = re.search(r"cut\s*=\s*([-\d.]+)\s*(?:±|\+-)\s*([\d.]+)", p)
        cutpred.append((e["id"], mn(e["timestamp"]), last.get("cut_ms"), (float(m.group(1)), float(m.group(2))) if m else None))
held = [c for c in cutpred if c[3] and abs(c[2] - c[3][0]) <= c[3][1]]
print(" timed wrong files with a cut:", len(cutpred), "predicted with a number:", sum(1 for c in cutpred if c[3]), "held:", len(held), "| first at min", cutpred[0][1] if cutpred else None)
print("   cuts:", [(c[0], c[1], round(c[2], 2), c[3]) for c in cutpred][:40])
failed = [r for r in rows if r["status"] in ("failed", "source_rejected")]
print(" failed/rejected actions:", len(failed), "of", len(rows), "| failed with no time (build or check failure before timing):", sum(1 for r in failed if not r["raw_ms"]))
# predictions of gain
sg = [];
for e in ev:
    p = e.get("predict") or ""
    m = re.search(r"gain\s*=\s*([-\d.]+)\s*(?:±|\+-)\s*([\d.]+)", p)
    last = (e.get("observation") or {}).get("last") or {}
    if m and last.get("gain") is not None and last.get("rank") in ("best", "tie", "slower"):
        v, tol = float(m.group(1)), float(m.group(2)); g = last["gain"]
        sg.append((e["id"], v, tol, g, last.get("rank")))
signed = [s for s in sg if abs(s[1]) > s[2]]
print(" gain predictions:", len(sg), "| band excludes zero:", len(signed), "held:", sum(1 for s in signed if abs(s[3] - s[1]) <= s[2]),
      "| raises predicted at <= 0:", [(s[0], s[1], s[3]) for s in sg if s[4] == "best" and s[1] <= 0])
# raises vs band
rs = [r for r in rows if r["rank"] == "best" and r["gain"] and r["band"]]
print(" raises:", len(rs), "under twice their band:", sum(1 for r in rs if F(r["gain"]) < 2 * F(r["band"])))
# gate
g = [json.loads(l) for l in open(t / "sessions/stop_gate.log.jsonl")]
blocks = [d for d in g if not d["allow"]]
c = Counter(); menu_counts = []
for d in blocks:
    w = d.get("why", "")
    m = re.search(r"`kmenu` lists (\d+) name", w)
    if m: menu_counts.append(int(m.group(1)))
    for key, pat in (("kmenu", "kmenu"), ("cuts", "taken out"), ("ties", "tied|ties"), ("first build", "first build"), ("small", "three\s+lines or fewer|3 lines or fewer"), ("price", "PRICE ROSE|dearer")):
        if re.search(pat, w): c[key] += 1
print(" gate blocks:", len(blocks), dict(c), "| kmenu counts in notes:", menu_counts)
# blocks: text only (no paid action before next stop in same session)
txt = 0; lastwin = 0; by_s = Counter()
for i, d in enumerate(blocks):
    nxt = next((x for x in g[g.index(d) + 1:] if x["session_id"] == d["session_id"]), None)
    late = mn(d["at"]) > (res["end"] - start) / 60 - 6
    if nxt is not None and nxt["paid"] == d["paid"]:
        if late: lastwin += 1
        else: txt += 1
out = [d for d in blocks if mn(d["at"]) <= (res["end"] - start) / 60 - 6]
print(" blocks outside the last 6 min:", len(out), "answered with no paid action:", txt, "| in the last 6 min text-only:", lastwin)
# raise within three paid actions after a block
rb = []
paid_at = {e["id"]: e for e in ev}
for d in blocks:
    for k in range(1, 4):
        e = paid_at.get(d["paid"] + k)
        if e and ((e.get("observation") or {}).get("last") or {}).get("rank") == "best" and ((e.get("observation") or {}).get("last") or {}).get("is_best"):
            rb.append((d["paid"], e["id"], ((e.get("observation") or {}).get("last") or {}).get("gain")))
print(" raises within 3 paid actions of a block:", sorted(set(rb)))
# sessions
S = json.load(open(t / "sessions/sessions.json"))
st = [(s["session"], mn(s["started"]), mn(s["ended"])) for s in S]
endm = (res["end"] - start) / 60
print(" sessions:", len(st), "| starting in the last 20 min:", sum(1 for s in st if s[1] > endm - 20), "| median length after the first:", round(statistics.median([b - a for _, a, b in st[1:]]), 1) if len(st) > 1 else None)
# status lines: SMALL CHANGES count; tie note
sm = sum(1 for e in ev if "SMALL CHANGES" in json.dumps(e.get("observation") or {}))
tn = [(e["id"]) for e in ev if "not these lines" in json.dumps((e.get("observation") or {}).get("last") or {})]
print(" events whose observation holds SMALL CHANGES:", sm, "| tie notes ('not these lines'):", tn)
act = run / ".assay/activity.jsonl"
if act.exists():
    a = [json.loads(l) for l in open(act)]
    print(" activity rows", len(a), "refusals", sum(1 for x in a if "refus" in json.dumps(x).lower() or "deny" in json.dumps(x).lower()))
