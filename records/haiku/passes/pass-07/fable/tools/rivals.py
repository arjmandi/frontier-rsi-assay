"""rivals.py TRIAL_DIR: every candidate of 15+ changed lines that did not raise the best: its loss, the reason given, and
whether any later candidate was built on it (a later swept file nearer to it than to the banked best at that time)."""
import json, sys, csv, difflib
from pathlib import Path
trial = Path(sys.argv[1]); run = trial / "app-runs/assay-trial/run"
rows = list(csv.DictReader(open(run / "runs.tsv"), delimiter="\t"))
ev = {}
for l in open(run / ".assay/events.jsonl"):
    e = json.loads(l)
    if e.get("counts_action"):
        last = (e["observation"].get("data", e["observation"])).get("last") or {}
        if last.get("exp"): ev[str(last["exp"])] = e
def src(exp):
    p = run / "exp" / exp / "candidate.py"
    return [x.strip() for x in p.read_text(errors="replace").splitlines() if x.strip()] if p.exists() else None
def dist(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")
full = [r for r in rows if r["rank"] in ("tie", "slower", "best", "first", "unconfirmed") and not r["same_as"]]
best_at = {}; cur = None
for r in rows:
    best_at[r["exp"]] = cur
    if r["rank"] in ("best", "first"): cur = r["exp"]
print("==", trial.parent.name, trial.name)
for i, r in enumerate(full):
    if r["rank"] in ("best", "first") or int(r["novel"] or 0) < 15: continue
    a = src(r["exp"]); kids = []
    for q in full[i + 1:]:
        b = src(q["exp"]); bb = src(best_at[q["exp"]]) if best_at[q["exp"]] else None
        if a and b and bb and dist(a, b) < dist(bb, b) and dist(a, b) <= 14: kids.append((q["exp"], q["gain"], q["rank"]))
        if len(kids) >= 6: break
    e = ev.get(r["exp"].lstrip("0") or "0") or ev.get(r["exp"]) or {}
    why = (e.get("note") or "")[:230].replace("\n", " ")
    print(f"  exp {r['exp']} min {r['min']:>5} {r['rank']:7} gain {r['gain']:>7} novel {r['novel']:>3} kids {kids} | {why}")
