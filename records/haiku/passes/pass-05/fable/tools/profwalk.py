"""profwalk.py TRIAL_DIR: every PROFILE of a file that is not the banked best: how long after that file's own sweep,
whether it won a group by more than the spread, and whether a NEW BEST followed within ten paid actions."""
import csv, json, sys, re, statistics as st
from pathlib import Path
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"
rows = list(csv.DictReader(open(t / "run/runs.tsv"), delimiter="\t"))
def f(x):
    try: return float(x)
    except Exception: return None
swept = {}
for i, r in enumerate(rows):
    if r["rank"] and r["sha"] not in swept: swept[r["sha"]] = (i, f(r["min"]), r)
best_sha = set(); out = []; lags = []; old = 0; wins_real = 0; followed = 0; n = 0; before_sweep = 0
for i, r in enumerate(rows):
    if r["rank"] in ("best", "first"): best_sha.add(r["sha"])
    if r["action"] != "PROFILE" or r["status"] != "passed" or "(" not in (r["note"] or ""): continue
    n += 1
    gains = [float(x) for x in re.findall(r"\(([+-]\d+\.\d+)\)", r["note"])]
    s = swept.get(r["sha"])
    lag_a = i - s[0] if s else None
    lag_m = f(r["min"]) - s[1] if s else None
    if s is None or s[0] > i: before_sweep += 1
    else:
        lags.append(lag_m)
        if lag_a > 5: old += 1
    win = max(gains) if gains else 0
    if win > 0.15: wins_real += 1
    nb = any(x["rank"] == "best" for x in rows[i + 1:i + 11])
    followed += nb
    out.append((r["exp"], r["min"], "of exp", s[2]["exp"] if s else "-", "lag", lag_a, "gains", gains, "best<=10" if nb else ""))
print("==", trial.parent.name, trial.name, "profiles beside the best:", n, "| of a file swept more than 5 actions earlier:", old, "| of a file never swept in full:", before_sweep,
      "| won a group by > 0.15 ms:", wins_real, "| NEW BEST within 10 actions:", followed, "| median lag min", round(st.median(lags), 1) if lags else None)
if len(sys.argv) > 2:
    for o in out: print("  ", *o)
