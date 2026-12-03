"""acct.py TRIAL_DIR: where the clock went, the ranks, the constructions, the gate. From runs.tsv, the journal, the gate log."""
import csv, json, sys, collections, statistics as st
from pathlib import Path
from datetime import datetime
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"
res = json.load(open(trial / "result.json")); start = res["start"]
rows = list(csv.DictReader(open(t / "run/runs.tsv"), delimiter="\t"))
def f(x):
    try: return float(x)
    except Exception: return None
print("==", trial.parent.name, trial.name, "graded", round(res["raw"], 2), "pct", round(100 * res["pct_of_best"], 1))
# 1. seconds by action
sec = collections.Counter(); n = collections.Counter()
for r in rows:
    key = r["action"] + ("/all" if r["action"] == "MEASURE" and r["cases"].startswith("all") else "/part" if r["action"] == "MEASURE" else "")
    if r["action"] == "MEASURE" and r["rank"] in ("best", "first"): key = "MEASURE/banked"
    sec[key] += f(r["seconds"]) or 0; n[key] += 1
tot = sum(sec.values())
print(" tool minutes by action:", {k: (n[k], round(v / 60, 1)) for k, v in sorted(sec.items())}, "total", round(tot / 60, 1), "of", round(res["agent_seconds"] / 60, 1))
# by half
for lo, hi in ((0, 30), (30, 60), (60, 90), (90, 120)):
    sub = [r for r in rows if lo <= (f(r["min"]) or 0) < hi]
    c = collections.Counter(r["action"] for r in sub)
    ranks = collections.Counter(r["rank"] for r in sub if r["rank"])
    large = sum(1 for r in sub if r["rank"] in ("tie", "slower", "best", "unconfirmed") and not r["same_as"] and (f(r["novel"]) or 0) >= 15)
    tiny = sum(1 for r in sub if r["rank"] in ("tie", "slower", "best", "unconfirmed") and not r["same_as"] and (f(r["novel"]) or 0) <= 3)
    print(f"  min {lo:>3}-{hi:<3}: actions {dict(c)} tool-min {sum(f(r['seconds']) or 0 for r in sub)/60:.1f} ranks {dict(ranks)} novel>=15 {large} novel<=3 {tiny}")
# 2. ranks
full = [r for r in rows if r["rank"]]
print(" ranks:", dict(collections.Counter(r["rank"] for r in full)))
ties = [r for r in full if r["rank"] == "tie"]
print(" ties: n", len(ties), "positive gain", sum(1 for r in ties if (f(r["gain"]) or 0) > 0), "re-measured (same_as)", sum(1 for r in ties if r["same_as"]),
      "gains", sorted(f(r["gain"]) for r in ties if f(r["gain"]) is not None))
# 3. constructions
cands = [r for r in full if r["rank"] in ("tie", "slower", "best", "unconfirmed") and not r["same_as"]]
large = [r for r in cands if (f(r["novel"]) or 0) >= 15]
profiled = {r["sha"] for r in rows if r["action"] == "PROFILE" and r["status"] == "passed"}
print(" candidates:", len(cands), "novel>=15:", len(large), "of which best", sum(1 for r in large if r["rank"] == "best"), "slower", sum(1 for r in large if r["rank"] == "slower"), "tie", sum(1 for r in large if r["rank"] == "tie"),
      "| slower+profiled", sum(1 for r in large if r["rank"] == "slower" and r["sha"] in profiled))
print(" novel 4..14:", sum(1 for r in cands if 3 < (f(r["novel"]) or 0) < 15), "best", sum(1 for r in cands if 3 < (f(r["novel"]) or 0) < 15 and r["rank"] == "best"),
      "| novel<=3:", sum(1 for r in cands if (f(r["novel"]) or 0) <= 3), "best", sum(1 for r in cands if (f(r["novel"]) or 0) <= 3 and r["rank"] == "best"))
best_sha = {r["sha"] for r in rows if r["rank"] in ("best", "first")}
prof = [r for r in rows if r["action"] == "PROFILE"]
print(" profiles:", len(prof), "of banked-best files", sum(1 for r in prof if r["sha"] in best_sha), "of others", sum(1 for r in prof if r["sha"] not in best_sha),
      "seconds median", st.median([f(r["seconds"]) for r in prof]) if prof else None, "fields", dict(collections.Counter(r["cases"] for r in prof)))
wins = [r["note"] for r in prof if "(+" in (r["note"] or "")]
print(" profiles of a non-best file that win a group (any +gain):", len(wins), "of", sum(1 for r in prof if "(" in (r["note"] or "")))
# losses by size of large slower
print(" large losers' gains:", sorted(f(r["gain"]) for r in large if r["rank"] == "slower" and f(r["gain"]) is not None))
print(" raises:", [(r["exp"], r["min"], r["ms"], r["gain"], r["novel"]) for r in full if r["rank"] in ("best", "first")])
print(" own timed lists:", sum(1 for r in rows if r["action"] == "MEASURE" and "file:" in r["cases"]), "part sweeps idx:", sum(1 for r in rows if r["action"] == "MEASURE" and "idx:" in r["cases"]),
      "count:", sum(1 for r in rows if r["action"] == "MEASURE" and "count:" in r["cases"]), "checks own list", sum(1 for r in rows if r["action"] == "CHECK" and "file:" in r["cases"]))
print(" status:", dict(collections.Counter((r["action"], r["status"]) for r in rows if r["status"] != "passed")))
# 4. gate
gl = [json.loads(l) for l in open(t / "sessions/stop_gate.log.jsonl")]
blocks = [g for g in gl if not g["allow"]]; rel = [g for g in gl if g["allow"]]
print(" gate: blocks", len(blocks), "releases", len(rel), dict(collections.Counter(g["why"][:40] for g in rel)))
def mn(s): return (datetime.fromisoformat(s).timestamp() - start) / 60
for lo, hi in ((0, 30), (30, 60), (60, 90), (90, 120)):
    print(f"  min {lo}-{hi}: blocks", sum(1 for g in blocks if lo <= mn(g["at"]) < hi), "releases", sum(1 for g in rel if lo <= mn(g["at"]) < hi))
# blocks followed by paid action
paid_at = [g["paid"] for g in gl]
conv = sum(1 for a, b in zip(blocks, gl[1:]) if False)
seq = gl
followed = 0
for i, g in enumerate(seq):
    if g["allow"]: continue
    nxt = seq[i + 1] if i + 1 < len(seq) else None
    if nxt and nxt["session_id"] == g["session_id"] and nxt["paid"] > g["paid"]: followed += 1
print(" blocks followed by a paid action before the next stop:", followed, "of", len(blocks))
# 5. predictions
ev = [json.loads(l) for l in open(t / "run/.assay/events.jsonl")]
pos = neg = blind = n_c = held_pos = 0
late_lose = late_n = 0
for e in ev:
    if not e.get("counts_action"): continue
    last = (e["observation"].get("data", e["observation"])).get("last") or {}
    if last.get("rank") not in ("tie", "slower", "best", "unconfirmed") or last.get("again"): continue
    n_c += 1
    kinds = []
    for g in e.get("grade") or []:
        ch = str(g.get("channel") or g.get("state") or "")
        if "gain" in ch and isinstance(g.get("value"), (int, float)):
            tol = g.get("tol") or 0
            kinds.append(("win" if g["value"] - tol > 0 else "lose" if g["value"] + tol < 0 else "blind", g.get("ok")))
    k = "win" if any(x == "win" for x, _ in kinds) else "lose" if any(x == "lose" for x, _ in kinds) else "blind"
    pos += k == "win"; neg += k == "lose"; blind += k == "blind"
    held_pos += any(x == "win" and ok for x, ok in kinds)
    m = (datetime.fromisoformat(e["timestamp"]).timestamp() - start) / 60
    if m > 40:
        late_n += 1; late_lose += k != "win"
print(f" predictions on new candidates: n {n_c} win {pos} (held {held_pos}) lose {neg} blind {blind}; after min 40: {late_lose} of {late_n} not a predicted gain")
