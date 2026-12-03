"""preds.py TRIAL_DIR: counts for the pass-01 ledger's predictions, from the journal, runs.tsv and activity log."""
import json, sys, re, csv, collections
from pathlib import Path
from datetime import datetime
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"; run = t / "run"
start = json.load(open(trial / "result.json"))["start"]
ev = [json.loads(l) for l in open(run / ".assay/events.jsonl")]
paid = [e for e in ev if e.get("counts_action")]
def ts(s): return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
# predictions on full sweeps of a changed file
full = [e for e in paid if e["action"] == "MEASURE" and (e["observation"]["last"].get("run") or "").startswith("MEASURE all ")
        and e["observation"]["last"].get("ms") is not None and (e["observation"]["last"].get("edit") or 0) > 0]
excl = 0; gainpred = 0; nonum = 0; prev_best = None
bestms = {}
b = None
for e in paid:
    bestms[e["id"]] = b
    bb = e["observation"]["best"]
    if bb.get("tier") == 3: b = bb.get("ms")
for e in full:
    pb = bestms[e["id"]]
    ok_any = False; had = False
    for g in e.get("grade", []):
        if g.get("kind") != "channel_eq" or not isinstance(g.get("value"), (int, float)) or isinstance(g.get("value"), bool): continue
        name = g.get("channel", ""); v = g["value"]; tol = g.get("tol") or 0
        if "gain" in name:
            had = True; gainpred += 1 if not ok_any else 0
            if not (v - tol <= 0 <= v + tol): ok_any = True
        elif pb is not None and abs(v - pb) <= 0.5 * pb:
            had = True
            if not (v - tol <= pb <= v + tol): ok_any = True
    if not had: nonum += 1
    if ok_any: excl += 1
print(f"full sweeps of a changed file: {len(full)}; prediction excludes 'no change': {excl} ({100*excl/max(1,len(full)):.0f}%); no number: {nonum}")
gp = sum(1 for e in full if any('gain' in (g.get('channel') or '') for g in e.get('grade', [])))
print(f"  with a gain outcome: {gp}")
# held/missed among those excluding zero
# states declared
ch = json.load(open(run / ".assay/channels.json")) if (run / ".assay/channels.json").exists() else {}
print("states:", list(ch.keys()) if isinstance(ch, dict) else ch)
rows = list(csv.DictReader(open(run / "runs.tsv"), delimiter="\t"))
prof = [r for r in rows if r["action"] == "PROFILE"]
print("profiles by:", collections.Counter(r["cases"] for r in prof))
own = [r for r in rows if "file:" in r["cases"] or "@" in r["cases"]]
print("own case lists / seeds:", len(own), collections.Counter(r["cases"] for r in own).most_common(8))
print("unconfirmed:", [(r["exp"], r["note"]) for r in rows if r["status"] == "unconfirmed"])
print("max banked nrmse:", max(float(r["nrmse"]) for r in rows if r["banked"] == "True" and r["nrmse"]))
big_late = [(r["exp"], r["edit"], r["status"], r["ms"]) for r, e in zip(rows, paid) if r["edit"] and int(r["edit"]) > 12 and ts(e["timestamp"]) - start > 3600 and r["action"] == "MEASURE" and r["cases"] == "all"]
print("full sweeps of a file >12 lines from the best after 60 min:", len(big_late), big_late[:12])
# activity: refusals
act = [json.loads(l) for l in open(run / ".assay/activity.jsonl")]
kinds = collections.Counter(a.get("kind") for a in act)
print("activity kinds:", dict(kinds))
ref = [a for a in act if a.get("kind") in ("hook_refusal", "refusal", "tool_refused") or a.get("decision") == "deny" or "refus" in json.dumps(a)[:400].lower()]
rc = collections.Counter((a.get("rule") or a.get("reason") or a.get("code") or "?")[:80] for a in ref)
print("refusal-like records:", len(ref)); 
for k, v in rc.most_common(12): print("   ", v, k)
print("RUN_MISSING:", sum(1 for a in act if "RUN_MISSING" in json.dumps(a)))
# modules lines on receipts
mods = collections.Counter()
for p in sorted((run / ".assay/receipts").glob("*")):
    try: txt = p.read_text(errors="replace")
    except Exception: continue
    for line in txt.splitlines():
        if line.startswith("MODULE"):
            m = re.match(r"MODULE (\w+)", line); mods[m.group(1) if m else "?"] += 1
            if "small steps" in line: mods["pace:steps"] += 1
            if "predictions for a changed file" in line: mods["pace:blind"] += 1
            if "no measurement was ever repeated" in line: mods["pace:noise"] += 1
print("module lines on receipts:", dict(mods))
