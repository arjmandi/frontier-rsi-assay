"""sess2.py TRIAL_DIR: per later session: did it read best/candidate.py before the notes/status, did it run ktried,
its first new candidate's novelty and rank, the largest novelty it swept, raises, and how it ended."""
import json, sys, csv
from pathlib import Path
from datetime import datetime
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"
start = json.load(open(trial / "result.json"))["start"]
ledger = json.load(open(t / "sessions/sessions.json"))
rows = list(csv.DictReader(open(t / "run/runs.tsv"), delimiter="\t"))
def ts(s): return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
def f(x):
    try: return float(x)
    except Exception: return None
tot = dict(n=0, best_first=0, ktried=0, first_large=0, any_cand=0, lst=0)
for s in ledger:
    a, b = (ts(s["started"]) - start) / 60, (ts(s["ended"]) - start) / 60
    sid = (s.get("report") or {}).get("session_id")
    path = next(iter(trial.glob(f"claude-projects/*/{sid}.jsonl")), None) if sid else None
    order = []; kt = 0; wrote_list = False
    if path:
        for line in open(path):
            try: d = json.loads(line)
            except Exception: continue
            if d.get("type") != "assistant": continue
            for blk in (d.get("message") or {}).get("content") or []:
                if blk.get("type") != "tool_use": continue
                inp = blk.get("input") or {}
                if blk["name"] == "Read":
                    p = inp.get("file_path", "")
                    if p.endswith("best/candidate.py"): order.append("best")
                    elif p.endswith("NOTES.md"): order.append("notes")
                elif blk["name"] == "Bash":
                    c = inp.get("command", "")
                    if "status" in c and "ASSAY" in c: order.append("status")
                    if "ktried" in c: kt += 1
                elif blk["name"] == "Write" and "/work/" in inp.get("file_path", "") and inp.get("file_path", "").endswith(".md"):
                    wrote_list = True
    first = [o for o in order if o in ("best", "status", "notes")]
    best_first = bool(first) and first[0] == "best"
    mine = [r for r in rows if a <= (f(r["min"]) or -1) <= b + 0.05]
    cands = [r for r in mine if r["rank"] in ("tie", "slower", "best", "unconfirmed") and not r["same_as"]]
    fc = cands[0] if cands else None
    print(f"  s{s['session']:>2} {a:6.1f}-{b:6.1f} order {first[:3]} list {int(wrote_list)} ktried {kt:>2} paid {len(mine):>3} cands {len(cands):>2} first novel {fc['novel'] if fc else '-':>4} {fc['rank'] if fc else '-':>6} large {sum(1 for r in cands if (f(r['novel']) or 0) >= 15):>2} best {sum(1 for r in cands if r['rank']=='best')} profiles {sum(1 for r in mine if r['action']=='PROFILE'):>2} checks {sum(1 for r in mine if r['action']=='CHECK'):>2} probes {sum(1 for r in mine if r['action']=='PROBE'):>2}")
    if s["session"] > 1:
        tot["n"] += 1; tot["best_first"] += best_first; tot["ktried"] += kt > 0; tot["lst"] += wrote_list
        tot["any_cand"] += bool(fc); tot["first_large"] += bool(fc) and (f(fc["novel"]) or 0) >= 15
print("  later sessions:", tot)
