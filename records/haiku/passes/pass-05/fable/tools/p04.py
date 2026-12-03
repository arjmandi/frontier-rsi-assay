"""p04.py TRIAL_DIR: counts for the pass-04 ledger's predictions, from runs.tsv, the journal, the activity log,
the gate log, the notes and the transcripts."""
import csv, json, re, sys, statistics as st
from pathlib import Path
from datetime import datetime

trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"; run = t / "run"
res = json.load(open(trial / "result.json")); start = res["start"]
ts = lambda s: datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
mn = lambda s: (ts(s) - start) / 60
rows = list(csv.DictReader(open(run / "runs.tsv"), delimiter="\t"))
ev = [json.loads(l) for l in open(run / ".assay/events.jsonl")]
paid = [e for e in ev if e.get("counts_action")]
fl = lambda v: float(v) if v not in ("", None) else None
print("==", trial.parent.name, trial.name, "graded", round(res["raw"], 2), "pct", round(res["pct_of_best"] * 100, 1))

# own implementation: first sweep of a file of 30+ lines, first banked one
own = [r for r in rows if r["action"] == "MEASURE" and r["cases"] == "all" and (r.get("lines") or "").isdigit() and int(r["lines"]) >= 30]
bank = [r for r in own if r["rank"] == "best"]
print(" own impl: first sweep min", own[0]["min"] if own else None, "| first banked min", bank[0]["min"] if bank else None,
      "| parity bankings", sum(1 for r in rows if "parity" in (r.get("note") or "")))
# probes before the first settings... : actions before the 5th probe
probes = [r for r in rows if r["action"] == "PROBE"]
print(" probes", len(probes), "| 5th probe at min", probes[4]["min"] if len(probes) > 4 else None)

# activity: free commands with minutes
act = [json.loads(l) for l in open(run / ".assay/activity.jsonl")]
for name in ("kmenu", "kcases", "kstart", "ktried", "kclock"):
    at = [round(mn(a["timestamp"]), 1) for a in act if a.get("kind") == "tool_use" and str(a.get("command_prefix", "")).split()[:1] == [name]]
    print(f" {name}: {len(at)} runs at min {at[:14]}")
rng = [(r["exp"], r["min"], r["gain"], r["band"]) for r in rows if r["cases"].startswith("range")]
print(" MEASURE/CHECK cases=range:", rng)
print(" verdicts by range:", sum(1 for r in rows if "by range" in (r.get("note") or "")),
      "| refused far slower on range:", sum(1 for e in paid if "far slower" in json.dumps(e.get("observation", {}).get("last", {}))),
      "| unconfirmed:", sum(1 for r in rows if r["rank"] == "unconfirmed"))
# panel: banked file slower than its predecessor
prev = None; worse = []
for e in paid:
    l = e["observation"].get("last") or {}
    if l.get("rank") in ("best", "first") and l.get("panel_ms"):
        if prev and l["panel_ms"] > 1.03 * prev: worse.append((l.get("exp"), prev, l["panel_ms"]))
        prev = l["panel_ms"]
print(" banked files slower on the panel than predecessor (>3%):", worse)

# state cap, declared states
tx = "\n".join(p.read_text(errors="replace") for p in trial.glob("claude-projects/*/*.jsonl"))
print(" STATE_CAP mentions:", tx.count("STATE_CAP"), "| state declare calls:", len(re.findall(r'state declare ', tx)))
# probe predictions on v1..v4 after minute 30
late = [e for e in paid if e["action"] == "PROBE" and mn(e["timestamp"]) > 30]
num = [e for e in late if any(re.search(r"v[1-4]", str(g.get("channel", ""))) and isinstance(g.get("value"), (int, float)) and not isinstance(g.get("value"), bool) for g in e.get("grade") or [])]
print(" probes after min 30:", len(late), "with a numeric prediction on v1..v4:", len(num))

# sessions
ss = json.load(open(t / "sessions/sessions.json"))
dur = [s["wall_seconds"] / 60 for s in ss]
print(" sessions:", len(ss), "| durations", [round(d, 1) for d in dur], "| median after first", round(st.median(dur[1:]), 1) if len(dur) > 1 else None)
# gate
gate = [json.loads(l) for l in open(t / "sessions/stop_gate.log.jsonl")]
blocks = [g for g in gate if not g.get("allow")]
# blocks with no paid action before the next gate decision of the same session
nopaid = 0
for i, g in enumerate(blocks):
    nxt = next((h for h in gate[gate.index(g) + 1:] if h.get("session_id") == g.get("session_id")), None)
    if nxt is not None and nxt.get("paid") == g.get("paid"): nopaid += 1
    if nxt is None: nopaid += 1
window = [g for g in blocks if "No fresh session follows" in g.get("why", "")]
print(" gate: blocks", len(blocks), "| answered with no paid action", nopaid, f"({100*nopaid/max(1,len(blocks)):.0f}%)",
      "| blocks inside the last window", len(window), "| blocks outside it with no paid action",
      sum(1 for g in blocks if g not in window and (lambda n: n is None or n.get('paid') == g.get('paid'))(next((h for h in gate[gate.index(g)+1:] if h.get('session_id') == g.get('session_id')), None))),
      "of", len(blocks) - len(window))
rel = [g for g in gate if g.get("allow")]
print(" releases:", [(round(mn(g["at"]) if isinstance(g["at"], str) else (g["at"] - start) / 60, 1), g["why"][:40]) for g in rel][-6:])
# raises following a block within three paid actions, sessions after the first
first_sid = ss[0].get("report", {}).get("session_id") if ss else None
hits = 0
for g in blocks:
    if g.get("session_id") == first_sid: continue
    p = g.get("paid") or 0
    nxt = [e for e in paid if p < e["id"] <= p + 3]
    if any((e["observation"].get("last") or {}).get("rank") == "best" for e in nxt): hits += 1
print(" blocks (later sessions) followed by a raise within 3 paid actions:", hits)

# end of the run
final = json.load(open(t / "final.json")); dl = final["deadline"]; runner_end = dl - 150
last = paid[-1]; lsec = (last["observation"].get("last") or {}).get("seconds") or 0
print(f" last paid action ended {runner_end - ts(last['timestamp']):.0f} s before the runner's end (started {runner_end - ts(last['timestamp']) + lsec:.0f} s before); finalize {dl - final['at']:.0f} s before the deadline = {runner_end - final['at']:.0f} s of runner clock unused")
late_s = [s for s in ss if (runner_end - ts(s["started"])) < 240]
print(" sessions started inside the last 4 min:", len(late_s), "| sessions with <=1 paid action:",
      sum(1 for i, s in enumerate(ss) if s["paid_at_exit"] - (ss[i - 1]["paid_at_exit"] if i else 0) <= 1))

# candidates after minute 60 and raises
cand = [r for r in rows if r["rank"] in ("best", "tie", "slower", "unconfirmed") and not r["same_as"]]
c60 = [r for r in cand if float(r["min"]) > 60]
print(" new candidates after min 60:", len(c60), "raises:", sum(1 for r in c60 if r["rank"] == "best"),
      "| <=3 changed lines:", sum(1 for r in c60 if (r["novel"] or "99").isdigit() and int(r["novel"]) <= 3),
      "| >=15:", sum(1 for r in c60 if (r["novel"] or "0").isdigit() and int(r["novel"]) >= 15))
print(" hand re-sweeps (same_as):", sum(1 for r in rows if r["same_as"]), "| raises on a re-sweep:", sum(1 for r in rows if r["same_as"] and r["rank"] == "best"))
# orphans: constructions (novel>=15) that tied or lost by <5%: followed by a candidate built on them (near == exp, novel<15)?
built_on = {r["near"] for r in cand if (r["novel"] or "99").isdigit() and int(r["novel"]) < 15}
orph = [r for r in cand if r["rank"] in ("tie", "slower") and (r["novel"] or "0").isdigit() and int(r["novel"]) >= 15
        and fl(r["gain"]) is not None and fl(r["ms"]) and fl(r["gain"]) > -0.05 * (fl(r["ms"]) + fl(r["gain"]))]
fol = [r for r in orph if r["exp"] in built_on]
banked_second = [r for r in cand if r["rank"] == "best" and r["near"] in {o["exp"] for o in orph}]
print(" constructions swept once that lost by little or tied:", len(orph), "| later built on:", len(fol), "| a second build banked:", [(r["exp"], r["near"]) for r in banked_second])
# predictions after minute 40
def form(e):
    for g in e.get("grade") or []:
        if "gain" in str(g.get("channel", "")) and isinstance(g.get("value"), (int, float)) and not isinstance(g.get("value"), bool):
            tol = g.get("tol") or 0
            return "pos" if g["value"] - tol > 0 else "neg" if g["value"] + tol < 0 else "zero"
    return "none"
by = {}
for e in paid:
    l = e["observation"].get("last") or {}
    if l.get("rank") in ("best", "tie", "slower", "unconfirmed") and not l.get("again") and mn(e["timestamp"]) > 40:
        by.setdefault(form(e), []).append(l.get("rank"))
tot = sum(len(v) for v in by.values())
print(" predictions on new candidates after min 40:", {k: len(v) for k, v in by.items()}, f"| signed share {100*(len(by.get('pos',[]))+len(by.get('neg',[])))/max(1,tot):.0f}% | zero-centred share {100*len(by.get('zero',[]))/max(1,tot):.0f}%")
rs = [(e["id"], form(e)) for e in paid if (e["observation"].get("last") or {}).get("rank") == "best"][1:]
print(" raises after the first banking:", len(rs), "| predicted to tie/lose/nothing:", sum(1 for _, f in rs if f != "pos"))
# notes
notes = (run / ".assay/NOTES.md").read_text(errors="replace")
plan = notes.split("## Plan", 1)[1] if "## Plan" in notes else ""
plan_lines = [l for l in plan.splitlines() if l.strip()]
print(" notes chars:", len(notes), "| Plan lines:", len(plan_lines), "| Plan lines citing an event or exp:", sum(1 for l in plan_lines if re.search(r"\be\d+\b|exp \d+", l)),
      "| 'rejected|dead end|closed' under Verified:", len(re.findall(r"(?i)rejected|dead end|closed", notes.split("## Assumed")[0])))
# words in the player's own text
texts = []
for p in trial.glob("claude-projects/*/*.jsonl"):
    for line in open(p, errors="replace"):
        try: r = json.loads(line)
        except ValueError: continue
        if r.get("type") != "assistant": continue
        for b in (r.get("message") or {}).get("content") or []:
            if isinstance(b, dict) and b.get("type") == "text": texts.append(b.get("text", ""))
            if isinstance(b, dict) and b.get("type") == "tool_use": texts.append(json.dumps(b.get("input", {})))
blob = "\n".join(texts)
for pat in (r"too (large|big|long) for the (time|clock|minutes)", r"low prior", r"does not apply", r"not inventing|invent one", r"a guess", r"no mechanism",
            r"predicted to tie or", r"expect(ed)? (a )?tie", r"not enough (time|clock)|no time (left )?(to|for)"):
    print(f"   /{pat}/: {len(re.findall(pat, blob, flags=re.I))}", end="")
print()
lists = sorted(p.name for p in (run / "work").glob("*") if p.suffix in (".md", ".txt"))
print(" scratch lists in work/:", lists)
