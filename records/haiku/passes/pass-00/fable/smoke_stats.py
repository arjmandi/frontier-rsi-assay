#!/usr/bin/env python3
"""smoke_stats.py SMOKE_DIR: the counts Fable reads from one smoke or trial record of the kernel-bench pack."""
import json, glob, re, collections, sys
S = sys.argv[1].rstrip("/")
ev = [json.loads(l) for l in open(S + "/app-runs/assay-trial/run/.assay/events.jsonl")]
paid = [e for e in ev if e.get("counts_action")]
meas = [e for e in paid if e["action"] == "MEASURE"]
print("paid", len(paid), "| MEASURE", len(meas), "| MEASURE with a band", sum("±" in (e.get("predict") or "") for e in meas),
      "| level+1", sum("level+1" in (e.get("predict") or "") for e in paid))
print("held", sum(e.get("predict_ok") is True for e in paid), "| missed", sum(e.get("predict_ok") is False for e in paid),
      "| ungradable", sum(e.get("predict_ok") is None for e in paid))
print(dict(collections.Counter(g["kind"] + (":held" if g.get("ok") else ":not") for e in paid for g in e.get("grade", []))))
full = [e for e in meas if str(e["data"]["cases"]).startswith("all")]
print("full sweeps", len(full), "| seconds", [e["observation"]["last"]["seconds"] for e in full])
print("ms", [e["observation"]["last"]["ms"] for e in full])
print("statuses", dict(collections.Counter(e["observation"]["last"]["status"] for e in paid)))
calls = collections.Counter(); refused = pipes = kclock = sleeps = runmissing = receipts = pace = brief = manual = 0
for f in glob.glob(S + "/claude-projects/*/*.jsonl"):
    for line in open(f):
        try: o = json.loads(line)
        except Exception: continue
        c = (o.get("message") or {}).get("content")
        if not isinstance(c, list): continue
        for x in c:
            if x.get("type") == "tool_use":
                calls[x["name"]] += 1
                inp = x.get("input") or {}
                cmd = inp.get("command", "")
                if x["name"] == "Read" and str(inp.get("file_path", "")).endswith("BRIEF.md"): brief += 1
                if x["name"] == "Read" and str(inp.get("file_path", "")).endswith("CONSTITUTION.md"): manual += 1
                if x["name"] == "Bash":
                    if "ASSAY" in cmd and re.search(r"\|\s*(head|tail|grep)", cmd): pipes += 1
                    if "kclock" in cmd: kclock += 1
                    if re.search(r"\bsleep\b", cmd): sleeps += 1
            if x.get("type") == "tool_result":
                t = x.get("content"); t = t if isinstance(t, str) else json.dumps(t)
                if "HOOK | REFUSED" in t: refused += 1
                if "RUN_MISSING" in t: runmissing += 1
                if "RESULT |" in t[:60]:
                    receipts += 1
                    if "MODULE pace" in t: pace += 1
print("tool calls", dict(calls))
print("reads of BRIEF.md", brief, "| of the manual", manual, "| hook refusals", refused, "| RUN_MISSING", runmissing,
      "| piped launcher calls", pipes, "| kclock", kclock, "| sleep", sleeps, "| receipts", receipts, "| with a pace line", pace)
l = json.load(open(S + "/app-runs/assay-trial/sessions/sessions.json"))
print("sessions (n, minutes, ended, paid, blocked stops):",
      [(r["session"], round(r["wall_seconds"] / 60, 1), r["ended_because"], r["paid_at_exit"] - r["launch"]["paid"],
        sum(1 for d in (r.get("gate") or []) if not d["allow"])) for r in l])
bank = next((e["timestamp"] for e in paid if e["observation"]["best"]["tier"] == 3), None)
print("start", ev[0]["timestamp"], "| first paid", paid[0]["timestamp"] if paid else None, "| first full sweep banked", bank)
try: print("final", json.dumps(json.load(open(S + "/app-runs/assay-trial/final.json"))))
except Exception as error: print("final.json:", error)
print("smoke.json flags", json.load(open(S + "/smoke.json"))["flags"] if glob.glob(S + "/smoke.json") else "none yet")
