"""smoke_stats.py SMOKE_DIR [-v]: what a smoke trial exercised, from its record and transcripts."""
import csv, json, sys, re, collections, os, glob
from pathlib import Path
from datetime import datetime
smoke = Path(sys.argv[1]); verbose = "-v" in sys.argv
t = smoke / "app-runs/assay-trial"
audit = json.load(open(smoke / "smoke.json")) if (smoke / "smoke.json").is_file() else {}
print("AUDIT", {k: audit.get(k) for k in ("flags", "assay", "processes", "agent_seconds") if k in audit})
rows = list(csv.DictReader(open(t / "run/runs.tsv"), delimiter="\t"))
print("ACTIONS", dict(collections.Counter(r["action"] for r in rows)), "| ranks", dict(collections.Counter(r["rank"] for r in rows if r["rank"])),
      "| raw_ms runs", [(r["exp"], r["raw_ms"]) for r in rows if r.get("raw_ms")])
print("RAISES", [(r["exp"], r["min"], r["ms"], r["gain"], r["novel"]) for r in rows if r["rank"] in ("first", "best")])
print("TIES", [(r["exp"], r["min"], r["gain"], r["seconds"]) for r in rows if r["rank"] == "tie"])
gl = [json.loads(l) for l in open(t / "sessions/stop_gate.log.jsonl")] if (t / "sessions/stop_gate.log.jsonl").is_file() else []
print("GATE blocks", sum(1 for g in gl if not g["allow"]), "releases", sum(1 for g in gl if g["allow"]), "| note chars", sorted({len(g["why"]) for g in gl if not g["allow"]})[:6])
ledger = json.load(open(t / "sessions/sessions.json"))
def ts(s): return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
start = ts(ledger[0]["started"]) if ledger else 0
files = {p.stem: p for p in smoke.glob("claude-projects/*/*.jsonl")}
for s in ledger:
    sid = (s.get("report") or {}).get("session_id")
    a, b = (ts(s["started"]) - start) / 60, (ts(s["ended"]) - start) / 60
    cmds, texts = [], []
    p = files.get(sid)
    if p:
        for line in open(p):
            try: d = json.loads(line)
            except Exception: continue
            if d.get("type") == "assistant":
                for blk in (d.get("message") or {}).get("content") or []:
                    if blk.get("type") == "tool_use":
                        i = blk.get("input") or {}
                        cmds.append((blk["name"], (i.get("command") or i.get("file_path") or "")[:140]))
                    elif blk.get("type") == "text":
                        texts.append(blk["text"])
    order = [c[:70].replace("\n", " ") if n == "Bash" else n + ":" + c.split("/")[-1] for n, c in cmds][:8]
    blocks = sum(1 for g in gl if g["session_id"] == sid and not g["allow"])
    print(f"S{s['session']} {a:5.1f}-{b:5.1f} min paid {s.get('paid_at_exit')} blocks {blocks} | first calls: {order}")
    if verbose:
        for x in texts: print("    TEXT:", x[:600].replace("\n", " "))
if gl:
    first = next((g for g in gl if not g["allow"]), None)
    if first: print("GATE NOTE (first):", first["why"])
