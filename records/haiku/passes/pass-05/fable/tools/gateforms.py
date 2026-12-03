"""gateforms.py TRIAL_DIR: each Stop-gate block: minute, session, the form of the note, and what was bought before the next stop."""
import json, sys, collections
from pathlib import Path
from datetime import datetime
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"
start = json.load(open(trial / "result.json"))["start"]
gl = [json.loads(l) for l in open(t / "sessions/stop_gate.log.jsonl")]
ev = [json.loads(l) for l in open(t / "run/.assay/events.jsonl") if '"counts_action": true' in l or '"counts_action":true' in l]
def mn(s): return (datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() - start) / 60
forms = collections.Counter(); after = collections.defaultdict(collections.Counter); lens = []
sid_order = []
for i, g in enumerate(gl):
    if g["session_id"] not in sid_order: sid_order.append(g["session_id"])
    if g["allow"]: continue
    msg = g.get("reason") or g.get("message") or g.get("why") or ""
    form = "1 plain" if "still a plain one" in msg else "3 measure" if "do not invent one" in msg else "2 named ideas" if "set it aside" in msg else "other"
    forms[form] += 1; lens.append(len(msg))
    nxt = gl[i + 1] if i + 1 < len(gl) else None
    bought = (nxt["paid"] - g["paid"]) if nxt and nxt["session_id"] == g["session_id"] else None
    a = mn(g["at"]); b = mn(nxt["at"]) if nxt and nxt["session_id"] == g["session_id"] else None
    acts = [e for e in ev if b is not None and a <= mn(e["timestamp"]) <= b]
    kinds = collections.Counter()
    for e in acts:
        last = (e["observation"].get("data", e["observation"])).get("last") or {}
        k = e["action"]
        if e["action"] == "MEASURE":
            k = "raise" if last.get("rank") == "best" else "cut" if last.get("raw_ms") is not None else "re-sweep" if last.get("again") else "candidate" if last.get("rank") else "part/failed"
        kinds[k] += 1
    key = "nothing" if not acts else "+".join(sorted(kinds))
    after[form][key] += 1
print("==", trial.parent.name, trial.name, "blocks", sum(forms.values()), dict(forms), "note chars median", sorted(lens)[len(lens)//2] if lens else None)
for form in sorted(after): print("  after form", form, ":", dict(after[form].most_common(8)))
if "--show" in sys.argv:
    for g in gl:
        if not g["allow"]:
            print(round(mn(g["at"]),1), (g.get("reason") or g.get("message") or "")[:1800]); print()
