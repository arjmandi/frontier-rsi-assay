"""predforms.py TRIAL_DIR: how the player predicted: gain on full sweeps of new candidates (signed / zero-centred / none), by half hour; probe predictions with a number."""
import json, sys, collections
from pathlib import Path
from datetime import datetime
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"
start = json.load(open(trial / "result.json"))["start"]
ev = [json.loads(l) for l in open(t / "run/.assay/events.jsonl")]
by = collections.defaultdict(collections.Counter); probes = collections.Counter(); heldc = collections.Counter()
ex = []
for e in ev:
    if not e.get("counts_action"): continue
    m = (datetime.fromisoformat(e["timestamp"]).timestamp() - start) / 60
    last = (e["observation"].get("data", e["observation"])).get("last") or {}
    grades = e.get("grade") or []
    nums = [(str(g.get("channel") or g.get("state") or ""), g.get("value"), g.get("tol"), g.get("ok")) for g in grades if isinstance(g.get("value"), (int, float)) and not isinstance(g.get("value"), bool)]
    if e["action"] == "PROBE":
        probes["n"] += 1; probes["with number"] += bool(nums); probes["number held"] += any(ok for *_, ok in nums)
        continue
    if last.get("rank") not in ("tie", "slower", "best", "unconfirmed") or last.get("again"): continue
    g = [(v, tol or 0, ok) for n, v, tol, ok in nums if "gain" in n]
    half = int(m // 30)
    if not g: k = "no gain predicted" + (" (ms only)" if nums else "")
    else:
        v, tol, ok = g[0]
        k = "gain>0 excl. zero" if v - tol > 0 else "gain<0 excl. zero" if v + tol < 0 else "band holds zero"
        heldc[(k, bool(ok))] += 1
        if len(ex) < 400: ex.append((round(m, 1), v, tol, last.get("gain"), last.get("rank")))
    by[half][k] += 1
print("==", trial.parent.name, trial.name)
for h in sorted(by): print(f"  min {h*30}-{h*30+30}: {dict(by[h])}")
print("  held:", {f"{k}/{'held' if ok else 'missed'}": v for (k, ok), v in sorted(heldc.items())})
print("  probes:", dict(probes))
zero = [x for x in ex if x[1] - x[2] <= 0 <= x[1] + x[2]]
print("  zero-band examples (min, predicted, tol, actual, rank):", zero[:6], "...", zero[-4:])
