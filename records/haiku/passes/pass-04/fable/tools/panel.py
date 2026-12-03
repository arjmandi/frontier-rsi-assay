"""panel.py TRIAL_DIR: every banked file with its sweep time and range-panel time (from the journal)."""
import json, sys
from pathlib import Path
trial = Path(sys.argv[1]); t = trial / "app-runs/assay-trial"
res = json.load(open(trial / "result.json"))
ev = [json.loads(l) for l in open(t / "run/.assay/events.jsonl")]
print("==", trial.parent.name, trial.name, "graded", round(res["raw"], 2), "pct", round(res["pct_of_best"] * 100, 1))
prev = None; first_panel = None
for e in ev:
    if not e.get("counts_action"): continue
    o = e["observation"]; l = o.get("last") or {}; b = o.get("best") or {}
    if l.get("panel_ms") is not None:
        if first_panel is None: first_panel = l["panel_ms"]
        print(f"  e{e['id']:>3} rank {str(l.get('rank')):11} ms {l.get('ms')} gain {l.get('gain')} band {l.get('band')} panel {l.get('panel_ms')} best.ms {b.get('ms')} edit {l.get('edit')} note {str(l.get('note'))[:90]}")
fb = (ev[-1]["observation"].get("best") or {})
print("  final best", fb.get("ms"), "graded/local", round(res["raw"] / fb["ms"], 3))
