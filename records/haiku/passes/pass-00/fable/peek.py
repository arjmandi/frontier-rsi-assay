#!/usr/bin/env python3
"""peek.py RUN_DIR: one line per journal event of an ASSAY run of the kernel-bench pack (Fable's reading aid)."""
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
for line in (run / ".assay" / "events.jsonl").read_text().splitlines():
    e = json.loads(line)
    o = e.get("observation") or {}
    last, best, clock = o.get("last") or {}, o.get("best") or {}, o.get("clock") or {}
    grades = " ".join(("✓" if g.get("ok") else "✗") + g.get("kind", "?") for g in e.get("grade") or [])
    print(f"e{e['id']:<3} {e['timestamp'][11:19]} {e['action']:<8} {json.dumps(e.get('data'))} | predict={e.get('predict')!r} ok={e.get('predict_ok')} [{grades}]")
    print(f"      -> {last.get('verdict')} | ms={last.get('ms')} nrmse={last.get('nrmse')} gib={last.get('gib')} s={last.get('seconds')} | best={best.get('ms')} tier={best.get('tier')} | left={last.get('min_left')} | L{e.get('levels_completed')}")
    if last.get("error") and "-v" in sys.argv:
        for row in last["error"]:
            print("         ", row[:170])
