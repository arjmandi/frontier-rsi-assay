#!/usr/bin/python3
"""finish_docs.py: puts the proposals table, the count line and the smoke paragraph into ANALYSIS.md, and the
smoke and untested sections into the pack's PACK.md (from PACK.md.new). Texts are in docs_parts.json."""
import json, subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
parts = json.loads((here / "docs_parts.json").read_text())
table = subprocess.run([sys.executable, str(here / "build_ledger.py"), "--table"], capture_output=True, text=True)
count = table.stderr.strip()
a = (here / "ANALYSIS.md").read_text()
start, end = "<!-- proposals:start -->\n", "<!-- proposals:end -->"
a = a[:a.index(start) + len(start)] + table.stdout + a[a.index(end):]
if "@@SMOKE@@" in a:
    a = a.replace("@@SMOKE@@", parts["analysis_smoke"])
if "@@COUNT@@" in a:
    a = a.replace("@@COUNT@@", count[0].upper() + count[1:] + ".")
(here / "ANALYSIS.md").write_text(a)
pack = here.parent / "pack"
new = (pack / "PACK.md.new").read_text() if (pack / "PACK.md.new").exists() else (pack / "PACK.md").read_text()
if "@@SMOKE@@" in new:
    new = new.replace("@@SMOKE@@", parts["pack_smoke"])
(pack / "PACK.md").write_text(new)
print(count)
