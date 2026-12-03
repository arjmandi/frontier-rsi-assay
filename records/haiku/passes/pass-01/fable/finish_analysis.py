#!/usr/bin/env python3
"""finish_analysis.py: appends parts 5 and 6 to ANALYSIS.md. Part 5 is the table of every ledger entry, written
from PROPOSALS.json so that the two cannot disagree; part 6 is limits.md. Run after build_ledger.py."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
text = (HERE / "ANALYSIS.md").read_text()
marker = "\n## 5. Proposals\n"
if marker in text:
    text = text[: text.index(marker)]
entries = json.loads((HERE / "PROPOSALS.json").read_text())


def cell(value: str, limit: int) -> str:
    value = " ".join(str(value).split()).replace("|", "/")
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


lines = [marker.strip("\n"), "",
         "Every entry of the ledger (`PROPOSALS.json`, which holds the full text, the evidence and what each test "
         "showed). Level 3 entries marked (op) act on the operator's layer: the prompt, the session policy, the Stop gate.",
         "",
         "Three entries changed shape during the build, because a smoke test of this pass refuted their first form. "
         "P01-07: the gate was first built with the RSI paper's fix-2 release (three blocks a session whatever was "
         "bought, the count shown in the message); in smoke 1 the player took the count as its unit of work and four "
         "working sessions were released in ten minutes, so the rule now keeps a session that buys and shows no count. "
         "P01-03: the ledger line was first printed only when something was missing, and listed only kinds of "
         "measurement; smoke 1 showed sessions that could not find it and 17 probes with no candidate measured, so it "
         "is now always printed and its first item is a stretch of paid actions that measured no changed candidate. "
         "P01-21: an NRMSE margin was first rejected on the pass-00 record; smoke 2 showed a file banked at 96% of the "
         "tolerance after a one-line edit, and the headroom rule was built.",
         "", "| id | level | status | the change | its prediction for pass 01 |", "|---|---|---|---|---|"]
for entry in entries:
    level = str(entry["level"]) + (" (op)" if entry["where_reasoning_broke"].startswith("Operator's layer") else "")
    lines.append(f"| {entry['id']} | {level} | {entry['status']} | {cell(entry['proposal'], 1200)} | {cell(entry['prediction'], 900)} |")
counts = {}
for entry in entries:
    counts[entry["status"]] = counts.get(entry["status"], 0) + 1
lines += ["", f"{len(entries)} entries: " + ", ".join(f"{count} {status}" for status, count in counts.items()) + ".", ""]
text = text.rstrip("\n") + "\n\n" + "\n".join(lines) + "\n" + (HERE / "limits.md").read_text()
(HERE / "ANALYSIS.md").write_text(text)
print("ANALYSIS.md:", len(text.splitlines()), "lines")
