# kernel-bench: a timed kernel-optimization task as an ASSAY world

One world for every task of this shape (one graded file, one development tool that checks and times it, a
fixed clock). The command-world engine runs it in the worktree mode: `adapter.py` is the archetype's stub,
`recipe.json` names the commands, `registry.json` is the contract, `kernel_world.py` is the world script and
`pace.py` the pack's module.

- The player edits `work/candidate.py`. `CHECK` and `MEASURE` (the two paid, predicted actions) hand the file
  as it stands to the task's own tool, `/opt/runtime/develop.py`, and report its verdict.
- The world script keeps the banked best under `.assay/world_state/` and puts it back at the graded path
  after every action. A passing full sweep is ranked by its time; a pass on fewer cases is a fallback only.
- The world has no WIN. Progress units count the times the banked best was raised.

What it cannot judge: the hidden grader's own sweeps. The development tool's verdict on the public cases is
the only signal, and a candidate that passes it can still fail there.
