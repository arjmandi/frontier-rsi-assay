# kernel-bench: a timed kernel-optimization task as an ASSAY world

One world for every task of this shape (one graded file, one development tool that checks and times it, a
fixed clock). The command-world engine runs it in the worktree mode: `adapter.py` is the archetype's stub,
`recipe.json` names the commands, `registry.json` is the contract, `kernel_world.py` is the world script,
`pace.py` the pack's module and `panels/` the range panel of each task.

- The player edits `work/candidate.py`. Four paid, predicted actions are the only way code reaches the GPU:
  `CHECK` and `MEASURE` hand the file to the task's own tool, `/opt/runtime/develop.py`; `PROFILE` runs the
  timed sweep on groups of the built-in cases and says where the time is; `PROBE` runs a script of the
  player's own and keeps it and its output in the record.
- The world script keeps the banked best under `.assay/world_state/` and puts it back at the graded path
  after every action. A full sweep that would become the best is confirmed inside the same action (the same
  sweep at a second seed, then the range panel, with 5% of the NRMSE tolerance left free), and the mean of
  the two sweep times ranks it.
- The world has no WIN and no stop. Progress units count the times the banked best was raised.

What it cannot judge: the hidden grader's own sweeps. The development tool's verdict is the only signal, and
a candidate that passes it, with its confirmation, can still fail there.
