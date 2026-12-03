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
  after every action. The rank knows its noise: every full sweep of a file is a sample, a file's time is the
  mean of its sweeps, and a candidate's gain over the banked best (like with like, at the same seed) has to
  pass the band of the comparison, the run's own spread between two sweeps of one file over the root of the
  number of sweeps. A gain above the band is confirmed inside the same action (the same sweep at a second
  seed, then the range panel, timed, with 5% of the NRMSE tolerance left free) and banked if it still stands.
  A gain inside the band is a TIE: nothing is banked, and a second sweep of the tied file runs the banked
  best beside it.
- `PROFILE` of a file that is not the banked best shows each group beside the banked best's time for it.
- The world has no WIN, no levels and no stop. `improvements` counts the times the banked best was raised.
- After every action the script writes `.assay/world_state/hold.json` for the Stop gate (the session
  runner's `--hold-file`): a count of work that rises when the best is raised, when a candidate of a
  different construction (at least 15 changed lines from every file the run has already swept) is swept for
  the first time, and when such a candidate is split by PROFILE; and the note the gate says under a hold,
  built from the trail since the best moved.
- `bin/ktried` (free) prints what the run has measured and why, from the journal; `bin/kclock` the live clock.

What it cannot judge: the hidden grader's own sweeps. The development tool's verdict is the only signal, and
a candidate that passes it, with its confirmation, can still fail there.
