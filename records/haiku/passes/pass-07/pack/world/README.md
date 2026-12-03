# kernel-bench: a timed kernel-optimization task as an ASSAY world

One world for every task of this shape (one graded file, one development tool that checks and times it, a
fixed clock). The command-world engine runs it in the worktree mode: `adapter.py` is the archetype's stub,
`recipe.json` names the commands, `registry.json` is the contract, `kernel_world.py` is the world script,
`pace.py` the pack's module, `menu.py` the coverage ledger of the task's language, and `panels/` the range
panel of each task.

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
- `MEASURE cases=range` times the working file on the range panel with the banked best beside it, as a
  reading. A file it showed faster is timed on the panel again when it ties on `cases=all`: a file that ties
  and is faster there than the banked best, beyond the noise of the panel (3% and at least three relative
  spreads), is confirmed and banked (`NEW BEST by range`). (Pass 04 ran the panel on every larger tie; it
  decided nothing in four trials.)
- `PROFILE by=range` (pass 05) still times the working file on the panel in groups beside this run's plain
  file, but the brief no longer sends the player to it and no open item names it: both masked files of pass 05
  ended with no slow group and were graded no better for it. While
  the banked file is the plain library call, an implementation of the player's own that ties it is confirmed
  and banked. A gain on the sweep that is a gross loss on the panel (more than a tenth, and more than twice
  the relative gain) is not banked. A first sweep in the upper half of the band is swept again at once, with
  the banked best beside it.
- A `MEASURE` of a file that fails its check after it was timed reports that time (`last.raw_ms`, `last.cut_ms`):
  the price of a part taken out. Never ranked.
- `PROFILE` of a file that is not the banked best shows each group beside the banked best's time for it; a
  group is won or lost only beyond twice the run's relative spread.
- The world has no WIN, no levels and no stop. `improvements` counts the times the banked best was raised.
- After every action the script writes `.assay/world_state/hold.json` for the Stop gate (the session
  runner's `--hold-file`): a count of work that rises only when the banked best is raised, and the note the
  gate says under a hold, built from the record: the stretch since the best moved, the price of a sweep and
  of this run's own larger builds, the record of the player's expectations, and what is open in order (what
  the player named and did not measure; two items the record itself names, each one an action clears; the
  reading in hand, which `kstart` names with what the record still lacks for it).
- The trail names what a count can establish: ties with a gain above zero that nothing was built on yet, first
  builds of a construction that lost by little and were never built on (each run records the nearest earlier
  file, `near`; named while twenty candidates or fewer were swept since), how long the larger candidates took
  to write, the names of the task's language that no measured file held (`menu.py`: a count that only
  falls), the floor (the smallest time of any file, right or wrong), the age of the cuts (`account`: no
  routine of the player's own file taken out yet, or the parts last taken out three raises ago), and a
  doubling of the price of a sweep. A tie by a file a few lines from the banked best, just after a raise of
  several bands, says in its receipt that those lines are not what won (`split_note`).
- `bin/ktried` (free) prints what the run has measured and why, from the journal; `bin/kclock` the live clock;
  `bin/kstart` the reading in hand and what the record still lacks for it, and `kstart next` the next reading
  once that one was worked; `bin/kmenu` the names of the task's language no measured file held, each with the
  first lines of its own documentation;
  `bin/kcases` what the built-in list is made of, and the range panel beside it.

What it cannot judge: the hidden grader's own sweeps. The development tool's verdict is the only signal, and
a candidate that passes it, with its confirmation, can still fail there.

## Pass 07

- **The scale list** (`panels/<task>.scale.json`, copied to `scale_cases.json`): one case at the joint corner
  of the statement's range. A file of the player's own (thirty lines of code or more) is run on it, untimed,
  the first time it passes a full sweep (a reading) and at every confirmation (a file that fails there is
  `unconfirmed`). When the candidate computed its outputs and the tool could not evaluate the reference at
  that size, the list is switched off for the run and refuses nothing. `CHECK cases=scale` runs it alone.
- **The range panel's check first**: until a file of the player's own has passed the panel once, a
  confirmation begins with the panel's untimed check, and `CHECK cases=range` of such a file counts.
- **The rank's comparison value** is the mean of a file's newest four sweeps at a seed, and the banked best is
  swept again beside a candidate that did not win when its newest sweep is eight candidates old or it has
  fewer than three.
- **The trail** gains `parts` (the cuts of single parts against the banked time minus the floor: over, or a
  remainder), `surprise` (a small edit that lost several bands and was not looked into) and `grid` (a rebuild
  banked with no probe since). `menu` is no longer an open item.
- **`hold.json`'s `work`** rises with a raise of the banked best and, while the running session is younger
  than twenty minutes, with every new measurement.
- A peak allocation a tenth above the replaced file's is said in the receipt of a banking.
