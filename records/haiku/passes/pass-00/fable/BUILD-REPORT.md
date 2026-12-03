# Build report: pass 00, `haiku` arm (claude-haiku-5-5, Claude Code, effort medium)

**Two things a person should act on before the pass runs.**
1. **The pod's task interpreter lacks `packaging`.** `/opt/conda/bin/python -c "import packaging"` fails, so
   `safetensors.torch`, and with it the task's tool, dies at import (smoke 1). The pack vendors the module for
   its own tool runs and drops it once the interpreter has it. The control arm and the grader use the same
   interpreter with no pack, so the pod needs `packaging` installed.
2. **The audit's process snapshot is line-based.** A prompt with newlines hides every flag after it. The pack
   now uses a one-line prompt. The control command puts `--model` and `--effort` after a multi-line prompt, so
   every control trial will be flagged `model_mismatch` and `effort_not_pinned`.

Also: `CONSTITUTION.md` and `.git/index` in my clone were root-owned (the reflog shows a root `git reset` at
16:10). The directories are mine, so I replaced the file by rename and committed, as the brief requires.

## What I built, by layer

1. **Constitution** (2 commits): one world-agnostic section, "Worlds that end at a clock": hold a valid
   result first; predict each measurement as a number with a band; learn the noise; compare like with like;
   spend the clock as the budget; no "done" before the limit; an earlier session's verdict is Assumed.
2. **Modules**: a pack module, `pace` (advise): the live clock in every status, and five quiet conditions
   over the journal. `wall_spend` and `coverage_audit` are off: their words are false in this world.
3. **Registry and adapter**: one world, `kernel-bench`, for both tasks. The player edits `work/candidate.py`;
   `CHECK` and `MEASURE` are the paid, predicted actions and run the task's own tool. The adapter keeps the
   banked best (a passing full sweep, ranked by time) and puts it back at the graded path after every action
   and at the end. No WIN; progress units count the times the best was raised. `launch.sh` runs `assay
   start`, `hooks install`, the 1.5.1 session runner once with the named host, then `finalize`.
4. **Addressable states**: none declared for the player; the observation gives plain readings, listed in the brief.
5. **Model**: fixed. Expected struggles are ledger entries P00-28 and P00-29.

The ledger has 29 entries: 16 implemented, 10 rejected, 1 no_change, 2 out_of_scope.

## Smoke results (4 trials, about 35 minutes of player time)

| Smoke | Result |
|---|---|
| 1 causal, ran 1 min | tool dead at import (pod defect); flag `model_mismatch` (multi-line prompt). Both fixed. |
| 2 causal, ran 22 min | **clean**: right model and effort, 24 paid actions all predicted, 0 ungated. Library call banked at 59.63 ms after 44 s; the player's own routines passed but ran 81.83 to 123.09 ms and were not banked; banked file in place at the end. Runner as shipped: 29 blocked stops, 6 sessions, SELF_STOP. |
| 3 masked, ran 7.5 min | **clean**: 11 paid actions all predicted, 0 ungated. Best 525.02, then 136.49 ms. SELF_STOP. |
| 4 masked, 6 min, final pack | **clean**: 5 paid actions all predicted, 0 ungated; ran to the end of its clock; banked file in place 116 s before the deadline. |

## Known gaps

- No two-hour run yet. Untested: the runner's own time-out, the trap on TERM, a tool run longer than 25 s,
  four of pace's five conditions.
- If the daemon dies, a worktree world cannot be rebuilt: the trial keeps its banked best and loses its clock.
- ASSAY's test suite was not run (no pytest for Python 3.12 on the pod); the ASSAY change is manual text only.
- The grader is unseen. The banked library call's worst NRMSE on the causal task is 0.0083 against 0.01.

## My guess at what limits the player first (a guess, from three short smokes)

The stop. In every smoke the player banked the plain library call within a minute, tried a few variants and
then tried to end its turn, about two minutes in. Under the 1.5.1 gate it is released after three blocked
stops; the sessions that follow mostly read the last verdict in the notes and do nothing (8 of 9 later
sessions in smokes 3 and 4 took no paid action), until one writes `STOP:` and the run ends with clock unspent.
I expect two-hour trials to end early with the library call banked: valid, and probably outside the reward
band. The second limit is the model: its own routine was correct and 1.4 to 2 times slower than the library
call, and its timing predictions for it missed (80 ± 15 predicted, 123 measured).
