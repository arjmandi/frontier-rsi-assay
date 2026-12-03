# kernel-bench: the pass-05 pack of the `haiku` arm

One ASSAY world for every FrontierRSI task in `/srv/rsi/public/TASKS` (`kernel-causal-attention`,
`kernel-masked-attention`). The player is Claude Code with `claude-haiku-5-5` at effort `medium`. It edits one
file in its run directory; four paid, predicted actions are the only way its code reaches the GPU; the harness
keeps the best confirmed submission at the graded path; and the run ends at its clock, not at a stop.

This pack is the pass-04 pack changed where the pass-04 records pointed. The analysis is
`../fable/ANALYSIS.md`, and the ledger of every suggestion, with its level, evidence and prediction, is
`../fable/PROPOSALS.json` (ids `P05-NN` below). In one sentence: pass 04 took belief out of the decision of
what is measured and reached the reward band in three of four trials, and its largest late gain (2.68 ms from
two lines, a name of the task's language that the coverage ledger listed) was dismissed in writing eight
times as "does not apply" before it was swept in one trial, and in the other was tried in one routine, tied,
and vanished from a ledger that counted a name as used once any file held it anywhere. Pass 05 gives the
ledger a regime (names by routine), gives "does not apply" to the world (a failed build, not an argument),
takes the standing list of settings sweeps out of the Stop gate's note, and adds the measurements whose
absence misled the players: the floor, the price of a sweep, and the range panel read by groups.

## What changed since pass 04, by layer

| Layer | Change | Ledger |
|---|---|---|
| 1 | The manual's section "Worlds that end at a clock": the enumeration goes place by place, not name by name, and "does not apply" is the world's to say; the list starts where the record says the total is, not where a change is cheapest. New: the split of a total starts from the floor; a slower correct path is a debt of cost; a second build differs in what the first one's loss pointed at; settings by the cheapest measurement that holds many at once ("every setting of every part" leaves the enumeration); the price of a measurement is part of every result. | P05-01, P05-02 |
| 2 | **The coverage ledger has a regime** (`world/menu.py`, `kmenu`): every measured file is read routine by routine; for the groups of admitted names the banked file's routines are written with it prints NEVER (in no measured file), ONCE (measured in one routine and never in the others, with the experiment and its verdict) and KEPT (in the banked file in one routine and not in the others). | P05-04 |
| 2 | The count of the player's expectations counts a raise as unforeseen only when the predicted centre was zero or below. | P05-05 |
| 2 | The trail carries **the floor** (the smallest time the tool reported for any file, right or wrong) and **a rise of the price of a sweep**; the status says both. | P05-06 |
| 2 | Open items clear themselves (a tie once something was built on it; a construction once any later file is nearest to it; a second build is never a new first build), and the gate's note turns through them two at a time. | P05-07 |
| 3 | **`PROFILE by=range`**: the range panel in groups (the cases with a value the built-in list never holds, one group per such field, and the rest), each beside this run's plain file; a group at the plain file's speed is named as a slow path and stays an open item until a reading of the banked file shows it gone. | P05-10 |
| 3 | The range panel no longer runs on every larger tie: only for a file that `MEASURE cases=range` already showed faster there. | P05-14 |
| operator (recorded under 3) | **The Stop gate's note has no standing list.** Its "every setting of every part, two at a time; ..." is gone; after what the player named and the record's open items it says: run `kstart next`. | P05-11 |
| operator (recorded under 3) | **Lenses by a count of their own, and inside a session.** `kstart next` hands the next lens at any time, the first session included. The order follows what the lenses found in this arm's record: LINE BY LINE; THE MENU, ROUTINE BY ROUTINE; EVERY CALL, AND THE FLOOR; THE PATHS (new); REOPEN; SETTINGS, BY A GRID (last). No lens says "the cheapest first". | P05-12 |
| operator (recorded under 3) | The brief: the order of work (remove now; the floor and the account; the task's language routine by routine before any setting; settings last and by a grid; time your paths; watch what a sweep costs); "does not apply" closes nothing; a result far from the prediction is the cheapest lead; a slower path is a debt of speed. | P05-13 |
| 4 | The player's layer gets the reading of the range by groups (`range.low`, `range.high`, `range.lines`) and a notes rule: the account starts from the floor, nothing is Verified without an event, "does not apply" is not a measurement. | P05-23 |

Considered and rejected, with the reason in the ledger: a rule or demand after a large miss (P05-03), a ledger of
setting values in code (P05-08), the account computed in code (P05-09), a stop let through in the last window
or a higher host cap (P05-15), another release rule (P05-16), a cold-start session (P05-17), a stricter rank
against drift (P05-18), a narrower hook rule (P05-19), the range reading run automatically (P05-20), a timing
script of the harness's own (P05-21), a notes contract in code (P05-24). Examined and left as they are: the
range panel's cases (P05-22), the declared states (P05-25).

## The pieces, by layer

### Layer 1, the constitution (how to learn any world)

- `CONSTITUTION.md` in the arm's ASSAY clone, branch `rsi-frontier/haiku/pass-05`. The section "Worlds that end
  at a clock" (pass 00: `934b847`, `bdcd66a`; pass 01: `e9f5875`; pass 02: `d94e7fd`; pass 03: `68aa7e2`; pass
  04: `63b9a15`, `f37cf14`) is changed by commit `b9e98fc`. It names no world, no action and no tool. Its habits now: hold a valid result
  first; every measurement is a prediction with a number; learn the noise, a difference inside it is a tie, and
  ties on the gaining side are measured together; change one thing, price a part by taking it out, and start
  the split from the floor; remove before you tune, and search settings with the cheapest measurement that
  holds many at once; one sample is not the range, know what your sample is made of, and a slower correct path
  is a debt of cost; a stand-in is a model; a result that loses is a measurement of one build, and a second
  build differs in what the first one's loss pointed at; your predictions have a record; what you can name and
  have not measured is open, whatever you expect of it; when the named ideas end, enumerate, place by place,
  and "does not apply" is the world's to say; the price of a measurement is part of every result; a limit is a
  conclusion; look in the record before you buy; spend the clock like the budget it is.

### Layer 2, the modules (reasoning in code over the record)

- `world/pace.py`, a pack module in advise mode, named in the registry's `modules`. It reads the journal's
  observations, the live clock, and the runner's ledger of ended sessions (`KW_SESSIONS_DIR`).
  - In every status: the live clock priced in sweeps and in this run's own larger builds; at the first status
    of a later session, RESUME CHECK; and THE RECORD: when the banked best was banked and what was swept since;
    THE FLOOR (the smallest time the tool reported for any file of the run on the full sweep, right or wrong,
    and what it leaves as the player's work); THE PRICE ROSE (when a plain sweep costs half as much again as
    the cheapest window of five the run has seen, with the experiment since which); YOUR EXPECTATIONS (how
    many raises of the best the player had predicted at zero or below, or not at all; how many of its signed
    predictions held; how many predictions held zero in their band); and OPEN, the items below, each of which
    clears itself when the record changes. The line ends by saying that it counts what code can count.
  - On a receipt, near the end of the clock only: `unbanked` and `no_bank`.
- `world/menu.py`, the coverage ledger, with a regime since pass 05. It parses the task's `restricted.py` in the
  runtime for the groups of names it admits (module-level lists of strings, in the groups the task's file
  gives them) and reads every `exp/NNN/candidate.py` routine by routine (a routine is a top-level function, or
  a method of a top-level class, of the banked file; read line by line, so a file that does not parse is
  still read). A routine is "written with" a group when it uses three of its names and at least 0.4 of what
  the routine that uses most of them uses. For each such group: NEVER (names in no measured file), ONCE
  (names some measured file held in one of those routines and none held in another, with the experiment that
  first held it there and its verdict from `runs.tsv`), KEPT (the same for names the banked file holds, where
  the name first came with a raise). It holds no list of its own and names no name. `bin/kmenu` prints the
  three lists; the trail carries the counts.
- The trail (`kernel_world.py`, `trail`), which pace says in words and the gate's note uses:
  - `leans`: two or more files since the best moved that tied with a gain above three tenths of their band and
    that no later candidate was built on (once a combination was swept, the tie is struck);
  - `orphans`: first builds of a construction (15 changed lines or more) that lost by under a twentieth of the
    banked time or tied, and that are the nearest earlier file of no later candidate (every ranked run records
    its nearest earlier file as `near`); a candidate whose own nearest file was such a first build is its
    second build and is never listed;
  - `floor`: the smallest `raw_ms` of a full sweep; `price_rise`: the cheapest and the newest window of five
    plain sweeps, when the newest costs 1.5 times as much and 8 s more; `range`: the newest `PROFILE by=range`
    of the banked file (else of any file, and it says so) with the groups under 1.5 times the plain file's
    speed while another is at 2 or more; `range_due`: an own implementation is banked and the panel was never
    read by groups;
  - `write_min`: the median minutes from the action before a candidate of 15 lines or more to its own sweep;
  - `menu`: the coverage ledger's counts (names never measured, names measured in one routine only, placements
    never measured); `panel_worse`: the banked file slower on the range panel than the
    file it replaced; `expect`: the record of expectations; `own`: while the banked file is plain, the fastest
    swept implementation of the player's own, its first sweep and the number of versions.
  - The thresholds (3 and 15 changed lines, three tenths of a band, a twentieth of the banked time, 3% on the
    panel, 1.5 and 2 times the plain file's speed, five sweeps and 1.5 times their price) describe a record and
    a measurement. None is a setting of a solution.
- `world/registry.json` `module_modes`: the built-ins `wall_spend`, `coverage_audit` and `miss_streak` are off.

### Layer 3, the registry and the adapter (this world's binding), and the operator's layer

- `world/adapter.py`: the repo archetype's stub. `world/recipe.json`: the command-world engine in worktree
  mode; the starter `/app/submission` is copied to `work/`; no WIN rule and no levels.
- `world/registry.json`: four actions (`CHECK`, `MEASURE`, `PROFILE`, `PROBE`), a cap of 2000 paid actions that
  is a guard and not a budget, a notes cap of 60,000 characters.
- `world/kernel_world.py`, the world script.
  - **Free:** reading anything, editing `work/`, `"$ASSAY" status`, `kclock`, `ktried`, `kstart`, `kmenu`,
    `kcases`.
  - **Paid and predicted:** the four actions. Before a tool run the script runs the task's own source check
    (`restricted.validate`); a refused file is an instant, paid, journaled refusal. The candidate is at the
    graded path only for the length of an action's runs; the banked best (else the starter) goes back in a
    `finally` block.
  - **The rank.** Every full sweep (`MEASURE cases=all` at the default seed, and the confirmation's sweeps)
    is a sample of its file, kept by seed; a file's time is the mean of its samples. The spread of one sweep
    is read from the run's own pairs of sweeps of one file at one seed. A candidate's gain is the banked best's
    mean minus its own at the same seed; the band is the spread over the root of the number of sweeps of the
    less-measured file. Gain above the band: the file is swept again at the main seed, then at a second seed
    (202), then on the range panel at a third (303), and banked if it is valid, has numerical headroom (worst
    NRMSE at most 95% of the task's tolerance) and its gain still stands: `NEW BEST`. Gain inside the band:
    `TIE`; when the gain is above half the band the file is swept once more and the banked best beside it in
    the same action. Below the band: `SLOWER`. The banked best itself: `REPEAT`. A file that fails its
    confirmation is `unconfirmed` and not banked. Two ties are banked after the same confirmation, if the gain
    on both seeds is not below the band: an implementation of the player's own (thirty lines of code or more)
    that ties a banked plain file (`NEW BEST: your own file at parity`), and a file that is faster on the range
    panel than the banked best, timed again beside it, by more than the panel's edge (`NEW BEST by range`).
  - **The range panel** (`world/panels/<task>.json`, copied to `range_cases.json` in the run directory): a
    second sample of the statement's range, made of what the built-in list does not hold
    (`panels/README.md`). Its check decides validity. Its time breaks ties, by an edge of 3% and at least three
    relative spreads of one sweep, and is a reading: `MEASURE cases=range` times the working file on it with
    the banked best beside it in the same action and reports the gain and the band on the panel. The panel is
    run on a tie only for a file that `cases=range` showed faster (pass 04 ran it on every tie of more than
    three lines: about ten seconds each, decisive in none of four trials). A gain on the built-in sweep that is a gross loss on the panel (slower than the banked best by
    more than a tenth and by more than twice the relative gain on the sweep) is not banked (`unconfirmed`, "far
    slower on the range"); a smaller loss is banked and named under OPEN. Nothing in a panel comes from a
    graded run.
  - **A part taken out.** A `MEASURE` whose check failed after the timing reports the tool's time as
    `last.raw_ms`, and for the full sweep `last.cut_ms`. Never ranked, never banked.
  - **`PROFILE by=range`** (new): the task's own tool on the range panel in groups, beside this run's plain
    file. A field of the built-in list that holds one or two values is an axis the list barely samples; a
    panel case with another value of it goes into that field's group (the field with more values first), and
    the cases left over are "values the built-in list holds, other sizes"; at most four groups. The plain file
    is the newest banked file of under thirty lines of code (the library call banked in the first minutes),
    timed on the same groups once and kept. Each group shows both times and their ratio. A group under 1.5
    times the plain file's speed while another is at 2 or more is named in the verdict and becomes an open
    item; the reading is `range` in the observation, `kcases` prints it, and readings are kept by file so that
    the banked file's own reading is the one that counts. It ranks nothing: a repair is banked by `MEASURE
    cases=range` and then a tie on `cases=all`.
  - **`PROFILE by=FIELD`** and **`PROBE script=NAME.py`** as in pass 03, with two changes: the first four
    `RESULT` lines of a probe are also `probe.v1` to `probe.v4`, and a failed probe leaves no readings; a
    profile or a probe taken before the banked best last changed says "OLDER than the banked best" in its
    first line.
  - **The hold file.** After every action the script writes `.assay/world_state/hold.json` for the Stop gate:
    `work`, which rises only with a raise of the banked best, and the `note` of a hold (`hold_note`), in one of
    two forms. The banked file still plain: write your design, or, once an implementation of the player's own
    has been swept, "its fastest version is exp N at X ms (down from Y at its first sweep) ... its measure is its
    own earlier sweep, not the library's time", with the order of work (remove, then settings). An implementation
    banked: (1) whatever you named and did not measure, whatever you expect of it; (2) two of the record's open
    items, turning as candidates are swept (the range never read by groups or a slow group; the floor unknown;
    the names measured in one routine only; ties to combine; first builds never built on; the panel gone
    slower); (3) "run `kstart next`". Pass 04's standing list ("every setting of every part, two at a time;
    ...") is gone: it bought 16 to 21 single setting sweeps a trial and no raise. The note also says when the
    price of a sweep rose.
  - **The clock:** an action is refused once no tool run can end 150 s before `DEADLINE_EPOCH`; a run's
    `--seconds` is cut to fit; all runs of one action together stay under 1000 s.
- `bin/ktried`: every candidate, profile and probe of the run with the reason given at the time. `bin/kclock`:
  the live clock, the price of a sweep, whether `work/candidate.py` is the banked best. `bin/kstart`: the clock,
  the session's number and a lens (none while the banked file is plain; a short instruction under twelve
  minutes); `kstart next` hands the next lens at any time. The lenses are kept by a count of `kstart`'s own
  (`lenses.json` in the runner's directory, the one thing it writes) and go in this order, then round again:
  LINE BY LINE, THE MENU ROUTINE BY ROUTINE, EVERY CALL AND THE FLOOR, THE PATHS, REOPEN, SETTINGS BY A GRID.
  `bin/kmenu`: the coverage ledger by routine. `bin/kcases`: each field's values and counts in the built-in
  list, what never varies, which values of one field come with a single value of another, the range panel
  case by case with what it holds that the list lacks, and the newest reading of the panel by groups.
- `launch.sh`, the session:
  1. writes `BRIEF.md` (the pack's brief, then the task's statement unchanged) and the two one-line prompts
     into the run directory; writes the run's registry; `assay start`; `assay hooks install` with deny
     patterns for the tool and its drivers, `/app/submission`, the world script, and a Python interpreter
     started from the player's shell.
  2. runs `python3 -m tools.eval session --player claude --model "$PLAYER_MODEL" --to-clock --resume-prompt
     RESUME.md --hold-file .assay/world_state/hold.json --last-start-seconds 240 --grace-seconds 75` once. `--hours` ends 150 s
     before the deadline, the moment the last action may start. `--max-sessions` is one per 60 s of that clock
     and at least 12 (117 for a two-hour task): the session count must never be what ends a trial; the
     last-start window, not the count, is what stops new sessions. `--pause-minutes 3` for a usage-limit pause.
  3. `assay stop`, kills any tool run or probe left, and runs the world script's `finalize`, which puts the
     banked best at the graded path and writes `final.json`. The same on TERM.
  - Interpreters, timeouts, `PATH` and the sign-in are as before: ASSAY under `/usr/bin/python3`, the tool and
    the probes under `/opt/conda/bin/python`; recipe `timeout_seconds` 1080, `ASSAY_BROKER_TIMEOUT` 1140, the
    Bash tool's limits 1200000 ms; the trial's first `PATH` entry kept, `bin/` appended; no API key anywhere,
    and the daemon, the tool and the probes are started without the player's sign-in token.
- **The stop and continue rules** are ASSAY's, changed on the arm's branch (pass 01: `6aa49ae`, `1163ac4`;
  pass 02: `ccf7111`, `ddf96d9`; pass 03: `d86179c`; pass 04: `56b8bf5`, `5d79535`). With a clock and a hold file: no stop
  ends the run before the clock's last two minutes; a `STOP:` line ends nothing; a session is kept while the
  world's `work` rises between its stops and ends after three blocks with no work between them; the runner then
  starts a fresh session with `RESUME.md`, and starts none with less than `--last-start-seconds` on the clock.
  New in pass 04: inside that window the gate does not release the running session either, and its message
  says "No fresh session follows this one"; and the clock's last seconds, in which a stop passes, are 75 and
  not the gate's own 120 (`--grace-seconds`, commit `5d79535`): a sweep that banks a new best takes about a
  minute, so that is where a raise can no longer be bought.
- `prompt/BRIEF.md`: the map from the statement's words to this run's; the four actions, the range panel,
  taking a part out, and the free commands; the banked best and the rank with its verdicts; the readings; the
  seven states to declare and how to predict; how the run ends and what to spend the clock on, in order; a
  later session (the lens first); the rules, with what the notes are for. `prompt/RESUME.md`: the prompt of a
  later session.
- `tasks/*.md`: the two tasks' statements, copied unchanged. `vendor/`: `packaging`, used only when the
  task's interpreter lacks it (it does not).

### Layer 4, the addressable states (the player's own model)

- The pack declares no state. The brief names seven to declare (`passed`, `ms`, `gain`, and `v1` to `v4` on
  `probe.v1` to `probe.v4`) and says why no more: ASSAY admits 16 and removes none. New readings the player can
  look up and predict: `range.low`, `range.high`, `range.lines`. The notes rule: the ACCOUNT under Verified
  with event ids, starting from the floor; nothing under Verified without an event id ("does not apply" and
  "no gain possible there" are not measurements); every limit and every "rejected" that rests on one sweep of
  one build under Assumed; a Plan that holds the ideas named and not yet measured.

### Layer 5, the model

- Fixed. What the harness cannot change is in the ledger (P05-26, P05-27).

## What contains no answer

The pack, the modules, the panels and the manual hold no kernel code, no constant of a solution and no
algorithm for either task. The lenses of `kstart` are ways of making a list: mark every line of the costliest
routine; write one line for every admitted name and every routine it was never measured in; list what runs
once per call and measure the floor; list the choices the file makes by a property of the input and time
each side; rebuild what one build closed; grid the settings of a part two at a time. None names a change to
make, a primitive to use or a part of the kernel to change. `kmenu` holds no list of names: it parses the
task's own `restricted.py` at run time and prints what that file admits, in that file's own groups, against
the routines of the player's own files; the player is told to read that file by the task's statement. The
pass-04 trial in which one such name paid is the reason the ledger reads by routine; the ledger does not know
that name, prints it no differently from the thirteen others of its group, and says nothing of where in a
routine a name goes. `kcases` tabulates the task's public built-in case list. The panel's cases are shapes
inside the statement's range that the public list lacks, chosen from the statement and the list's composition
in passes 00, 03 and 04, and from no grade; pass 05 adds none (P05-22). `PROFILE by=range` groups those cases
by a rule over the two public lists and sets the player's file beside the player's own first banked file.
The thresholds of the rank and of the trail describe a record and a measurement, not a candidate. Nothing was
copied from a trial: the brief states no fact about an earlier run and no number from a grade, and its example
numbers are placeholders and say so. The gate's scan finds nothing in the pack or the ASSAY diff.

## Smoke tests

Three smoke trials, 70 minutes asked and 57 minutes of player time in all. Records are under `../smoke/`;
`../fable/smoke_notes.md` has the working notes and `../fable/standin_scenario05.out` the run against the
stand-in tool. All three audits are clean: model `claude-haiku-5-5`, effort `medium`, subscription sign-in,
every paid action predicted, 0 ungated, no flag. The pack changed after each of the first two, so only smoke 3
ran the final world script, module and ledger; the brief, the prompts, `kstart` and the manual are the same
in all three.

| Smoke | Task, minutes asked | What it showed |
|---|---|---|
| 1, `kernel-masked-attention-20261130-151511` | masked, 30 (ran 26.4), the first pack of this pass | **Clean.** 47 paid actions, 47 predicted, 27 held. The first session took **the floor at minute 3.9** ("then measure the floor (a file with the routines taken out, which the brief asks for)": 8.83 ms; pass 04's trials took it at minute 41 to 88), and the last session located the cost of its own slow draft by taking the backward launches, the forward launch and the per-call table out in turn (ten timed wrong files in the smoke). First paid action at 0.5 min: the longer brief cost no clock. The trail computed every new fact with the real tool. **Defect found and fixed:** the gate's note named an outdated version of the player's own file ("its fastest version is exp 008 at 735.58 ms" while exp 010 stood at 196.78 ms: versions under thirty lines were not counted); two sessions answered that sentence and were released. Nothing of the player's own was banked (its kernels ended at 233 ms against the library call's 136.5). |
| 2, `kernel-causal-attention-20261130-154212` | causal, 30 (ran 26.3), with that fix | **Clean.** 45 paid actions, 45 predicted, 15 held. **The floor at minute 1.9** (16.94 ms). The note followed the player's own file through four versions ("exp 010 at 626.48 ms", then exp 027, 030, 042 at 70.65, 67.52 and 64.74 ms) and nobody argued with it. A fresh session wrote compiled routines in under two minutes (77.55 ms at their first sweep) and brought them to 64.74 ms against the library call's 59.86: nothing of the player's own was banked. |
| 3, `kernel-masked-attention-20261130-160857` | masked, 10 (ran 4.1), the final pack | **Clean.** 5 paid actions, 5 predicted, 1 held. The final world script, module, ledger, brief and manual end to end with the real tool: the first banking and a raise confirmed on the panel, a tie with no panel run (P05-14), two versions of the player's own file of 31 and 26 lines counted as its own ("own": exp 005 at 403.83 ms, down from 489.6), the trail with every new fact and no error, finalize and a clean ASSAY audit. Under a ten-minute clock the whole run was inside the window of its last session: the first stop came at minute 2.7, the player built two versions of its own under the hold and then answered nine blocks in a row with text, and the host ended the session at minute 4.0 (P05-15: the hold at the end is pass 04's, unchanged). |

Before the smokes, and again after each change, the pack ran on this pod against a stand-in tool through the
real ASSAY daemon, with no GPU and no model (`../fable/standin/scenario05.sh`, output in
`../fable/standin_scenario05.out`): the status's open items appearing and clearing (the range never read by
groups, the floor unknown, the names measured in one routine only, ties struck once combined, a first build
and its second build); `PROFILE by=range` on the masked task's real panel with a file that hands the head
dimensions the list lacks to a slow path (three groups on the stand-in's list, four on the real one; "RANGE:
r3 only 1.02x the plain file; best group 5.15x"), its repair, and the repair banked by range; THE FLOOR and
THE PRICE ROSE; both forms of the gate's note; `kmenu`, `kcases`, `ktried range`, `kstart` and `kstart next`
through a full round of lenses. `kmenu` was also run against the task's real `restricted.py` and the four
pass-04 records (in causal t1 it prints the name that paid in causal t2 as measured in one routine and never
in three others). `launch.sh` ran end to end on the stand-in with a scripted player (five sessions, finalize,
audit clean). ASSAY's tests for the changed manual ran under a stand-in for pytest
(`../fable/tools/minitest.py`): `test_hygiene.py`, `test_conformance.py`, `test_vocabulary.py`, all passing.

## Untested

- **Everything behind a banked implementation of the player's own, with the real player.** No smoke of this
  pass banked one: under a clock of 10 to 30 minutes the player's own routines came within 5 ms (causal) and
  97 ms (masked) of the library call and no further, as in pass 04's smokes, while every graded first session
  of five passes banked its own within 4 to 16 minutes. So these ran on the stand-in and on pass-04 records
  only: **the open items in a player's hands** (the range never read by groups, the floor unknown, the names
  measured in one routine only); **the gate's note without its standing list**, and whether a player sent to
  `kstart next` takes a lens or answers with text; **every lens**; **`kmenu` by routine** read by a player,
  which is the centre of this pass; the corrected count of expectations; THE PRICE ROSE.
- **`PROFILE by=range` with the real tool.** Its tool calls are the range panel's own (`--cases FILE` at the
  panel's seed), which every confirmation ran in all three smokes, but the action itself was bought in none.
  How long it takes on the masked panel's four groups for two files is an estimate (about a minute the first
  time, half that afterwards, from the confirmations' panel runs of 10 to 15 s).
- **Whether a repair of a slow group moves the grade.** The reading is built on the statement and on two
  passes in which such a path was never timed; the pass-02 and pass-03 files that cover more head dimensions
  were not graded better for it (P05-10 says what pass 06 does if this pass shows the same).
- **A two-hour trial**, and with it the session count, the hold at the end (unchanged from pass 04), and the
  notes rule.
- The lens rotation over a real run: six lenses and then the round again; a trial of eight sessions with
  `kstart next` inside them may come round to LINE BY LINE a second time.
- A confirmation refused for a failed second sweep, a failed second seed, the headroom rule or a gross loss on
  the panel: none came up in a smoke of this pass (the code is pass 02's and pass 04's).
- ASSAY's whole test suite: this pod has no pytest for Python 3.12. The three test files that read the manual
  ran under the stand-in and pass; the gate and runner code is unchanged since pass 04.
- The grader. Whether a confirmed file passes the hidden sweeps is unknown, and on the masked task the local
  sweep and the range panel together still do not rank this arm's files as the grade does.
