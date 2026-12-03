# kernel-bench: the pass-06 pack of the `haiku` arm

One ASSAY world for every FrontierRSI task in `/srv/rsi/public/TASKS` (`kernel-causal-attention`,
`kernel-masked-attention`). The player is Claude Code with `claude-haiku-5-5` at effort `medium`. It edits one
file in its run directory; four paid, predicted actions are the only way its code reaches the GPU; the harness
keeps the best confirmed submission at the graded path; and the run ends at its clock, not at a stop.

This pack is the pass-05 pack changed where the pass-05 records pointed. The analysis is
`../fable/ANALYSIS.md`, and the ledger of every suggestion, with its level, evidence and prediction, is
`../fable/PROPOSALS.json` (ids `P06-NN` below). In one sentence: pass 05 scored below pass 04 (one trial of four
in the reward band against three) because its three new mechanisms were each worked as a queue or bought for
nothing (the coverage ledger by routine: 52 to 73 placements of names a trial, most of them insertions that
changed nothing, with a count that rose as it was served; the lens on request: 20 to 31 hand-outs a trial and
few written lists; the range reading by groups: every slow group repaired and the two worst masked grades
since pass 02), while what decided the trials was the first draft and the size of the candidates. Pass 06
bounds or removes each queue, holds a reading in hand until the record shows it was worked, and adds the one
thing no reading of pass 05 asked for: another way to do the largest part, built as a new version of it.

## What changed since pass 05, by layer

| Layer | Change | Ledger |
|---|---|---|
| 1 | The manual's section "Worlds that end at a clock": the statement cuts both ways (its promises about the inputs are to be used and are written down before the design; what a construction assumes beyond them is a debt); pass 05's "second debt, of cost" is gone. An enumeration is bounded: one real trial of each thing the world offers, where the total is largest; an item put in so that nothing changes was not tried; a list that grows as it is worked is a walk. A different design starts from the account taken again and from three questions about the largest part. | P06-01 |
| 2 | **The coverage ledger's count is bounded** (`world/menu.py`, `kmenu`): the names of the task's language that no measured file held, number types left out; it only falls. `kmenu` prints each such name with the first lines of its own documentation, read at run time from the installed package. The by-routine lines (ONCE, KEPT) are a reading, not a list. | P06-03 |
| 2 | **Open items that an action clears** (`world/kernel_world.py`, `world/pace.py`): new, the age of the cuts (no routine of the player's own file taken out yet, or the parts last taken out three raises ago); a first build that lost by little is named for twenty candidates; the price line needs a doubling over eight sweeps and is no longer in the gate's note; the range items and "slower on the range panel" are gone. | P06-04 |
| 2 | The status says when a row of ten small candidates has stopped raising the best (`pace.py`, `_small_run`). | P06-05 |
| 2 | A tie by a file three lines or fewer from the new best, just after a raise of four bands, says in its receipt that those lines are not what won (`split_note`). | P06-06 |
| operator (recorded under 3) | **A reading stays in hand until the record shows it was worked** (`bin/kstart`). `kstart next` says what is missing until then; a fresh session inherits an unworked reading; one held through twelve candidates or twenty minutes is passed over. Five readings: LINE BY LINE; THE NAMES NEVER TRIED; ANOTHER WAY TO DO THE LARGEST PART (new); REOPEN; SETTINGS, BY A GRID. THE PATHS and EVERY CALL are gone. | P06-08 |
| operator (recorded under 3) | **The Stop gate's note** ends with the reading in hand (`kstart`), not with "the next lens"; it has no price line; its open items are P06-04's. | P06-09 |
| operator (recorded under 3) | **The brief**: what the statement promises about the inputs is yours to use, asked before the first draft; the order of work is own implementation, the floor and the account with a predicted cut, line by line, the names never tried once, a change of how the largest part works when small changes stop paying, settings last. `PROFILE by=range`, the "debt of speed", "rote work" and the paths paragraph are out. 31.8 to 30.1 thousand characters. | P06-10 |
| operator (recorded under 3) | A session that starts in the last twelve minutes reads nothing but `kstart` (`prompt/RESUME.md`); THE LAST MINUTES names a second sweep of a tie with a gain above zero, not a placement. | P06-11 |
| 4 | **An eighth declared state, `cut`** (`last.cut_ms`): a part taken out is predicted with a number, so the player's account of where the time goes is graded like its other beliefs. | P06-17 |

Considered and rejected, with the reason in the ledger: a rule or a refusal against predictions whose band
holds zero (P06-02), a demand for a probe after a large miss (P06-07), the account computed in code (P06-22),
taking the range code out of the world script (P06-12), another session policy or a cold-start session
(P06-13), a rank that weighs the panel (P06-14), another band or a rule for near-band ties (P06-15), a
narrower hook rule (P06-16), a notes contract in code (P06-18). Examined and left as they are: the registry,
the four actions, the rank, the confirmation and the panels (P06-21).

## The pieces, by layer

### Layer 1, the constitution (how to learn any world)

- `CONSTITUTION.md` in the arm's ASSAY clone, branch `rsi-frontier/haiku/pass-06`. The section "Worlds that end
  at a clock" (pass 00: `934b847`, `bdcd66a`; pass 01: `e9f5875`; pass 02: `d94e7fd`; pass 03: `68aa7e2`; pass
  04: `63b9a15`, `f37cf14`; pass 05: `b9e98fc`) is changed by commit `d6772e5`. It names no world, no action
  and no tool. Its habits now: hold a valid result first; every measurement is a prediction with a number;
  learn the noise, a difference inside it is a tie, and ties on the gaining side are measured together; change
  one thing, price a part by taking it out, and start the split from the floor; remove before you tune, and
  search settings with the cheapest measurement that holds many at once; one sample is not the range, the
  statement's promises are to be used and what goes beyond them is a debt; a stand-in is a model; a result
  that loses is a measurement of one build; your predictions have a record; what you can name and have not
  measured is open, whatever you expect of it; when the named ideas end, enumerate, once and where the total is
  largest, and an item put in so that nothing changes was not tried; the price of a measurement is part of
  every result; a limit is a conclusion; look in the record before you buy; spend the clock like the budget it
  is, and when small changes stop moving the total, a different design starts from the account.

### Layer 2, the modules (reasoning in code over the record)

- `world/pace.py`, a pack module in advise mode, named in the registry's `modules`. It reads the journal's
  observations, the live clock, and the runner's ledger of ended sessions (`KW_SESSIONS_DIR`).
  - In every status: the live clock priced in sweeps and in this run's own larger builds; at the first status
    of a later session, RESUME CHECK; and THE RECORD: when the banked best was banked and what was swept since;
    THE FLOOR; THE PRICE ROSE (only when a plain sweep costs twice the cheapest window of eight the run has
    seen, and twelve seconds more); YOUR EXPECTATIONS; SMALL CHANGES HAVE STOPPED PAYING (when nine of the last
    ten candidates changed three lines or fewer and none raised the best); and OPEN, the items below. The line
    ends by saying that it counts what code can count.
  - On a receipt, near the end of the clock only: `unbanked` and `no_bank`.
- `world/menu.py`, the coverage ledger. It parses the task's `restricted.py` in the runtime for the groups of
  names it admits and reads every `exp/NNN/candidate.py` routine by routine, as in pass 05. New: `open_names`,
  the names of the groups the banked file's routines are written with that no measured file ever held, without
  the names that match a pattern for number types (`TYPE_NAME`: `int8`, `float64` and their like are not
  operations); and `describe_group`, which finds, among the packages the banked file imports, the one that
  defines most of a group's names and returns for each name the first paragraph of its docstring (or the
  describing string of its decorator, or its bare signature) with the file and line. It holds no list of its
  own and names no name; the text it prints is the installed package's.
- The trail (`kernel_world.py`, `trail`), which pace says in words and the gate's note uses:
  - `leans`: two or more files since the best moved that tied with a gain above three tenths of their band and
    that no later candidate was built on;
  - `orphans`: first builds of a construction (15 changed lines or more) that lost by under a twentieth of the
    banked time or tied, that are the nearest earlier file of no later candidate, and that are no older than
    twenty candidates;
  - `account`: how many raises of the best ago a part was last taken out (a timed wrong file on the full
    sweep), raised as an open item at three, or when no such file exists since the player's own
    implementation was banked;
  - `floor`, `price_rise`, `write_min`, `expect`, `own` as in pass 05; `menu`: the bounded count;
  - the thresholds (3, 8 and 15 changed lines, three tenths of a band, a twentieth of the banked time, twenty
    candidates, three raises, eight sweeps and twice their price) describe a record and a measurement. None
    is a setting of a solution.
- `split_note` (`kernel_world.py`): on a tie by a file one to three lines from the banked best, within eight
  candidates of a raise of four bands or more, the receipt's two notes read "N line(s) from the NEW best and a
  tie: not these lines" and "exp X's +G is in what the two files share".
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
  - **`PROFILE by=range`** (pass 05) is still in the script and no longer in the brief, the open items or
    the readings (P06-12 says why the code stays).
  - **`PROFILE by=FIELD`** and **`PROBE script=NAME.py`** as in pass 03, with two changes: the first four
    `RESULT` lines of a probe are also `probe.v1` to `probe.v4`, and a failed probe leaves no readings; a
    profile or a probe taken before the banked best last changed says "OLDER than the banked best" in its
    first line.
  - **The hold file.** After every action the script writes `.assay/world_state/hold.json` for the Stop gate:
    `work`, which rises only with a raise of the banked best, and the `note` of a hold (`hold_note`), in one of
    two forms. The banked file still plain: write your design, as in pass 05. An implementation banked: (1)
    whatever you named and did not measure, whatever you expect of it; (2) two of the record's open items,
    turning as candidates are swept (the age of the cuts; the names never tried; ties to combine; first builds
    never built on), each one an action clears; (3) "the reading in hand: run `kstart`", which names it and
    what the record still lacks for it, with one closing clause: when the last ten candidates changed three
    lines or fewer and none raised the best, the next one is a larger build.
  - **The clock:** an action is refused once no tool run can end 150 s before `DEADLINE_EPOCH`; a run's
    `--seconds` is cut to fit; all runs of one action together stay under 1000 s.
- `bin/ktried`: every candidate, profile and probe of the run with the reason given at the time. `bin/kclock`:
  the live clock, the price of a sweep, whether `work/candidate.py` is the banked best. `bin/kcases`: the
  built-in list's composition and the range panel. `bin/kmenu`: the ledger above.
- `bin/kstart`: the clock, the session's number and **the reading in hand** (none while the banked file is
  plain; a short instruction under twelve minutes). Its ledger (`lenses.json` in the runner's directory, the
  one thing it writes) holds each hand-out with the number of runs and the moment at which it was made, and
  `worked` tests the record since then:

  | reading | what it makes | worked when |
  |---|---|---|
  | LINE BY LINE | a file with one line for every line of the costliest routine's loops, each marked needed or not | a file of six lines or more written in `work/` since the hand-out, and three new candidates swept (or a raise) |
  | THE NAMES NEVER TRIED | `kmenu`'s NEVER list, each name once in the costliest routine | the list is empty, or eight names shorter than at the hand-out |
  | ANOTHER WAY TO DO THE LARGEST PART | three written answers to "how could this part do less work", and the largest built as a new version of the routine | a file of three lines or more written, and one candidate of 15 changed lines or more swept |
  | REOPEN | the ideas the record closed on one build | a candidate of 8 changed lines or more swept |
  | SETTINGS, BY A GRID | one grid probe of two settings on three shapes, run twice | two probes passed |

  A reading that is not worked stays in hand: `kstart next` prints it again with what is missing, and a fresh
  session's `kstart` prints the same. One held through twelve new candidates or twenty minutes counts as
  worked ("passed over"), so that none can block the run. After the five, the first, third and fourth are
  handed again in turn and say that it is a second reading of a file that has changed.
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
  - **Session limits, unchanged and why.** `--max-sessions` stays one per 60 s of the runner's clock (117 for
    a two-hour task) so that the count never ends a trial; `--last-start-seconds 240` and `--grace-seconds 75`
    are pass 04's. Pass 05 ran six sessions in the last 26 minutes of both causal trials; a longer window was
    considered and not built (P06-13): the record's one long context in the same stall bought 76 actions for
    no raise, and a held session that answers nine blocks with text is ended by the host.
- **The stop and continue rules** are ASSAY's, changed on the arm's branch in passes 01 to 04 (commits
  `6aa49ae`, `1163ac4`, `ccf7111`, `ddf96d9`, `d86179c`, `56b8bf5`, `5d79535`) and unchanged since: with a clock
  and a hold file no stop ends the run before the clock's last 75 seconds; a session is kept while the world's
  `work` rises between its stops and ends after three blocks with no work between them; the runner then starts
  a fresh session with `RESUME.md`, and starts none in the last four minutes.
- `prompt/BRIEF.md`: the map from the statement's words to this run's; the four actions, taking a part out
  with a predicted cut, and the free commands; the banked best and the rank with its verdicts; what the
  statement promises and what it does not; the readings; the eight states to declare and how to predict; how
  the run ends and what to spend the clock on, in order; a later session; the rules, with what the notes are
  for. `prompt/RESUME.md`: the prompt of a later session.
- `tasks/*.md`: the two tasks' statements, copied unchanged. `vendor/`: `packaging`, used only when the
  task's interpreter lacks it (it does not).

### Layer 4, the addressable states (the player's own model)

- The pack declares no state. The brief names eight to declare (`passed`, `ms`, `gain`, `cut`, and `v1` to
  `v4` on `probe.v1` to `probe.v4`) and says why no more: ASSAY admits 16 and removes none. `cut` is new: a
  part taken out is predicted before it is bought (`ch passed = False; ch cut = 9 ± 3`), so the account of
  where the time goes, the model every later choice rests on, is a graded prediction. The notes rule is pass
  05's: the ACCOUNT under Verified with event ids, starting from the floor; every limit and every "rejected"
  that rests on one sweep of one build under Assumed; a Plan that holds the ideas named and not yet measured.

### Layer 5, the model

- Fixed. What the harness cannot change is in the ledger (P06-19, P06-20).

## What contains no answer

The pack, the modules, the panels and the manual hold no kernel code, no constant of a solution and no
algorithm for either task. The readings of `kstart` are ways of making a list: mark every line of the
costliest routine; place each name the language admits and the run never used, once; write three ways the
largest part could do less work and build one; rebuild what one build closed; grid the settings of a part.
The third reading asks three questions that hold for any routine of any program (what does it compute that
another routine also computes; what does the statement promise that it does not use; what does it do at a
finer grain than the result needs) and names no technique, no data structure and no part of a kernel.
`kmenu` holds no list of names: it parses the task's own `restricted.py` at run time and prints what that file
admits, in that file's own groups, against the player's own files; the documentation it prints beside a name
is the first paragraph of that name's docstring in the installed package, found through the imports of the
player's own banked file, the same for every name and with nothing added. The statement tells the player to
read that file, and the brief has always named the installed packages' docstrings as its documentation. The
pattern that leaves number types out of the count names a kind of word (`int`, `float` and a width), not a
choice. `kcases` tabulates the task's public built-in case list. The panels are pass 04's. The thresholds of
the rank, of the trail and of `worked` describe a record and a measurement, not a candidate. Nothing was
copied from a trial: the brief states no fact about an earlier run and no number from a grade, and its
example numbers are placeholders and say so. The gate's scan finds nothing in the pack or the ASSAY diff.

## Smoke tests

One smoke trial, 30 minutes asked and 24.7 minutes of player time. Its record is under `../smoke/`;
`../fable/smoke_notes.md` has the working notes and `../fable/standin_scenario06.out` the run against the
stand-in tool. The audit is clean: model `claude-haiku-5-5`, effort `medium`, subscription sign-in, every paid
action predicted, 0 ungated, no flag. It ran the final pack.

| Smoke | Task, minutes asked | What it showed |
|---|---|---|
| 1, `kernel-masked-attention-20261201-005146` | masked, 30 (ran 24.7), the final pack | **Clean.** 39 paid actions, 39 predicted, 26 held, six sessions. **The eighth state:** all eight declared in 20 seconds, and e4 predicted `ch passed = False; ch cut = 120 ± 25` for a part taken out, graded held (128.24 ms): the first predicted cut of the arm (P06-17). **The brief:** first paid action at 0.5 min; the player read the tool's input maker before its first file, as the new sentence asks, and wrote no list of promises (P06-10). **The last minutes:** sessions 5 and 6 (10.1 and 6.8 minutes left) got the new text from `kstart` and read neither the brief nor the manual (P06-11). The world script, the module, the ledger, `kmenu` (seven runs) and `kstart` (ten runs) ran with the real tool without error; finalize and the ASSAY audit were clean. **Nothing of the player's own was banked** (library call 136.5 ms; the player's files 649 to 302 ms over thirteen versions, a first compiled routine at minute 9.7 after the gate's note pointed at the task's language), so no reading was handed and no NEVER list was printed. |

Before the smoke, and again after each change, the pack ran on this pod against a stand-in tool through the
real ASSAY daemon, with no GPU and no model (`../fable/standin/scenario06.sh`, output in
`../fable/standin_scenario06.out`): the new open items appearing and clearing (no routine of the player's own
taken out; the cuts three raises old; the names under NEVER, with number types left out and the count
falling to zero; a first build named and then aged out after twenty candidates); no range item and no price
line in any note; the eighth state grading a predicted cut; a reading handed, held ("IN HAND, NOT DONE: no
written list yet ..."), worked and followed by the next, for all five readings, with one passed over after
twelve candidates; the receipt of a tie two lines from a new best ("not these lines" / "exp 011's +4.94 is in
what the two files share"); and SMALL CHANGES HAVE STOPPED PAYING after ten small candidates. `kmenu` and
`kstart` were also run against the task's real `restricted.py`, the real installed packages and copies of
pass-05 records: at minute 14 of a masked run `kmenu` prints 16 names under NEVER, each with the first
paragraph of its docstring and its file and line, in 0.4 s; at the end of that run, none. `launch.sh` ran end
to end on the stand-in with a scripted player (five sessions, finalize, audit clean). ASSAY's tests for the
changed manual ran under a stand-in for pytest (`../fable/tools/minitest.py`): `test_hygiene.py`,
`test_conformance.py`, `test_vocabulary.py`, all passing.

## Untested

- **Everything behind a banked implementation of the player's own, with the real player.** The smoke of this
  pass banked none, as no smoke of passes 04 and 05 did: under a clock of half an hour the player stops at
  minute 4, drafts at the library level and is released every two to three minutes, while every graded first
  session of five passes banked its own implementation within 4 to 16 minutes. A second smoke under the same
  clock was not bought for that reason. So these ran on the stand-in and on pass-05 records only: **a reading
  held in hand** (whether a real player writes the list it asks for, or answers "NOT DONE" with text until the
  session is released and a fresh one inherits it); **the new reading**, ANOTHER WAY TO DO THE LARGEST PART,
  which is the centre of this pass; **`kmenu`'s NEVER list with its documentation** in a player's hands; the
  account item; the SMALL CHANGES line; the tie note.
- **Whether the brief's sentence on the statement's promises changes a first draft.** The smoke's player read
  the input maker and wrote no promises down; its drafts under that clock say nothing about a two-hour first
  session.
- **A two-hour trial**, and with it the pass-over of a reading after twenty minutes, the second round of
  readings, and the session count (unchanged from pass 05).
- The stricter price line (a doubling over eight sweeps): the stand-in scenario of pass 05 that raised it at
  1.5 times was not rerun at twice.
- A confirmation refused for a failed second sweep, a failed second seed, the headroom rule or a gross loss on
  the panel: none came up in the smoke (the code is pass 02's and pass 04's).
- ASSAY's whole test suite: this pod has no pytest for Python 3.12. The three test files that read the manual
  ran under the stand-in and pass; the gate and runner code is unchanged since pass 04.
- The grader. Whether a confirmed file passes the hidden sweeps is unknown; over this arm's valid files the
  grade is 2.47 (causal) and 2.78 (masked) times the local time, within 2 and 5 percent.
