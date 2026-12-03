# kernel-bench: the pass-04 pack of the `haiku` arm

One ASSAY world for every FrontierRSI task in `/srv/rsi/public/TASKS` (`kernel-causal-attention`,
`kernel-masked-attention`). The player is Claude Code with `claude-haiku-5-5` at effort `medium`. It edits one
file in its run directory; four paid, predicted actions are the only way its code reaches the GPU; the harness
keeps the best confirmed submission at the graded path; and the run ends at its clock, not at a stop.

This pack is the pass-03 pack changed where the pass-03 records pointed. The analysis is
`../fable/ANALYSIS.md`, and the ledger of every suggestion, with its level, evidence and prediction, is
`../fable/PROPOSALS.json` (ids `P04-NN` below). In one sentence: pass 03 told a player with no idea left "do
not invent one to have one: a candidate nobody believes in is a guess", the player quoted that back as its
reason to stop in every trial, and in one trial left a three-line change it could name and did not believe in
unmeasured for nine minutes before it gave the largest gain of the trial's second hour. This player's
expectation of which change wins is near chance, and pass 03 let that expectation decide what got measured.
Pass 04 takes belief out of the decision: what can be named is measured, and when nothing can be named the
next step is a list made by enumeration, with the harness supplying the lists a count can make.

## What changed since pass 03, by layer

| Layer | Change | Ledger |
|---|---|---|
| operator (recorded under 3) | **The Stop gate's note licenses no stop.** Its third form is gone. After an implementation of the player's own is banked the note always gives the same order: whatever you have named and not measured is built and measured, whatever you expect of it; then the first item the record itself names as open; then, "if you can name nothing", a list made by enumeration and written in `work/`, "which is work and not the end of the turn". Before that: the price of a sweep and of this run's own larger builds, and the player's record of expectations when it has something to say. | P04-09 |
| operator (recorded under 3) | **The run's last session is held to the clock.** No fresh session starts in the last four minutes (as in pass 03), and the session running then is no longer released: it is held until the last 75 seconds (two changes to ASSAY's gate and runner). `kstart` gives a session that starts with under twelve minutes an instruction built from the record. | P04-10 |
| operator (recorded under 3) | **The lenses make lists by enumeration.** Line by line (with "guards against an input the statement rules out"), the menu (exhaustive, with `kmenu`; no probe as a filter, no "three most promising"), every call (new: what is paid once per call, and the sweep with all routines taken out), settings two at a time, reopen (with the record's own list of constructions swept once). The account's "farthest from its ideal" clause, "choose by shape" and the range lens are gone. | P04-11 |
| operator (recorded under 3) | The brief: the order of work (own implementation; remove before you tune; settings last and two at a time); measure what you can name whatever you expect; enumerate when you can name nothing; know your sample; always a prediction with a sign, which never decides what is measured; seven declared states in all. | P04-12 |
| 1 | The manual's section "Worlds that end at a clock": "When you have no idea, measure; do not manufacture one" is replaced by "What you can name and have not measured is open, whatever you expect of it" and "When the named ideas end, enumerate". New: remove before you tune; a first build is compared with a first build and an idea is closed by two builds that lose; ties on the gaining side are measured together; know what your sample is made of. | P04-01, P04-02 |
| 2 | `pace` rewritten: the status gives the record of the player's expectations (raises it had predicted to tie or lose; signed predictions held; bands that hold zero) and, under OPEN, what a count can establish. The yield by size, the `model` receipt line and the items "tie swept once", "no probe since", "no part taken out" are gone. | P04-04 |
| 2 | **A coverage ledger of the task's language** (`world/menu.py`, `kmenu`): the names the task's own restricted-language file admits, read at run time, against every file the run has measured. | P04-05 |
| 2 | The trail names constructions swept once that lost by little and were never built on, ties with a gain above zero to combine, and how long this run's larger candidates took to write. | P04-06 |
| 3 | An implementation of the player's own that ties the plain library call is banked ("your own file at parity"); until then the status and the gate's note follow the player's own version against its own earlier sweeps. | P04-13 |
| 3 | **A second sample of the stated range that can be measured on purpose.** The masked panel gains three cases at sizes the built-in list leaves empty; `MEASURE cases=range` times the file on the panel beside the banked best; a tie on the sweep is banked by range beyond the panel's noise (3%, was a tenth); a gain on the sweep that is a gross loss on the panel is not banked; `kcases` prints what the built-in list is made of and lacks. | P04-14, P04-21 |
| 3 | Probe readings under fixed names (`probe.v1` to `probe.v4`); a failed probe leaves no readings; a profile or probe older than the banked best says so. | P04-15 |
| 4 | The player's layer is given fixed probe readings and seven declared states, its own record of expectations in the status, and a Plan that holds open ideas only, with no dismissal attached. | P04-23 |

Considered and rejected, with the reason in the ledger: a manual rule that a prediction must name a sign
(P04-03), a block-mode demand (P04-07), a parser of the notes' Plan (P04-08), a `file=` parameter (P04-16),
another release rule (P04-17), a cold-start session (P04-18), a shorter confirmation (P04-19), a finer PROFILE
(P04-20), the panel and the sweep ranked as one total (P04-27), a higher cap of declared states in ASSAY (P04-22), a notes
contract in code (P04-24).

## The pieces, by layer

### Layer 1, the constitution (how to learn any world)

- `CONSTITUTION.md` in the arm's ASSAY clone, branch `rsi-frontier/haiku/pass-04`. The section "Worlds that end
  at a clock" (pass 00: `934b847`, `bdcd66a`; pass 01: `e9f5875`; pass 02: `d94e7fd`; pass 03: `68aa7e2`) is
  changed by commits `63b9a15` and `f37cf14`. It names no world, no action and no tool. Its habits now: hold a valid result
  first; every measurement is a prediction with a number; learn the noise, a difference inside it is a tie, and
  ties on the gaining side are measured together; change one thing and price a part by taking it out; remove
  before you tune, and vary settings two at a time; one sample is not the range, so know what your sample is
  made of; a stand-in is a model; a result that loses is a measurement of one build, a first build is compared
  with a first build, and two builds that lose close an idea; your predictions have a record; what you can name
  and have not measured is open, whatever you expect of it; when the named ideas end, enumerate; a limit is a
  conclusion; look in the record before you buy; spend the clock like the budget it is.

### Layer 2, the modules (reasoning in code over the record)

- `world/pace.py`, a pack module in advise mode, named in the registry's `modules`. It reads the journal's
  observations, the live clock, and the runner's ledger of ended sessions (`KW_SESSIONS_DIR`).
  - In every status: the live clock priced in sweeps and in this run's own larger builds; at the first status
    of a later session, RESUME CHECK; and THE RECORD: when the banked best was banked and what was swept since;
    YOUR EXPECTATIONS (how many raises of the best the player had predicted to tie or to lose; how many of its
    signed predictions held; how many predictions held zero in their band, "graded as held whichever way the
    sweep goes"); and OPEN, the items below. The line ends by saying that it counts what code can count.
  - On a receipt, near the end of the clock only: `unbanked` and `no_bank`.
- `world/menu.py`, the coverage ledger. It parses the task's `restricted.py` in the runtime for the groups of
  names it admits (module-level lists of strings, in the groups the task's file gives them) and reads every
  `exp/NNN/candidate.py` for the words used. It holds no list of its own. `bin/kmenu` prints the groups with the
  names no file of the run used; the trail carries the count.
- The trail (`kernel_world.py`, `trail`), which pace says in words and the gate's note uses:
  - `leans`: two or more files since the best moved that tied with a gain above three tenths of their band;
  - `orphans`: candidates of 15 changed lines or more that lost by under a twentieth of the banked time or tied,
    on which no later candidate was built (every ranked run records the nearest earlier file as `near`);
  - `write_min`: the median minutes from the action before a candidate of 15 lines or more to its own sweep;
  - `menu`: the coverage ledger's count; `panel_worse`: the banked file slower on the range panel than the
    file it replaced; `expect`: the record of expectations; `own`: while the banked file is plain, the fastest
    swept implementation of the player's own, its first sweep and the number of versions.
  - The thresholds (3 and 15 changed lines, three tenths of a band, a twentieth of the banked time, 3% on the
    panel) describe a record and a measurement. None is a setting of a solution.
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
    run on a tie once per file for a change of more than 3 lines, and for any file that `cases=range` showed
    faster. A gain on the built-in sweep that is a gross loss on the panel (slower than the banked best by
    more than a tenth and by more than twice the relative gain on the sweep) is not banked (`unconfirmed`, "far
    slower on the range"); a smaller loss is banked and named under OPEN. Nothing in a panel comes from a
    graded run.
  - **A part taken out.** A `MEASURE` whose check failed after the timing reports the tool's time as
    `last.raw_ms`, and for the full sweep `last.cut_ms`. Never ranked, never banked.
  - **`PROFILE by=FIELD`** and **`PROBE script=NAME.py`** as in pass 03, with two changes: the first four
    `RESULT` lines of a probe are also `probe.v1` to `probe.v4`, and a failed probe leaves no readings; a
    profile or a probe taken before the banked best last changed says "OLDER than the banked best" in its
    first line.
  - **The hold file.** After every action the script writes `.assay/world_state/hold.json` for the Stop gate:
    `work`, which rises only with a raise of the banked best, and the `note` of a hold (`hold_note`), in one of
    two forms. The banked file still plain: write your design, or, once an implementation of the player's own
    has been swept, "its fastest version is exp N at X ms (down from Y at its first sweep) ... its measure is its
    own earlier sweep, not the library's time", with the order of work (remove, then settings). An implementation
    banked: the order above.
  - **The clock:** an action is refused once no tool run can end 150 s before `DEADLINE_EPOCH`; a run's
    `--seconds` is cut to fit; all runs of one action together stay under 1000 s.
- `bin/ktried`: every candidate, profile and probe of the run with the reason given at the time. `bin/kclock`:
  the live clock, the price of a sweep, whether `work/candidate.py` is the banked best. `bin/kstart`: the clock,
  the session's number and its lens (none while the banked file is plain; a short instruction under twelve
  minutes). `bin/kmenu`: the coverage ledger. `bin/kcases`: each field's values and counts in the built-in
  list, what never varies, which values of one field come with a single value of another, and the range panel
  case by case with what it holds that the list lacks.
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
  `probe.v1` to `probe.v4`) and says why no more: ASSAY admits 16 and removes none. The notes rule: the ACCOUNT
  under Verified with event ids, including what is left of the sweep with all routines taken out; every limit
  and every "rejected" that rests on one sweep of one build under Assumed; a Plan that holds the ideas named
  and not yet measured, one line each, with no result and no "low prior" attached.

### Layer 5, the model

- Fixed. What the harness cannot change is in the ledger (P04-25, P04-26).

## What contains no answer

The pack, the modules, the panels and the manual hold no kernel code, no constant of a solution and no
algorithm for either task. The lenses of `kstart` are ways of making a list: mark every line of the costliest
loop; write one line for every admitted name the run never used; list what runs once per call; grid the
settings of each part two at a time; rebuild what one build closed. None names a change to make, a primitive
to use or a part of the kernel to change. `kmenu` holds no list of names: it parses the task's own
`restricted.py` at run time and prints what that file admits, in that file's own groups, against the words of
the player's own files; the player is told to read that file by the task's statement. `kcases` tabulates the
task's public built-in case list. The panel's cases are shapes inside the statement's range that the public
list lacks, chosen from the statement and the list's composition, and from no grade. The thresholds of the
rank and of the trail describe a record and a measurement, not a candidate. Nothing was copied from a trial:
the brief states no fact about an earlier run and no number from a grade, and its example numbers are
placeholders and say so. The gate's scan finds nothing in the pack or the ASSAY diff.

## Smoke tests

Four smoke trials, 92 minutes asked and 70 minutes of player time in all. Records are under `../smoke/`;
`../fable/smoke_notes.md` has the working notes and `../fable/standin_results.md` the runs against the stand-in
tool. All four audits are clean: model `claude-haiku-5-5`, effort `medium`, subscription sign-in, every paid
action predicted, 0 ungated, no flag. The pack changed after each of the first three, so only smoke 4 ran the
final world script, brief and manual; one constant of `launch.sh` changed after it started (the window in
which no fresh session starts went back from 480 s to 240 s, the value every graded pass-03 trial ran with),
and `launch.sh` was then run end to end on the stand-in.

| Smoke | Task, minutes asked | What it showed |
|---|---|---|
| 1, `kernel-masked-attention-20261130-053301` | masked, 25 (ran 20.6), the first pack of this pass | **Clean.** 18 paid actions, 18 predicted, 16 held. The 13-case panel confirmed the first banking in 61 s. A file of the player's own gained 5% on the built-in sweep and was banked 2.4 times slower on the panel, with the note "but slower on the range panel: 71.27 vs 29.75 ms"; the player's next action was `MEASURE cases=range` on a variant that chooses by a property of the input ("Measured on the panel first, since that is where the loss is recorded"), and three actions later a choice by length brought the panel from 69.4 to 31.4 ms with the sweep faster too. The first session was never released and raised the best twice inside the last window. **Defects found and fixed:** a gross loss on the panel was banked (now refused, P04-21); 14 of 16 predictions of gain were `0 ± B` after the brief called that honest (both texts rewritten); the gate called a 19-line file "no implementation of your own" and the player argued (the note now says what it counts); the gate's two-minute grace ended the hold with 264 s unused (`--grace-seconds`); the nearest-file bookkeeping was overwritten by a flag of the same name. |
| 2, `kernel-causal-attention-20261130-055529` | causal, 30 (ran 25.5), after those changes | **Clean.** 40 paid actions, 40 predicted, 17 held. Predictions of gain with a signed centre in 19 of 19 (6 with a band that excludes zero); exactly seven states declared; 3 of 3 probes predicted on `v1`/`v2`; no STATE_CAP. An implementation of the player's own swept at minute 4.6, followed by removals named as such before any grid of settings. A fresh session wrote compiled routines for the forward and the backward within a minute of starting and took them from 283 to 82 ms in 16 sweeps: no pass-03 smoke got that build. Held inside the last window from "I'm stopping with about 7.5 minutes on the clock": nine more sweeps. **Found:** the note still said "write that design" to that player (now it follows the player's own version against its own earlier sweeps, P04-13); the note on a file that was timed and then failed read as if a part had been taken out (reworded); in the last 2.3 minutes the player refused nine blocks in a row and the host ended the session. |
| 3, `kernel-causal-attention-20261130-062105` | causal, 25 (ran 18.5), with the own-version note | **Clean.** 27 paid actions, 27 predicted, 12 held. The gate's note carried the player's own version in 27 of 28 blocks ("its fastest version is exp 025 at 556.15 ms (down from 677.36 ms at its first sweep, over 12 versions)") and the player worked on that file in every answer. A session that started with 11 minutes left got `kstart`'s short instruction and followed it (status, `ktried -n 12`, the status searched for OPEN). 20 of 23 predictions of gain with a signed centre. **Found:** held from 7.4 minutes left, the player answered sixteen blocks with text, the host ended the session, and with no fresh session allowed in a window of eight minutes the run ended with 4.0 minutes unused (the window is four minutes again); the player's own file stayed ten times behind for twelve versions (after four versions more than twice behind, the note now points at `kmenu`). |
| 4, `kernel-masked-attention-20261130-063941` | masked, 12 (ran 5.9), the final world script, brief and manual | **Clean.** 8 paid actions, 8 predicted, 6 held. The final world script, module, brief and manual end to end with the real tool: the first banking and a raise confirmed on the 13-case panel (127.66 and 29.76 ms), seven states declared one command at a time, a signed centre in 4 of 6 predictions of gain, an implementation of the player's own swept at minute 4.0 and two more versions of it after, and the reworded note on a file that was timed and then failed ("timed, then failed its check: the time of a wrong file"). It ran with the eight-minute window: the first stop came with 6.0 minutes left, the session was held, and after two more sweeps the player answered nine blocks in a row with text and the host ended it, 4.1 minutes before the runner's clock: the second time in two smokes, and the reason the window is four minutes in the pack as shipped. |

Before the smokes, and again after each change, the pack ran on this pod against a stand-in tool and a scripted
stand-in player, with no GPU and no model (`../fable/standin/`, results in `../fable/standin_results.md`): every
new path of the banking code through the real ASSAY daemon (parity banking of an own implementation, `MEASURE
cases=range`, NEW BEST by range after it, a small loss on the panel banked and named, a gross loss refused,
the ties to combine, a construction swept once and then built on, the probe's fixed readings and a failed
probe, the player's own version followed while the banked file is plain and the sentence for one that stays
far behind), both forms of the gate's note, the module's lines, `kmenu`, `kcases`, `kstart`, and `launch.sh`
end to end (a session released after three blocks outside the window, a session held inside it for eight
blocks with "No fresh session follows this one", `--grace-seconds` in the launch record, `finalize`). `kmenu`
was also run against the task's real `restricted.py` and a pass-03 record, and `kcases` against both tasks'
real built-in lists. ASSAY's tests for the changed code ran under a stand-in for pytest
(`../fable/tools/minitest.py`): `tests/test_eval_session.py` 21 of 21 (one new test), `test_hygiene.py`,
`test_conformance.py`, `test_vocabulary.py`, `test_gate_off.py`, `test_cli_help.py`.

## Untested

- **A two-hour trial.** Every smoke ran under a clock of 12 to 30 minutes. In four passes every graded first
  session banked routines of its own within 4 to 16 minutes; no smoke of this pass did (smoke 2 came within 22
  ms of the library call). So everything that needs an implementation of the player's own in the bank is
  untested with the real player: **the second form of the gate's note** (named and unmeasured first, then a
  list by enumeration), which is the centre of this pass; **every lens of `kstart`** other than "none yet" and
  the short instruction; **`kmenu` and `kcases` run by a player** (both were run by hand against the real task
  files); the status's expectations sentence and its OPEN items (ties to combine, constructions swept once);
  the price of the player's own larger builds beside "too large for the time left" (shown once, in smoke 2,
  and not believed).
- **The range rules with a kernel of the player's own.** `MEASURE cases=range` and the panel's note ran with
  the real tool on library-level files (smoke 1). `NEW BEST by range`, the refusal of a gross loss and parity
  banking ran on the stand-in only. Whether a first block-sparse implementation of the masked task passes the
  13-case panel without a refusal is not known: its three new cases are long, and a file that falls back to
  the library call on them is not slower there than the library call it replaces, but a file that takes a
  slow path of its own there would be refused until repaired. The ledger says what pass 05 does if that
  stops a first build (P04-21).
- **The hold at the end of a two-hour run.** Three smokes showed both outcomes: work under the hold (two
  raises, nine sweeps) and a player that refuses until the host ends the session. With the window at four
  minutes the second costs what pass 03 lost every time; the first is the gain.
- The sentence for an own version that stays far behind, and the reworded note for a file timed and then
  failed, with the real player (stand-in, and smoke 4 for the code path).
- The profile and probe lines "OLDER than the banked best" with the real player.
- A confirmation refused for a failed second sweep, a failed second seed or the headroom rule: none came up
  in a smoke of this pass (the code is pass 02's).
- The session count of a two-hour run: with no licence in the note sessions should last longer than pass 03's
  five minutes; the cap is 117.
- ASSAY's whole test suite: this pod has no pytest for Python 3.12. The six test files named above ran under
  the stand-in and pass; the rest did not run.
- The grader. Whether a confirmed file passes the hidden sweeps is unknown, and on the masked task the local
  sweep has not ranked this arm's files as the grade did. The larger panel is a guess at why, made from the
  statement and the public list, and it may buy nothing.
