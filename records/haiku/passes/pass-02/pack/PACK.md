# kernel-bench: the pass-02 pack of the `haiku` arm

One ASSAY world for every FrontierRSI task in `/srv/rsi/public/TASKS` (`kernel-causal-attention`,
`kernel-masked-attention`). The player is Claude Code with `claude-haiku-5-5` at effort `medium`. It edits one
file in its run directory; four paid, predicted actions are the only way its code reaches the GPU; the harness
keeps the best confirmed submission at the graded path; and the run ends at its clock, not at a stop.

This pack is the pass-01 pack changed where the pass-01 records pointed. The analysis is
`../fable/ANALYSIS.md`, and the ledger of every suggestion, with its level, evidence and prediction, is
`../fable/PROPOSALS.json` (ids `P02-NN` below). In one sentence: pass 01 closed the stop (all four trials ran
to the clock and were valid, 80 to 90% of best), and the player then stopped searching instead: after the
first 15 to 70 minutes it bought one-line changes ranked below the noise, results an earlier session already
held, and whatever was cheapest when the Stop gate held it, while the harness's own status line said that
nothing was missing.

## What changed since pass 01, by layer

| Layer | Change | Ledger |
|---|---|---|
| operator (recorded under 3) | The Stop gate's clock rule reads a hold file the world keeps: a held session is kept while the world's count of **work** rises (a raise of the banked best, a candidate at least 15 changed lines from every file already swept, swept for the first time, such a candidate split by PROFILE) and ends after three blocks with no work between them, whatever was bought. The block is the clock, one sentence, and the world's note: the record's own counts since the best moved, the price of a build in this run, the newest loser that was never split. | P02-08 |
| operator (recorded under 3) | One clock for the status, `kclock` and the gate (the runner ends when the last action may start; the gate prints tenths of a minute); no session is started in the last two minutes; every gate decision is kept in `stop_gate.log.jsonl`. | P02-09 |
| operator (recorded under 3) | The brief and the resume prompt: a later session reads the banked file first, writes its own list, checks it with `ktried`, and only then opens the notes; what the clock is for as the run goes on; two versions are compared on a part of the sweep with the tool, not by a probe. | P02-16 |
| 1 | The manual's section "Worlds that end at a clock": a difference inside the spread is a tie; a result that loses is a measurement of one build, not of its idea; the prediction prices the purchase; look in the record before you buy; the price of a build is in the record. | P02-01 |
| 2 | `pace` rewritten: the status line THE RECORD SINCE THE BEST MOVED gives counts and, under OPEN, what they leave open; it never says that nothing is missing. Receipt lines `bets`, `settings`, `model`. | P02-03, P02-04 |
| 2 | The built-in `miss_streak` is off in this world. | P02-06 |
| 3 | The rank knows its noise: samples per file and seed, a spread read from the run's own pairs of sweeps, a band, and the verdicts NEW BEST, TIE, SLOWER and REPEAT. A gain above the band is swept once more, then at a second seed, then on the range panel. | P02-10 |
| 3 | `PROFILE` of a file that is not the banked best shows each group beside the banked best's. | P02-11 |
| 3 | `ktried`: what the run has measured and why, from the journal; `runs.tsv` with minute, gain, rank and `same_as`. | P02-12 |
| 3 | The range panel is timed (`last.panel_ms`, `best.panel_ms`); it still decides only validity. | P02-13 |
| 3 | No levels in the recipe (no "level complete; notes archived" message); notes cap 40,000 characters. | P02-14 |
| 3 | `PROBE` reads names up to 48 characters and twelve readings, and says when a RESULT line was not read. | P02-15 |
| 4 | Readings for the player's own model: `last.gain` (like with like), `last.band`, `last.rank`, `last.note`, `last.note2`, `last.panel_ms`, `price.spread_ms`, `best.sweeps`. The player still declares its own states. | P02-22 |

Considered and rejected, with the reason in the ledger: a new notes contract in the manual (P02-02), a
block-mode demand before a purchase predicted to lose (P02-05), a module that quotes the notes' Plan (P02-07),
a longer hold (P02-17), a rank that mixes the sweep with other shapes, or telling the player anything from a
grade (P02-18), refusing a file swept before (P02-19), a finer PROFILE (P02-20), hiding the notes from later
sessions (P02-21), states declared for the player (P02-23).

## The pieces, by layer

### Layer 1, the constitution (how to learn any world)

- `CONSTITUTION.md` in the arm's ASSAY clone, branch `rsi-frontier/haiku/pass-02`. The section "Worlds that
  end at a clock" (pass 00: commits `934b847`, `bdcd66a`; pass 01: `e9f5875`) is extended by commit `d94e7fd`.
  It names no world, no action and no tool. Its habits now: hold a valid result first; every measurement is a
  prediction with a number; learn the noise, and a difference inside it is a tie; change one thing and compare
  like with like; one sample is not the range; a stand-in is a model; a result that loses is a measurement of
  one build, not of its idea; the prediction prices the purchase; look in the record before you buy; spend the
  clock like the budget it is, with the price of a build read from the record.

### Layer 2, the modules (reasoning in code over the record)

- `world/pace.py`, a pack module in advise mode, named in the registry's `modules`. It reads the journal's
  observations and grades, the live clock, and the runner's ledger of ended sessions (`KW_SESSIONS_DIR`).
  - In every status: the live clock priced in sweeps and in builds ("a candidate of a different construction
    has reached its first full sweep a median of M min after the sweep before it in this run"); at the first
    status of a later session, RESUME CHECK, which quotes the earlier session's verdict and gives the fresh
    reader its order of reading; and THE RECORD SINCE THE BEST MOVED: how long ago and how many actions, the
    new candidates and how many were within 3 lines of a file already swept or at least 15 lines from every
    one of them, the ties, the sweeps of files swept before, the run's spread. Under OPEN it lists what those counts leave open: the
    settings are spent (six of the newest eight new candidates within 3 lines of a file already swept, none above the band); no
    candidate since the best moved; the newest different construction that lost was never split; sweeps of
    files swept before; candidates bought on a predicted loss; no split ever; no timed case list of the
    player's own; a banked file slower on the range panel than the one it replaced. The line ends by saying
    that it counts what code can count and that a short list is not a finding that nothing is left.
  - On a receipt, every fifth paid action while a pattern holds: `bets` (predictions that hold either way, or
    predictions of a loss), `settings`, `model` (predictions of gain that keep missing), and near the end of
    the clock `unbanked` and `no_bank`. A receipt line is computed before its action runs.
  - The thresholds (3 and 15 lines, six of eight, three of six, every fifth action) are the module's own,
    about the shape of a record. None is a setting of a solution.
- `world/registry.json` `module_modes`: the built-ins `wall_spend`, `coverage_audit` and `miss_streak` are off.

### Layer 3, the registry and the adapter (this world's binding), and the operator's layer

- `world/adapter.py`: the repo archetype's stub. `world/recipe.json`: the command-world engine in worktree
  mode; the starter `/app/submission` is copied to `work/`; no WIN rule and no levels.
- `world/registry.json`: four actions (`CHECK`, `MEASURE`, `PROFILE`, `PROBE`), a cap of 2000 paid actions that
  is a guard and not a budget, a notes cap of 40,000 characters.
- `world/kernel_world.py`, the world script.
  - **Free:** reading anything, editing `work/`, `"$ASSAY" status`, `kclock`, `ktried`.
  - **Paid and predicted:** the four actions. Before a tool run the script runs the task's own source check
    (`restricted.validate`); a refused file is an instant, paid, journaled refusal. The candidate is at the
    graded path only for the length of an action's runs; the banked best (else the starter) goes back in a
    `finally` block.
  - **The rank.** Every full sweep (`MEASURE cases=all` at the default seed, and the confirmation's sweeps)
    is a sample of its file, kept by seed; a file's time is the mean of its samples. The spread of one sweep
    is the 80th percentile of the newest twelve relative differences between two sweeps of one file at one
    seed, times the banked time, and never under 0.3% of it. A candidate's gain is the banked best's mean
    minus its own at the same seed; the band is the spread over the root of the number of sweeps of the
    less-measured file. Gain above the band: the file is swept again at the main seed, then at a second seed
    (202), then on the range panel at a third (303), and banked if it is valid, has numerical headroom (worst
    NRMSE at most 95% of the task's tolerance) and its gain still stands on both seeds: `NEW BEST`. Gain
    inside the band: `TIE`; nothing is banked; a second sweep of a tied file runs the banked best beside it.
    Below the band: `SLOWER`. The banked best itself: `REPEAT`, which adds a sample to its mean. A file that
    fails its confirmation is `unconfirmed` and not banked.
  - **The range panel** (`world/panels/<task>.json`, unchanged from pass 01): seven small cases per task at
    boundaries the task's statement names, in shapes the built-in list does not hold. It is run timed; its
    check decides validity (with the untimed check as the last word if the timed run fails) and its time is a
    reading.
  - **`PROFILE by=FIELD`:** the timed sweep in at most four groups of the built-in cases; for a file that is
    not the banked best, each group beside the banked best's time for it (from the record, else timed in the
    same action). **`PROBE script=NAME.py`:** a script of the player's own, kept with its output; `RESULT
    name=number` lines become readings.
  - **Novelty.** A candidate's `novel` is its distance in changed lines to the nearest file the run has already
    swept in full, the banked best among them: a file a hundred lines from the banked best and two from an
    earlier candidate is a setting of that candidate, not a new construction.
  - **The trail and the hold file.** After every action the script counts the stretch since the best moved
    (`trail`, one line of JSON in the observation, which the module says in words) and writes
    `.assay/world_state/hold.json` for the Stop gate: `work`, and the `note` of a hold.
  - **The clock:** an action is refused once no tool run can end 150 s before `DEADLINE_EPOCH`; a run's
    `--seconds` is cut to fit; all runs of one action together stay under 1000 s.
  - **The observation:** `last.*`, `best.*`, `price.*` (with `spread_ms`), `profile.*`, `probe.*`, `trail`.
    `runs.tsv` lists every run of every session with its minute, gain, rank and the earlier run of the same
    file.
- `bin/ktried`: every candidate, profile and probe of the run with the reason given at the time, read from
  the journal. `bin/kclock`: the live clock, the price of a sweep, whether `work/candidate.py` is the banked
  best.
- `launch.sh`, the session:
  1. writes `BRIEF.md` (the pack's brief, then the task's statement unchanged) and the two one-line prompts
     into the run directory; writes the run's registry; `assay start`; `assay hooks install` with deny
     patterns for the tool and its drivers, `/app/submission`, the world script, and a Python interpreter
     started from the player's shell.
  2. runs `python3 -m tools.eval session --player claude --model "$PLAYER_MODEL" --to-clock --resume-prompt
     RESUME.md --hold-file .assay/world_state/hold.json` once. `--hours` ends 150 s before the deadline, the
     moment the last action may start. `--max-sessions` is one per 60 s of that clock and at least 12 (117
     for a two-hour task): the session count must never be what ends a trial, and under the new rule a
     session that does no work ends after three blocks. `--pause-minutes 3` for a usage-limit pause.
  3. `assay stop`, kills any tool run or probe left, and runs the world script's `finalize`, which puts the
     banked best at the graded path and writes `final.json`. The same on TERM.
  - Interpreters, timeouts, `PATH` and the sign-in are as in pass 01: ASSAY under `/usr/bin/python3`, the tool
    and the probes under `/opt/conda/bin/python`; recipe `timeout_seconds` 1080, `ASSAY_BROKER_TIMEOUT` 1140,
    the Bash tool's limits 1200000 ms; the trial's first `PATH` entry kept, `bin/` appended; no API key
    anywhere, and the daemon, the tool and the probes are started without the player's sign-in token.
- **The stop and continue rules** are ASSAY's, changed on the arm's branch (pass 01: `6aa49ae`, `1163ac4`;
  pass 02: `ccf7111`, `ddf96d9`). With a clock and a hold file: no stop ends the run before the clock's last
  two minutes; a `STOP:` line ends nothing; a session is kept while the world's `work` rises between its stops
  and ends after three blocks with no work between them; the runner then starts a fresh session with
  `RESUME.md`, and starts none inside the last two minutes. Without a hold file the pass-01 rule stands, and
  without a clock the 1.5.1 rule.
- `prompt/BRIEF.md`: the map from the statement's words to this run's; the four actions and `ktried`; the
  banked best and the rank with its verdicts; the readings; an example of declaring and predicting with
  placeholder numbers; how the run ends and what the clock is for; the order of reading for a later session;
  the rules, with what the notes are for.
- `tasks/*.md`: the two tasks' statements, copied unchanged. `vendor/`: `packaging`, used only when the
  task's interpreter lacks it (it does not).

### Layer 4, the addressable states (the player's own model)

- The pack declares no state. It offers the readings named above; the brief's example declares `passed`, `ms`
  and `gain`; the notes rule puts a verdict that rests on one sweep under Assumed.

### Layer 5, the model

- Fixed. What the harness cannot change is in the ledger (P02-25, P02-26).

## What contains no answer

The pack, the module, the panels and the manual hold no kernel code, no constant of a solution and no
algorithm for either task. The thresholds of the rank and of the module (the quantile of the spread, 3 and 15
changed lines, six of eight) describe a record and a measurement, not a candidate. "A different construction"
is said in those words and no further: what is computed where, how the work is cut up, what is not done at
all. Nothing was copied from a trial: the brief states no fact about an earlier run and no number from a
grade, and its example numbers are placeholders and say so. The gate's scan finds nothing in the pack or the
ASSAY diff.

## Smoke tests

Five smoke trials, 87 minutes asked and 68 minutes of player time in all (17.6 + 15.6 + 21.1 + 5.6 + 8.3).
Records are under `../smoke/`; `../fable/smoke_notes.md` has the working notes. All five audits are clean: model
`claude-haiku-5-5`, effort `medium`, subscription sign-in, every paid action predicted, 0 ungated, no flag.

| Smoke | Task, minutes asked | What it showed |
|---|---|---|
| 1, `kernel-masked-attention-20261129-100852` | masked, 20 (ran 17.6), the first pack of this pass | **Clean.** 25 paid actions, 25 predicted, 14 held. The new pieces with the real tool and player: the verdicts `first`, REPEAT, TIE ("it's a tie and nothing is banked"), SLOWER and NEW BEST (136.5 to 52.83 ms, then a gain of +0.54 above a band of 0.46); two losers profiled beside the banked best ("The brief says to profile a loss before closing the idea"); the timed panel in three confirmations; the gate with the hold file (12 blocks, 3 releases after three blocks with no work, no block answered by a repeat; "The gate is right that I stopped early, so I'll try one construction change"); every later session read the banked file before the notes file, wrote a list of its own and ran `ktried`, and the second one's list led to a 153-line candidate banked 2.5 minutes after it began; no "notes archived", no `miss_streak`. **Defects found and fixed:** the spread counted a pair of sweeps at two seeds, which differ by more than noise on this task (the band grew from 0.46 to 0.65); a prediction of `gain` on a repeat was ungradable; `last.note` was too long for a receipt; two sessions started inside the clock's last two minutes. |
| 2, `kernel-causal-attention-20261129-103309` | causal, 20 (ran 15.6) | **Clean.** 17 paid actions, 17 predicted, 10 held. The confirmation with a second sweep at the main seed (49 to 50 s a banking); a loser profiled with the banked best's groups timed in the same action; no session started in the last two minutes. **It showed the risk the ledger names for this pass (P02-08):** with a 15-minute clock the player would not start a build ("a Triton kernel cannot be written, checked and swept in about 4.9 minutes"), answered the gate's note by writing a plan into its notes, and sessions 3 to 8 were released after about a minute each with two paid actions between them. Changed: the note asks for the candidate alone, names a plan, a probe and a report as not what the minutes are for, and says what a build costs; the brief says the same; the spread's floor went from 0.3% to 0.5%. |
| 3, `kernel-causal-attention-20261129-105100` | causal, 25 (ran 21.1), the pack after those changes | **Clean.** 35 paid actions, 35 predicted, 25 held. At 2.5 min the player declined a build "with about 19 minutes left"; after the first block, "The gate is right that a candidate is the next step ... I'll write it into `work/candidate.py` now", and a 132-line candidate passed CHECK on the first try at 3.7 min. Five sessions of 9.2 to 1.8 minutes, each buying 2 to 17 actions and each measuring a different construction, seven losers profiled beside the banked best, two ties, nothing banked on noise; 18 blocks, 4 releases. All of the constructions lost in 21 minutes and the banked best stayed the library call. **Defects found and fixed:** every setting of the losing 131-line design was flagged "never split" and its profile counted as work, because novelty was measured against the banked best alone (now against every file already swept); the status prints the notes, so a later session that ran it first had read them before the code (the banked file and the reader's own list now come before the status). |
| 4, `kernel-masked-attention-20261129-111654` | masked, 10 (ran 5.6), the final world script and module | **Clean.** 11 paid actions, 11 predicted, 7 held. A sanity run of the final code with the real tool: `novel` in runs.tsv (2, 4, 9, 6 lines from the nearest swept file); candidates and a profile of that size raised no work, and the session was released after three blocks. |
| 5, `kernel-masked-attention-20261129-112249` | masked, 12 (ran 8.3), the final pack | **Clean.** 15 paid actions, 15 predicted, 7 held. The final order of reading: "step 1 of \"A later session\": I read `best/candidate.py` from its first line before running status", a list "written before status/ktried", then the status, `kclock` and `ktried`. The later session declined a build with four minutes left, was held, and wrote one. |

Before the smokes, and again after each change, the pack ran on this pod against a stand-in tool with a set
spread between sweeps and a scripted stand-in player, with no GPU and no model (`../fable/standin/`): every
action through the real ASSAY daemon (the first banking, ties, a tie measured again with the banked best
beside it, a new best, a slower candidate of a different construction and its profile beside the banked best,
a repeat of the banked best, the probe parser, the timed panel), the module's lines (the priced clock, the
build price, RESUME CHECK, the counts and OPEN, `bets`, `model`), `ktried`, and `launch.sh` end to end (a
declared stop, a session released after three blocks answered with a repeat and a tie, a session kept for a
30-line candidate and for its profile, the relaunch with the resume prompt, `finalize` 147 s before the
deadline). ASSAY's own tests for the changed code ran under a stand-in for pytest, which this pod lacks
(`../fable/tools/minitest.py`): `tests/test_eval_session.py` 19 of 19 (two new tests), `test_hygiene.py`,
`test_conformance.py`, `test_vocabulary.py`, `test_gate_off.py`, `test_cli_help.py`.

## Untested

- A full two-hour trial, and above all its second hour: the plateau this pack is built for begins after the
  longest smoke ends. In no smoke did a candidate of the player's own routines beat the library call on the
  causal task (in pass 01 it did by minute 6), so the smokes show the search this pack asks for and not what it
  finds. How often a held or a fresh session writes a different construction after minute 40, and whether any
  of them wins, is for the graded pass.
- The module's `settings` item and line, and its `model` line, with the real player: no smoke ran six
  one-line candidates in a row. They ran against the stand-in.
- A tie resolved by a repeat with the real tool (the banked best swept beside the candidate), and the
  refusals of the confirmation (a failed second sweep, second seed or panel; the headroom rule): none came up
  in a smoke. The fallback from the timed panel to the untimed check ran nowhere but in reading the code.
- A PROFILE of a loser that wins a group, and what the player does with it: thirteen losers were profiled in the
  smokes and none won a group by more than the noise.
- A timed case list of the player's own, and the note for a banked file that is slower on the range panel.
- The session count of a two-hour run under the new release rule (more and shorter sessions than pass 01 are
  expected; the cap is 117).
- The reserve at the end of a long run with a tool run in flight, and the trap that finalizes on TERM.
- ASSAY's whole test suite: this pod has no pytest for Python 3.12. The six test files named above ran under
  the stand-in and pass; the rest did not run.
- The grader. Whether a confirmed file passes the hidden sweeps is unknown, and on the masked task the local
  sweep has not ranked this arm's files as the grade did.
