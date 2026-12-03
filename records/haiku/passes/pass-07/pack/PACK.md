# kernel-bench: the pass-07 pack of the `haiku` arm

One ASSAY world for every FrontierRSI task in `/srv/rsi/public/TASKS` (`kernel-causal-attention`,
`kernel-masked-attention`). The player is Claude Code with `claude-haiku-5-5` at effort `medium`. It edits one
file in its run directory; four paid, predicted actions are the only way its code reaches the GPU; the harness
keeps the best confirmed submission at the graded path; and the run ends at its clock, not at a stop.

This pack is the pass-06 pack changed where the pass-06 records pointed. The analysis is
`../fable/ANALYSIS.md`, and the ledger of every suggestion, with its level, evidence and prediction, is
`../fable/PROPOSALS.json` (ids `P07-NN` below). In one sentence: pass 06 scored a mean reward of 0.004 (both
causal trials stalled at 46.4 and 47.0 ms, one masked trial at the foot of the band, one masked trial graded
invalid) because the harness's instruments misled (a floor 9.7 ms too high repeated in every status of one
trial; accounts that left out their largest part in both masked trials; a comparison value the banked file's
own later sweeps did not reach), because its two counts were served again (every compiler-fact name of the
coverage ledger closed by one use that could not matter; the readings handed 11 to 17 times a trial and met
with builds made to be counted), because the release rule started a fresh session every four minutes of a
plateau (9 to 14 sessions a trial), and because the confirmation's second sample was no larger than the
built-in list (the invalid file had been given a buffer that grows with batch, heads and the square of the
length). Pass 07 adds no demand: it repairs the instruments, removes the two counts, keeps a working session,
and checks a file at the largest size before it is banked.

## What changed since pass 06, by layer

| Layer | Change | Ledger |
|---|---|---|
| 1 | The manual's section "Worlds that end at a clock": the floor is taken on the result itself, with nothing else changed, and the parts must add up to the total minus the floor (a sum above it means the floor is not one; a sum far below it leaves a remainder, a part like the others); a fact the statement states is a promise and not an assumption; what a construction adds grows with the input, and its law of growth is measured at the largest input of the range; settings are searched again after a rebuild; a small change that costs far more than its size is a lead; an enumeration is not a count to empty; a change is priced by its part times the share of the inputs it applies to. | P07-01 |
| 2 | **The parts against the work** (`world/kernel_world.py` trail `parts`, `world/pace.py`): the cuts of single parts over the last three raises, set against the banked time minus the floor. Above 1.2 times the work: the floor is named as not a floor. Below 0.75 of it: the remainder is named, in milliseconds, as a part to take out. Both are open items an action clears. | P07-03 |
| 2 | **A surprise nobody looked into**: the newest edit of three lines or fewer that lost five bands and 3% of the banked time, with no probe and no cut after it, is an open item with its experiment number. | P07-04 |
| 2 | **Settings of an older structure**: a raise of fifteen changed lines banked with no probe since is an open item. | P07-05 |
| 2 | The expectations sentence says only what the counts show (a raise is "unforeseen" only when its gain was predicted at zero or below; no "what you expect has not been a guide") and is out of the gate's note. SMALL CHANGES names the open items, not "a larger build". | P07-06 |
| 2 | **`kmenu` is a reference** (`bin/kmenu`, `world/menu.py`): nothing counts the names off, no reading and no gate item waits for them. Its text says how a name is tried (facts for the compiler together, on the loop values of the costliest routine). Its documentation is read from the package that defines most of the whole group. | P07-07 |
| 3 | **The scale list** (`world/panels/<task>.scale.json`, `scale_cases.json` in the run): the joint corner of the statement's range. A file of the player's own is run on it untimed the first time it passes a full sweep (and again, after a failed reading, when it is rebuilt) and at every confirmation; `CHECK cases=scale`; a rise of peak memory of a tenth at a banking is said in the receipt. | P07-10 |
| 3 | **The rank's comparison value**: the mean of a file's newest four sweeps; the banked best is swept again beside a near candidate every eight candidates or while it has fewer than three sweeps. | P07-11 |
| 3 | The range panel's untimed check comes first in a confirmation until an own file has passed it; `CHECK cases=range` is named in the brief. | P07-12 |
| 3 | `ktried` lists builds that did not run, searches the whole reason, prints every reading of a probe, and shows the newest 60 lines by default. | P07-13 |
| operator (recorded under 3) | **The readings** (`bin/kstart`): five, handed once each, promises first: WHAT THE STATEMENT PROMISES (new); WHERE THE TIME IS, AND THE LARGEST PART LINE BY LINE (the floor on the player's own file, the remainder); SETTINGS, BY A GRID; ANOTHER WAY TO DO THE LARGEST PART; REOPEN. No rotation: a reading comes again only when the banked file has changed (settings after a rebuild, the account after three raises or fifteen changed lines, another way after fifteen changed lines); otherwise `kstart` prints NONE IN HAND and what the record holds open. The tests of "worked" count written lists and measurements, never the lines of a build. THE NAMES NEVER TRIED is gone. | P07-16 |
| operator (recorded under 3) | **The session policy** (`hold.json`'s `work`): a session younger than twenty minutes is kept while it buys new measurements, raise or no raise; three stops in a row with nothing bought still end it; after twenty minutes the pass-02 rule (raises) applies. A session that starts in the last twelve minutes gets a card with the command forms. `launch.sh` and the arm's Stop gate are unchanged. | P07-17 |
| operator (recorded under 3) | **The Stop gate's note**: item (1) (what was named and not measured), two open items an action clears, and the `kstart` pointer. The fixed closing sentence, the expectations sentence and the `kmenu` item are gone. | P07-18 |
| operator (recorded under 3) | **The brief**: a stated fact is a promise, not an assumption, written at the top of the first file; sizes are the commonest debt; the floor on a copy of the player's own file, the parts add up, the remainder is a part; settings by a grid and again after every rebuild; look before the next edit when a result is far from its prediction; price a build; `CHECK cases=range` before a new file's sweep; `kmenu` as a reference; a later session reads the lists in `work/`. 30.1 to 31.7 thousand characters. | P07-19 |
| 4 | **A ninth declared state, `raw`** (`last.raw_ms`): the time of a wrong file, beside `cut`. The notes' ACCOUNT lists the floor, each routine and the remainder. | P07-22 |

Considered and rejected, with the reason in the ledger: a demand for a probe after a large miss (P07-02), the
account computed from named parts (P07-08), a module that prices a build (P07-09), more seeds at confirmation
or a fallback from late raises (P07-14), a cold second draft by a fresh session (P07-20), a wider last-start
window (P07-21), a Plan computed from the record (P07-23). Examined and left as they are: the registry, the
adapter, the four actions, the hooks and the banking rule (P07-15).

## The pieces, by layer

### Layer 1, the constitution (how to learn any world)

- `CONSTITUTION.md` in the arm's ASSAY clone, branch `rsi-frontier/haiku/pass-07`. The section "Worlds that end
  at a clock" (pass 00: `934b847`, `bdcd66a`; pass 01: `e9f5875`; pass 02: `d94e7fd`; pass 03: `68aa7e2`; pass
  04: `63b9a15`, `f37cf14`; pass 05: `b9e98fc`; pass 06: `d6772e5`) is changed by commit `5e54807`. It names no
  world, no action and no tool. Its habits now: hold a valid result first; every measurement is a prediction
  with a number; learn the noise, and ties on the gaining side are measured together; change one thing, price a
  part by taking it out, start the split from the floor taken on the result itself, and make the parts add up
  (what they leave over is a part); remove before you tune, search settings by the cheapest measurement that
  holds many at once, and again after a rebuild; one sample is not the range, a stated fact is a promise and
  not an assumption, and what a construction adds has a law of growth to be measured at the largest input; a
  stand-in is a model; a result that loses is a measurement of one build, and a small change that costs far
  more than its size is a lead; your predictions have a record; what you can name and have not measured is
  open; when the named ideas end, enumerate, once, and never to make a count fall; the price of a measurement
  is part of every result; a limit is a conclusion; look in the record before you buy; spend the clock like
  the budget it is, price a change by its part and the share of the inputs it applies to, and build nothing
  you expect to lose in order to have built something.

### Layer 2, the modules (reasoning in code over the record)

- `world/pace.py`, a pack module in advise mode, named in the registry's `modules`. It reads the journal's
  observations, the live clock, and the runner's ledger of ended sessions (`KW_SESSIONS_DIR`).
  - In every status: the live clock priced in sweeps and in this run's own larger builds; at the first status
    of a later session, RESUME CHECK; THE RECORD (when the banked best was banked, what was swept since); THE
    FLOOR (the smallest time of any wrong file, and that it is a floor only if that file was the player's own
    with every routine out); THE PRICE ROSE (a doubling over eight sweeps); YOUR EXPECTATIONS (counts only);
    SMALL CHANGES HAVE STOPPED PAYING (nine of the last ten candidates of three lines or fewer, no raise: it
    points at the open items); and OPEN, the items below. It ends by saying that it counts what code can count.
  - On a receipt, near the end of the clock only: `unbanked` and `no_bank`.
- The trail (`kernel_world.py`, `trail`), which pace says in words and the gate's note uses. Every item is a
  fact a count establishes and an action clears:
  - `parts` (new): the cuts of single parts taken over the last three raises against the banked time minus the
    floor. Over 1.2 times the work: "the floor is not your file with all of its routines out, or two cuts
    removed the same work". Under 0.75 of it: "N ms is in none of them: that remainder is a part".
  - `account`: no routine of the player's own file taken out yet, or the parts last taken out three raises ago
    (said only when `parts` has nothing to say).
  - `surprise` (new): the newest candidate since the best moved that changed three lines or fewer and lost five
    bands and 3% of the banked time, with no passed PROBE and no cut after it; aged out after twelve candidates.
  - `grid` (new): a raise of fifteen changed lines or more banked with no passed PROBE since, once four
    candidates were swept on it.
  - `leans`: two or more files since the best moved that tied with a gain above three tenths of their band and
    that no later candidate was built on (combine them, or sweep one again).
  - `orphans`: first builds of fifteen changed lines or more that lost by under a twentieth, never built on,
    no older than twenty candidates.
  - `floor`, `price_rise`, `write_min`, `expect`, `own` as before. `menu` is still counted and is no longer an
    open item.
  - The thresholds (3, 8 and 15 changed lines, three tenths of a band, five bands, a twentieth and 3% of the
    banked time, 1.2 and 0.75 of the work, twenty and twelve candidates, three raises) describe a record and a
    measurement. None is a setting of a solution.
- `world/menu.py` and `bin/kmenu`, the coverage reference: the groups of names the task's `restricted.py`
  admits, read from that file at run time, against every `exp/NNN/candidate.py`; each unused name with the
  first paragraph of its docstring in the installed package that defines most of its group. It holds no list
  of its own and names no name. Nothing counts the names off.
- `split_note` (`kernel_world.py`): on a tie one to three lines from the banked best soon after a raise of four
  bands, the receipt says that those lines are not what won.
- `world/registry.json` `module_modes`: the built-ins `wall_spend`, `coverage_audit` and `miss_streak` are off.

### Layer 3, the registry and the adapter (this world's binding), and the operator's layer

- `world/adapter.py`: the repo archetype's stub. `world/recipe.json`: the command-world engine in worktree
  mode; the starter `/app/submission` is copied to `work/`; no WIN rule and no levels.
- `world/registry.json`: four actions (`CHECK`, `MEASURE`, `PROFILE`, `PROBE`), a cap of 2000 paid actions that
  is a guard and not a budget, a notes cap of 60,000 characters. Unchanged.
- `world/kernel_world.py`, the world script.
  - **Free:** reading anything, editing `work/`, `"$ASSAY" status`, `kclock`, `ktried`, `kstart`, `kmenu`,
    `kcases`.
  - **Paid and predicted:** the four actions. Before a tool run the script runs the task's own source check
    (`restricted.validate`). The candidate is at the graded path only for the length of an action's runs; the
    banked best (else the starter) goes back in a `finally` block.
  - **The rank.** Every full sweep is a sample of its file, kept by seed; a file's time is the mean of its
    newest four sweeps at a seed. A candidate's gain is the banked best's time minus its own at the same seed;
    the band is the run's own spread between two sweeps of one file over the root of the number of sweeps of
    the less-measured file. Gain above the band: the file is swept again at the main seed, then at a second
    seed (202), then on the range panel at a third (303), then, if it is a file of the player's own, on the
    scale list, and banked if it is valid everywhere, has numerical headroom (worst NRMSE at most 95% of the
    task's tolerance) and its gain still stands: `NEW BEST`. Gain inside the band: `TIE` (a first sweep in the
    upper half of the band is swept once more, with the banked best beside it). Below: `SLOWER`. The banked
    best itself: `REPEAT`. A file that fails its confirmation is `unconfirmed`. An own implementation that ties
    a banked plain file is banked at parity; a file that `cases=range` showed faster on the panel and ties on
    the sweep is banked by range.
  - **The banked best is swept again** beside a candidate that did not win and is within a tenth of it, when
    the banked file has fewer than three sweeps at the main seed or its newest is eight candidates old (new).
  - **The range panel** (`world/panels/<task>.json`, `range_cases.json` in the run): a second sample of the
    statement's range, made of what the built-in list does not hold (`panels/README.md`). Its check decides
    validity; until a file of the player's own has passed it once, a confirmation begins with its untimed
    check (new), and `CHECK cases=range` runs that check alone. Its time breaks ties and vetoes a gross loss.
  - **The scale list** (new; `world/panels/<task>.scale.json`, `scale_cases.json` in the run; only the masked
    task has one, because the causal task's built-in list holds its own largest size): one case with the
    longest length and more batches and heads than the built-in list or the panel holds. A file of the
    player's own (thirty lines of code or more) is run on it untimed the first time it passes a full sweep (a
    note in the receipt; after a failed reading, again on a file that is another construction) and at every
    confirmation, where a failure is `unconfirmed` with an error that names size. When the candidate computed
    its outputs and the tool could not evaluate the reference at that size, the list is switched off for the
    run and refuses nothing. `CHECK cases=scale` runs it alone. The values are the statement's longest length
    and batch and head counts the panel already uses; nothing in it comes from a graded run.
  - **A part taken out.** A `MEASURE` whose check failed after the timing reports the tool's time as
    `last.raw_ms`, and for the full sweep `last.cut_ms`. Never ranked, never banked.
  - **`PROFILE by=FIELD`**, **`PROBE script=NAME.py`** and `PROFILE by=range` as in pass 06.
  - **The hold file.** After every action the script writes `.assay/world_state/hold.json` for the Stop gate:
    `work` and the `note` of a hold. `work` rises with a raise of the banked best and (new) with every new
    measurement while the running session is younger than twenty minutes (its age is read from the runner's
    ledger of ended sessions). The note, with an implementation banked: (1) whatever you named and did not
    measure; (2) two of the record's open items, turning as candidates are swept; (3) `kstart`.
  - **The clock:** an action is refused once no tool run can end 150 s before `DEADLINE_EPOCH`; a run's
    `--seconds` is cut to fit; all runs of one action together stay under 1000 s.
- `bin/ktried`: every candidate, build that did not run, part taken out, profile and probe of the run, with
  the reason given at the time; the newest 60 lines without a word, the whole run with one. `bin/kclock`.
  `bin/kcases`: the built-in list's composition, the scale list and the range panel. `bin/kmenu`: above.
- `bin/kstart`: the clock, the session's number and **the reading in hand** (none while the banked file is
  plain; a card with the command forms under twelve minutes). Its ledger (`lenses.json` in the runner's
  directory, the one thing it writes) holds each hand-out, and `worked` tests the record since then:

  | reading | what it makes | worked when |
  |---|---|---|
  | WHAT THE STATEMENT PROMISES | a file with one line for every fact the statement, the reference and the input maker guarantee, each marked used or NOT USED, and what the file assumes beyond them | a file of three lines or more written since the hand-out, and one candidate swept |
  | WHERE THE TIME IS, AND THE LARGEST PART LINE BY LINE | the floor on the player's own file, each routine out, the remainder; then one line for every line of the largest part | two parts taken out, a file of six lines, and two candidates swept (or a raise) |
  | SETTINGS, BY A GRID | one grid probe of two settings on three shapes, run twice | two probes passed |
  | ANOTHER WAY TO DO THE LARGEST PART | three written answers to "how could this part do less work", priced by cut and share of cases | the answers written and one candidate swept, or the file says that the record already holds every answer |
  | REOPEN | one line for every idea the record closed on one build, with what its loss pointed at | the list written, and two measurements since (a build, a probe or a cut) |

  A reading that is not worked stays in hand, for this session and a fresh one; one held through twelve new
  candidates or twenty minutes is passed over. After the five nothing rotates: SETTINGS comes again after a
  rebuild with no probe since, the account after three raises or fifteen changed lines banked, ANOTHER WAY
  after fifteen changed lines; otherwise `kstart` prints NONE IN HAND and names what the record holds open.
- `launch.sh`, the session: unchanged from pass 06. It writes `BRIEF.md` (the pack's brief, then the task's
  statement unchanged) and the two one-line prompts into the run directory; writes the run's registry; `assay
  start`; `assay hooks install` with deny patterns for the tool and its drivers, `/app/submission`, the world
  script, and a Python interpreter started from the player's shell; runs `python3 -m tools.eval session
  --player claude --model "$PLAYER_MODEL" --to-clock --resume-prompt RESUME.md --hold-file
  .assay/world_state/hold.json --last-start-seconds 240 --grace-seconds 75` once, with `--hours` ending 150 s
  before the deadline and `--max-sessions` one per 60 s of that clock and at least 12 (117 for a two-hour
  task); then `assay stop`, kills any tool run left, and runs the world script's `finalize`, which puts the
  banked best at the graded path. The same on TERM. ASSAY runs under `/usr/bin/python3`, the tool and the
  probes under `/opt/conda/bin/python`; recipe `timeout_seconds` 1080, `ASSAY_BROKER_TIMEOUT` 1140, the Bash
  tool's limits 1200000 ms; the trial's first `PATH` entry kept, `bin/` appended; no API key anywhere.
- **The stop and continue rules** are ASSAY's, changed on the arm's branch in passes 01 to 04 (commits
  `6aa49ae`, `1163ac4`, `ccf7111`, `ddf96d9`, `d86179c`, `56b8bf5`, `5d79535`) and unchanged in code since:
  with a clock and a hold file no stop ends the run before the clock's last 75 seconds; a session is kept
  while the world's `work` rises between its stops and ends after three blocks with no work between them; the
  runner then starts a fresh session with `RESUME.md`, and starts none in the last four minutes.
  - **Session limits and why.** `--max-sessions` stays one per 60 s of the runner's clock so that the count
    never ends a trial; `--last-start-seconds 240` and `--grace-seconds 75` are pass 04's. What changed in pass
    07 is what the world counts as work (above): pass 06 ran 9 to 14 sessions a trial with a median of four to
    five minutes after the first. A wider last-start window was considered and not built (P07-21): both late
    raises of pass 06 were first actions of sessions started 13 to 14 minutes before the end.
- `prompt/BRIEF.md`: the map from the statement's words to this run's; the four actions, taking a part out
  with a predicted cut or raw time, the floor on the player's own file, the parts that must add up and the
  remainder, and the free commands; the banked best and the rank with its verdicts; what the statement
  promises (not an assumption) and what a file assumes beyond it (sizes first), the range panel and the scale
  list with their cheap checks; the readings; the nine states to declare and how to predict; how the run ends
  and what to spend the clock on, in order; a later session; the rules, with what the notes are for.
  `prompt/RESUME.md`: the prompt of a later session. `prompt/PLAYER.md`: the first session's.
- `tasks/*.md`: the two tasks' statements, copied unchanged. `vendor/`: `packaging`, used only when the
  task's interpreter lacks it (it does not).

### Layer 4, the addressable states (the player's own model)

- The pack declares no state. The brief names nine to declare (`passed`, `ms`, `gain`, `cut`, `raw`, and `v1`
  to `v4` on `probe.v1` to `probe.v4`) and says why no more: ASSAY admits 16 and removes none. `raw` is new: the
  time of a wrong file, beside `cut` (the banked time minus it), because five predictions of pass 06 gave the
  one where the other was graded. The notes rule: the ACCOUNT under Verified with event ids (the floor, each
  routine, the remainder; the parts add up); every limit and every "rejected" that rests on one sweep of one
  build under Assumed; a Plan that holds the ideas named and not yet measured.

### Layer 5, the model

- Fixed. What the harness cannot change is in the ledger (P07-24, P07-25).

## What contains no answer

The pack, the modules, the panels and the manual hold no kernel code, no constant of a solution and no
algorithm for either task. The readings of `kstart` are ways of making a list: write what the statement
promises and mark what your file does not use; take your parts out and read the largest line by line; grid the
settings of a part; write three ways the largest part could do less work and build one; reopen what one build
closed. They ask questions that hold for any routine of any program and name no technique, no data structure
and no part of a kernel. The open items are sums and counts over the player's own cuts and sweeps (the cuts
against the work, a small edit that lost much, a rebuild with no probe since). `kmenu` holds no list of names:
it parses the task's own `restricted.py` at run time and prints what that file admits against the player's own
files, with the first paragraph of each name's docstring in the installed package; its closing text says in
general words how a name is tried and names none. `kcases` tabulates the task's public built-in case list.
The range panels are pass 04's. The scale list is one case made of the statement's longest length and batch
and head counts that the panel already uses: a size, inside the statement's range, that the built-in list
does not hold; it is not taken from a graded run and I do not know whether the graders' sweep holds such an
input. The thresholds of the rank, of the trail and of `worked` describe a record and a measurement, not a
candidate. Nothing was copied from a trial: the brief states no fact about an earlier run and no number from a
grade, and its example numbers are placeholders and say so. The gate's scan finds nothing in the pack or the
ASSAY diff.

## Smoke tests

Two smoke trials, 30 minutes asked each (25.4 and 26.3 minutes of player time). Their records are under
`../smoke/`; `../fable/smoke_notes.md` has the working notes and `../fable/standin_scenario07c.out` and
`../fable/standin_scenario07abde.out` the runs against the stand-in tool. Both audits are clean: model
`claude-haiku-5-5`, effort `medium`, subscription sign-in, every paid action predicted, 0 ungated, no flag.

| Smoke | Task, minutes asked | What it showed |
|---|---|---|
| 1, `kernel-masked-attention-20261201-094051` | masked, 30 (ran 25.4); the pack before four changes that it led to | **Clean.** 44 paid actions, 44 predicted, 10 held, eight sessions. **The scale list on the GPU (P07-10):** copied to `scale_cases.json`; the player's first file of thirty lines passed the sweep at e6 and was run once at the largest size, in 6 s; its own process ran out of the statement's memory there, the receipt said "and it FAILS at the largest size: exp/006/scale/out" with the error, and the player wrote "failed the scale check at the largest size. I'll read the error before changing anything". **`CHECK cases=range` (P07-12):** the first action (0.7 min) and thirteen more before sweeps of new files; six failed or were refused in 1 to 8 s each. **The baseline (P07-11):** the banked best was swept beside a candidate 2.1 ms slower, and, wastefully, beside one 310 ms slower. **Work under a hold (P07-17):** new measurements of a young session reset the gate's block count; two sessions were released while repairing a file, because builds that fail were not counted. **The card:** sessions 5 to 8 read neither the brief nor the manual and issued well-formed actions; one typed `ktried WORD fused`. **Nothing of the player's own was banked** (plain file 136.5 ms; the player's files 490 to 181 ms, library-level drafts as in every masked smoke of this arm). **Changed after it:** baseline sweeps only for candidates within a tenth of the banked time; builds that fail count as new measurements; the scale reading is asked again of a rebuilt file after a failed one, and a failed scale run refuses a file only when the fault is provably its own; the card's wording. |
| 2, `kernel-causal-attention-20261201-100625` | causal, 30 (ran 26.3); the final pack, but for four phrases of wording in `bin/kstart` and `prompt/RESUME.md` (an example in place of the placeholder `ktried WORD`) that were edited as it started | **Clean.** 48 paid actions, 48 predicted, 19 held, two sessions. **The brief (P07-19, P07-01):** the player's first own file (147 lines, written by minute 3.3: the first kernel-level file of any smoke of this arm) lists the statement's promises as comments at its top and, under "Debts", each buffer it adds with its growth in batch, heads and length and its size at the largest case; `CHECK cases=range` before its sweep; correct at its first sweep (76.5 ms against the library's 60.0). **Work under a hold (P07-17):** the first session lasted 18.8 minutes and 35 paid actions (every earlier smoke: 2 to 6.5 minutes); eleven blocks, eight followed by paid work, a release after three stops in four seconds. The second session started with 8.6 minutes left, got the card, read nothing else and issued 13 well-formed actions, with `ktried forward` and `ktried warps` first. **The baseline:** no candidate came within a tenth of the banked time and no extra sweep was bought. **Nothing of the player's own was banked** (67.6 ms after 40 sweeps), so no reading was handed and no open item for the parts was printed. |

Before the smokes, and again after each change, the pack ran on this pod against a stand-in tool through the
real ASSAY daemon, with no GPU and no model (`../fable/standin/scenario07a.sh` to `07e.sh`): the scale list
refusing a file at a confirmation and passing its repair; the reading on the first passing own file; a
failure with no cause in the logs refusing nothing and switching the list off; out of memory read as the
file's own fault; the memory note; `CHECK cases=scale` refused where a task has no list; the panel's precheck
refusing a first own file before its sweeps, and `CHECK cases=range` counting; the cuts against the work, both
ways (a remainder named in milliseconds; a floor named as not a floor), each cleared by a measurement; the
surprise item appearing and cleared by a probe; the settings item after a rebuild; the five readings handed,
held ("IN HAND, NOT DONE: ..."), worked and followed by the next, ANOTHER WAY done by a file that says the
record holds every answer, NONE IN HAND, and SETTINGS handed again after a rebuild; the gate's note in its new
form; the count of work rising for a young session and not for an old one; `ktried` listing a build that did
not run; the last-minutes card. `kmenu` was run against the task's real `restricted.py`, the installed
packages and copies of a pass-06 record: at exp 057 of a causal trial it documents the three names left from
their own package, where pass 06's code prints another package's. ASSAY's tests for the changed manual ran
under a stand-in for pytest (`../fable/tools/minitest.py`): `test_hygiene.py` 3 of 3, `test_conformance.py`
16 of 16, `test_vocabulary.py` 3 of 3.

## Untested

- **Everything behind a banked implementation of the player's own, with the real player.** Neither smoke
  banked one (the second came within 7.6 ms of the library call with a real implementation; no smoke of this
  arm has done that before). So these ran on the stand-in and on pass-06 records only: **the five readings**
  and their tests of "worked" (whether a real player writes the promises list, and whether NONE IN HAND is
  read as a reason to stop); **the open items** for the parts against the work, a surprise and the settings;
  **the precheck inside a confirmation**; the memory note.
- **A file that passes the scale list on the GPU.** The one real run of the list was a file that ran out of
  memory at that size. That the tool can evaluate its reference at the list's size rests on the causal task's
  public built-in list, which holds a larger case of the same operation and is checked in every causal sweep;
  if it cannot, the candidate's outputs exist and no report does, which the script reads as "not checkable"
  and holds against nobody (stand-in only). The price of a passed run (estimated at 10 to 15 s) is unmeasured.
- **The session rule on a two-hour clock.** Smoke 2's first session lasted 18.8 minutes; what sessions of
  twenty minutes and more do on a plateau, and whether a player kept for twenty minutes buys actions to answer
  the gate, only a full trial can show.
- **The changes made after smoke 1 on the masked task**: the narrowed outcome test of the scale list and the
  reading asked again of a rebuilt file ran on the stand-in only (smoke 2 was a causal trial, which has no
  scale list).
- A confirmation refused for a failed second sweep, a failed second seed, the headroom rule or a gross loss on
  the panel: none came up in the smokes (the code is pass 02's and pass 04's).
- ASSAY's whole test suite: this pod has no pytest for Python 3.12. The three test files that read the manual
  ran under the stand-in and pass; the gate and runner code is unchanged since pass 04.
- The grader. Whether a confirmed file passes the hidden sweeps is unknown; over this arm's valid files the
  grade is 2.47 (causal) and 2.78 (masked) times the local time, within 2 and 5 percent. The cause of pass 06's
  invalid grade is unknown, and the scale list answers only one of the two things in that file that no run
  had exercised.

