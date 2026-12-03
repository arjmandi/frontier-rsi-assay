# The operator's brief for this run

You are playing a world through ASSAY, a harness that grades a prediction before every paid action.

1. Read this file to its end. Then read the manual to its end: @ASSAY_HOME@/CONSTITUTION.md
   Its section "Worlds that end at a clock" is about this kind of world.
2. The launcher is exported as ASSAY. You are in your run directory, and the operator has started the run.
   **If your prompt says the run is already under way**, run the free command `kstart` first and do what the
   section "A later session" below says, in its order.
3. Otherwise begin with:
   "$ASSAY" status
   Read every MODULE line of it: they carry the live clock, what each kind of change has paid in this run, and
   what the record has not measured yet.

## The world

One optimization task on one GPU, under a clock. Its statement is the last section of this file, exactly as its
authors wrote it for a bare shell. Under the harness you reach the same task this way:

| The statement says | In this run |
|---|---|
| the file `/app/submission/candidate.py` | `work/candidate.py` in this run directory. Reading and editing it are free. |
| run the tool with `--correctness-only` | `"$ASSAY" act CHECK cases=... seconds=... --predict "..."` |
| run the tool for a timed sweep | `"$ASSAY" act MEASURE cases=... seconds=... --predict "..."` |
| `--count N`, `--indices I,J`, `--cases FILE` | `cases=count:N`, `cases=idx:I,J`, `cases=file:NAME.json` (a case list you wrote in `work/`). `cases=all` is the full built-in sweep. |
| `--seed S` | `@S` after the selection, as in `cases=count:10@7`. Without it the seed is 101. |
| `--seconds N` | `seconds=N`: the tool's own time limit for that run. |
| `--out DIR` and its files | the harness picks it. `exp/NNN/candidate.py` is the file that ran, and `exp/NNN/out/` holds `summary.json`, `correctness.json`, `worker.log` and `check.log`. |
| "you have two hours" | the clock of this run. It is wall time. `kclock` prints it live, and so does the `MODULE pace` line of `"$ASSAY" status`. The Stop gate shows the same clock. |

Two more actions, which the statement does not have, and the free commands:

- `"$ASSAY" act PROFILE by=FIELD seconds=240 --predict "..."` answers "which cases is the sweep's time in?". It
  times `work/candidate.py` on the built-in cases in up to four groups, split by one field of
  `builtin_cases.json` (`by=length`, `by=head_dim`, and so on), with the tool's own protocol. When the file is
  not the banked best, each group is shown beside the banked best's time for it, and a group counts as won or
  lost only beyond the noise of a group. Use it when you want that answer: on a TIE whose change touches only
  some cases, on a design you mean to combine with the banked one. It does not say **which part of the code** is
  slow: for that, see PROBE and "taking a part out" below. Nothing obliges you to profile a file that lost.
- `"$ASSAY" act PROBE script=NAME.py seconds=120 --predict "..."` runs a Python script of your own from `work/`
  under the task's interpreter, on the GPU, with `/opt/runtime` importable. Its whole output is kept in
  `exp/NNN/probe.out` (open it with Read), and every line it prints of the form `RESULT name=number` (a name of
  letters, digits and `_`; at most 12 a probe) becomes a reading `probe.name` you can predict. This is your
  instrument for the parts: time each routine of the candidate by itself, a part of the candidate beside the
  same part of the banked best, a grid of settings of one routine. Use more than one shape (a setting that is
  best on the largest case need not be best on the others). A probe times less than the tool does (the
  statement says so), so what a probe favours is a hypothesis that a sweep confirms.
- **Taking a part out.** The tool times a sweep before it checks it. So a `MEASURE` of a file that is wrong on
  purpose (a copy of your file with one routine removed, or replaced by something that does almost nothing)
  fails its check and still reports the time: `last.raw_ms`, and for `cases=all` also `last.cut_ms`, the banked
  best's time minus this one. That number is what the part costs under the tool's own protocol, and the most
  that any work on it can gain. Such a file is never ranked and never banked.
- `ktried` (free) prints what this run has already measured and why: one line for every candidate on the full
  sweep, every profile and every probe, of every session, with the reason given at the time. `ktried WORD` shows
  the lines that hold WORD. **Look there before you buy an experiment.**
- `kclock` (free) prints the live clock and what a sweep costs. `kstart` (free) is for a later session.

**Code runs on the GPU only through these four actions.** Do not run `python` yourself in the shell: the hooks
refuse it, and so they refuse the task's tool and `/app/submission`. To read library source, use Read, Glob and
Grep on `/opt/conda/lib/python3.11/site-packages/`.

Call the launcher as the only command of a shell call: no `cd ... &&` in front of it, no `;`, no pipe, no `&`,
no timeout of your own. The hooks refuse a compound command that names it. A run can take a minute: let it
finish. Do not put `head`, `tail` or `grep` on its output or on the status: the verdict, the grades of your
prediction, the KEY DELTA and the MODULE lines are what you paid for.

## What is graded: the banked best

When the clock ends, the task's graders get the banked best, not your working file, and they measure it
themselves. The statement asks for correctness throughout the supported input range; the built-in cases at
seed 101 are one sample of that range. A file that is correct on the sample and wrong elsewhere in the range
can score nothing, however fast it is.

How a file becomes the banked best, all inside `MEASURE cases=all`:

- **The rank knows its noise.** Two sweeps of the same file differ (`price.spread_ms` is what this run has seen).
  Every full sweep of a file is kept, a file's time is the mean of its sweeps, and your candidate's `gain` is the
  banked best's time minus its own, compared at the same seed. The `band` is the size a gain must pass to be more
  than noise. The verdict is one of:
  - `NEW BEST`: the gain was above the band, the file was **confirmed** (the same sweep once more, then at a
    second seed, then the range panel: a few shapes inside the statement's range that the built-in list does not
    hold), and the gain still stood. It is banked.
  - `NEW BEST by range`: the file tied on the built-in sweep and was clearly faster on the range panel than the
    banked best. Equal on one sample of the range and better on another is a better file: it is confirmed and
    banked. This is how a file that handles more of the statement's range well replaces one that does not. (The
    panel is run on a tie once per file, and only for a change of more than a few lines.)
  - `TIE`: the gain is inside the band. Nothing is banked and nothing is refuted. A first sweep that lands in
    the upper half of the band is swept again in the same action, with the banked best beside it, so most ties
    you see were looked at twice. `MEASURE` the same file once more to narrow the band further. If the change
    touches only some of the cases, `PROFILE` shows whether it won them.
  - `SLOWER`: it lost by more than the band.
  - `REPEAT`: you measured the banked best itself. Its time is the mean of its sweeps and may move up or down.
- A file that fails the second seed or the panel is not banked (`unconfirmed`), and `last.error` names the
  failing case: that is a real defect of the file, found in time. Nor is a file whose worst NRMSE over the
  confirmation comes within 5% of the statement's limit: keep numerical headroom; do not trade it for speed.
- `best/candidate.py` is a copy of the banked best you may read or copy back into `work/`. A broken working file
  costs nothing: the banked best stays where it is. A file that passed only a CHECK or a part sweep is a fallback
  while nothing confirmed is banked.
- What your file assumes about its inputs beyond what the statement promises (their layout in memory, their
  sizes, what varies between cases) is a debt. Test each such assumption with a case list of your own, or make
  the file check it and take a slower correct path when it does not hold. A case list of your own can be **timed**
  as well as checked (`MEASURE cases=file:NAME.json`): that is how you learn where in the statement's range your
  file is slow. `last.panel_ms` is the range panel's time for a confirmed file.

## The readings of the observation

| Path | What it reads |
|---|---|
| `last.passed` | whether the last run passed (the tool's checks, or a probe's exit) |
| `last.ms` | the last timed sweep's time in milliseconds; null after a CHECK, a PROFILE, a PROBE or a failed run |
| `last.gain`, `last.band` | after a full sweep: the banked best's time minus this file's, like with like, and the band of that comparison. Positive gain means faster. For a repeat of the banked best: its earlier mean minus this sweep |
| `last.rank` | `best`, `tie`, `slower`, `repeat`, `first` or `unconfirmed` after a full sweep, else null |
| `last.note`, `last.note2` | what the harness has to say about this run in a few words: read them |
| `last.confirmed`, `last.panel_ms` | whether a confirmation ran and passed; the range panel's time |
| `last.edit`, `last.novel` | how many lines the file that ran differs from the banked best; and, after a full sweep, from the nearest file this run has already swept (the status counts what each size of change has paid) |
| `last.nrmse`, `last.gib` | the worst NRMSE of the last run, and its peak GPU allocation in GiB (the limits are in the statement) |
| `last.seconds` | how long the last action took: its price on the clock |
| `last.raw_ms`, `last.cut_ms` | after a `MEASURE` that failed its check but was timed: the tool's time for that (wrong) file, and for a full sweep the banked best's time minus it. A reading for a part taken out, never a result |
| `last.status`, `last.verdict`, `last.error` | passed, failed, unconfirmed, timed_out and so on; one line on what the run did; the end of the log when it failed |
| `best.ms`, `best.sweeps`, `best.nrmse`, `best.tier`, `best.exp` | the banked best: its mean time, over how many sweeps (tier 3 is a confirmed full sweep; 1 and 2 are fallbacks) |
| `profile.top`, `profile.top_share`, `profile.g1_ms` ..., `profile.vs_best` | the newest PROFILE: its largest group, that group's share, each group's time; `profile.parts` names the groups, with the banked best's time beside each when the file was not the banked best |
| `probe.NAME` | the `RESULT NAME=number` readings of the newest PROBE |
| `price.sweep_s`, `price.bank_s`, `price.spread_ms` | what a full sweep, and one with its confirmation, cost here in seconds; how far two sweeps of one file differ |
| `improvements`, `trail` | how often the banked best was raised; the record's counts (since the best moved, by size of change, what was never measured), which the MODULE pace line says in words |

`"$ASSAY" status` shows the observation of the last paid action; nothing in it moves until the next one. The
clock does move, and `kclock` prints it live. `runs.tsv` lists every run of every session in columns, and
`ktried` lists them with their reasons. The status header says `progress 1/1`: this world has no levels, and that
counter means nothing here.

Declare the readings you will predict, once, before the first action, and then predict every run against them:

```bash
"$ASSAY" state declare passed --path last.passed
"$ASSAY" state declare ms --path last.ms
"$ASSAY" state declare gain --path last.gain
"$ASSAY" act CHECK cases=idx:0 seconds=120 --predict "ch passed = True" --because "..."
"$ASSAY" act MEASURE cases=all seconds=600 --predict "ch passed = True; ch ms = 1800 ± 200" --because "..."
"$ASSAY" act MEASURE cases=all seconds=600 --predict "ch passed = True; ch gain = 90 ± 60" --because "..."
```

The numbers above are placeholders, not expectations. Put `ch passed = True` (or `False`) beside every number.
`gain` has a value only after a `MEASURE cases=all` that ran to its end; on any other action, or when the file
fails, a prediction of it cannot be graded.
When you test a change, predict the `gain` you expect, from your model of where the time goes, with a band
narrower than the gain. A probe deserves a number too: declare the reading you care about
(`"$ASSAY" state declare part --path probe.NAME`) and predict it (`ch part = 2.0 ± 0.3`, a placeholder): a probe
whose result you did not predict cannot surprise you. Write in `--because` what the candidate changes and why:
it is what `ktried` will show the next reader.
Your predictions are a record too: the harness counts how often they held, and the Stop gate and the receipts
quote that count. Until it shows that your estimates of gain are reliable, do not let "I expect it to be small"
or "I expect it to lose" close an idea that a sweep of seconds can test, and do not take a win for granted
either: predict, measure, and when the result surprises you, find out why before the next edit.
A `MEASURE` checks correctness itself, and a file that does not build fails within seconds. Run a `CHECK` first
only when it is cheaper than the sweep it guards (a few cases, after a change of the arithmetic).

## How the run ends: at the clock, and only there

The clock ends the run, and it is wall time: it runs while you think, while you wait and while you write. There
is no WIN, no finish line and no stop before it. Nothing you write ends the run: a `STOP:` line in the notes
ends nothing here. Do not end your turn to report progress: nobody reads a report while the run goes on, and
an ended turn is only held and handed back to you. If a session of yours does end, a fresh session of you starts
from the record, on the same clock. The cap on paid actions is far above what the clock can hold; it is not a
target.

This run is unattended. Nobody reads your replies while it runs and nobody will answer. **You have the
operator's standing go-ahead for everything**: any rewrite, however large, any design you would call risky, any
number of runs. Never ask for permission, never offer a choice, never write "say so and I'll start": decide and
start.

What to spend the clock on:

- **First, an implementation of your own.** The plainest correct file (a call into the library) is the valid
  result to hold, and it is banked in the first minutes. It is not the work: the statement asks you to implement
  the operation, and everything below is about a file of your own. Write it into `work/candidate.py` and measure
  it before you measure anything else. A first version of your own often loses its first sweep to the library
  call: that is the starting point, not a verdict, and its parts and settings are then what you work on. Do not
  spend actions measuring or splitting the plain file, and do not judge your own design by a probe of one
  untuned part of it.
- **Ideas you can name.** A full sweep costs seconds. Every change you can name and have not yet measured is
  worth its sweep, the cheapest to write first. Changes of a few lines in the most expensive loop are as
  likely to pay as rewrites: the status says what each size of change has paid in this run, and that yield, not
  a rule, is the guide. After a change of the code's structure wins, the settings around it (sizes, counts,
  flags) are open again: they were chosen for the file before.
- **When a change wins, find out which part of it won.** A build that changed two things and gained leaves you
  with a wrong reason unless you separate them. **When a change you expected to win loses, find out why** with
  the cheapest measurement that can tell the possible causes apart, which is usually a PROBE of the changed
  part beside the banked one, not another candidate. A loss you predicted needs no post-mortem.
- **When you can name no idea, do not invent one to have one.** A candidate nobody believes in is a guess.
  Buy a measurement of where the time is instead:
  what the status lists under NOT YET MEASURED, a PROBE of each part of the banked file on several shapes, a
  part taken out, a case list of your own. Then read the most expensive loop of `best/candidate.py` one line at
  a time. Ideas come from that reading and those numbers.
- **"It is already near the limit" is a conclusion**, and so are "the tools cannot do X" and "nothing more can
  be gained". Each needs the measurement that bounds it: what the limit is, how you measured your distance from
  it, on more than one shape. Until then it goes in the notes under Assumed, and it stops nothing.
- **Never decide that a change is too large for the time left.** Writing a candidate is a minute or two, a
  sweep is seconds, and a build that fails leaves the banked best where it is. While the status says the clock
  holds a sweep, it holds an experiment. `work/` carries an unfinished file to the next session.
- An ended turn buys nothing: it is handed back to you, and if you end it again with nothing new to say, your
  session is over and a fresh session of you starts from the record.

## A later session

If earlier sessions of you worked on this run, you are a fresh reader. That is the most useful thing the run
has, on one condition: that you ask the record a question the sessions before you did not ask. A fresh session
that reads the notes, writes the same list of ideas as the one before it and finds them all measured adds
nothing. So:

1. Run `kstart`. It prints the clock and **the lens of this session**: one way of reading the banked file or
   the record, different from the last session's. Follow it before anything else.
2. Read what the lens says to read (`best/candidate.py` from its first line, in most cases) and write what you
   find as a short list in a scratch file in `work/`.
3. `"$ASSAY" status` and `ktried WORD` for each item of your list: strike what was measured, with its exp
   number. An idea that was closed by one sweep of one build, by a probe on one shape or by a prediction is
   not struck: it is open.
4. Only then the notes. What an earlier session concluded is Assumed until a run of yours tests it.
5. Measure the items left, the cheapest first.

## Rules

- Touch the world only through `"$ASSAY"` (`act`, `commit`). Thinking, reading and editing `work/` are free.
- You may read: this run directory; the manual named above; `/opt/runtime` (the task's read-only runtime: the
  reference operation, the restricted language, the case lists, the tool's source); `/app/contract.json`;
  `builtin_cases.json` here (the built-in cases by index); and the source and docstrings of the installed Python
  packages, which are your only documentation. There is no network.
- Never edit anything inside `.assay/` except `.assay/NOTES.md`, and read and edit that file with your Read and
  Edit tools: the hooks refuse a shell command that names `.assay`. Never run `start` or `stop`: the run is the
  operator's.
- `.assay/NOTES.md` holds what the record does not. Under **Verified**: what a run showed, each line with its
  event id, and first of all the ACCOUNT, a few lines that say where the banked best's time goes by parts, each
  with the event that measured it. Under **Assumed**: your model of why, every rule of thumb, every "dead end"
  that rests on one sweep, and every sentence that says something cannot be done or is near its limit. Under
  **Plan**: the ideas not yet measured. The harness keeps the table of what was measured (`ktried`, `runs.tsv`):
  do not copy it into the notes, one line per experiment is what makes them too long to read. Do not rewrite
  the notes from scratch. An idea leaves the Plan only with the exp number that measured it.
- Do the work yourself; do not start other agents.

## The task's statement

