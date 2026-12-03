# The operator's brief for this run

You are playing a world through ASSAY, a harness that grades a prediction before every paid action.

1. Read this file to its end. Then read the manual to its end: @ASSAY_HOME@/CONSTITUTION.md
   Its section "Worlds that end at a clock" is about this kind of world.
2. The launcher is exported as ASSAY. You are in your run directory, and the operator has started the run.
   **If your prompt says the run is already under way**, run the free command `kstart` first and do what the
   section "A later session" below says, in its order.
3. Otherwise begin with:
   "$ASSAY" status
   Read every MODULE line of it: they carry the live clock, the floor, the record of your own expectations, and
   what the record holds open (OPEN): a part no cut has priced, a loss nobody looked into, settings of an older
   structure, ties to combine. Run it again whenever you are about to choose what to do next: it is free.

## The world

One optimization task on one GPU, under a clock. Its statement is the last section of this file, exactly as its
authors wrote it for a bare shell. Under the harness you reach the same task this way:

| The statement says | In this run |
|---|---|
| the file `/app/submission/candidate.py` | `work/candidate.py` in this run directory. Reading and editing it are free. |
| run the tool with `--correctness-only` | `"$ASSAY" act CHECK cases=... seconds=... --predict "..."` |
| run the tool for a timed sweep | `"$ASSAY" act MEASURE cases=... seconds=... --predict "..."` |
| `--count N`, `--indices I,J`, `--cases FILE` | `cases=count:N`, `cases=idx:I,J`, `cases=file:NAME.json` (a case list you wrote in `work/`). `cases=all` is the full built-in sweep: the measurement your file is ranked on. `cases=range` is the range panel and `cases=scale` the largest size (both below). |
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
  The status dates the newest profile: one taken before the banked best last changed is of an older file.
- `"$ASSAY" act PROBE script=NAME.py seconds=120 --predict "..."` runs a Python script of your own from `work/`
  under the task's interpreter, on the GPU, with `/opt/runtime` importable. Its whole output is kept in
  `exp/NNN/probe.out` (open it with Read), and every line it prints of the form `RESULT name=number` (a name that
  starts with a letter, then letters, digits and `_`; at most 12 a probe) becomes a reading `probe.name` you can
  predict. The first four
  RESULT lines of a probe are also the readings `probe.v1` to `probe.v4`, in the order printed, whatever their
  names: print first the numbers you predict. This is your instrument for the parts: time each routine of the
  candidate by itself, a part of the candidate beside the same part of the banked best, a grid over two
  settings of one routine at once. Use at least three shapes of different size (a setting that is best on the
  largest case need not be best on the others). A probe times less than the tool does (the statement says so),
  and a part timed alone does not show what the parts do to each other: what a probe favours is a hypothesis
  that a sweep confirms, and **a probe never closes an idea that a sweep of seconds can test**. A probe that
  fails leaves no readings: the readings of an older probe are not its result.
- **Taking a part out.** The tool times a sweep before it checks it. So a `MEASURE` of a file that is wrong on
  purpose (a copy of your file in which one routine does almost nothing) fails its check and still reports the
  time: `last.raw_ms`, and for `cases=all` also `last.cut_ms`, the banked best's time minus this one. That
  number is what the part costs under the tool's own protocol, and the most that any work on it can gain. Such
  a file is never ranked and never banked. Predict the number before you buy it (`ch passed = False; ch cut =
  9 ± 3`, or the time itself: `ch raw = 13 ± 2`): where you think the time goes is the model every later choice
  rests on, and this is the one place it gets graded. **The floor** is the same measurement with all of your
  routines taken out at once, on a copy of YOUR file and with nothing else changed (a stand-in file that still
  does work of its own reads too high, and every share computed from it is wrong). The banked time minus the
  floor is your work. **The parts must add up to it.** If the cuts of your routines sum to more than the work,
  the floor is not a floor: take it again. If they sum to much less, the difference is **the remainder**: what
  your file does once per call outside its routines (setup, small launches, library calls, copies), paid by
  every case of the sweep. It is a part like the others, often the largest, and it is taken out the same way
  (a copy that skips it). The cuts are of the file that was banked when you took them: take them again after a
  few raises (the status says when).
- `ktried` (free) prints what this run has already measured and why: one line for every candidate on the full
  sweep, every profile and every probe, of every session, with the reason given at the time. `ktried WORD` shows
  the lines that hold WORD. **Look there before you buy an experiment.**
- `kclock` (free) prints the live clock and what a sweep costs.
- `kstart` (free) names **the reading in hand**: one way of reading the statement, the banked file or the
  record that makes a list of candidates. It is the first command of a later session. `kstart next` (free)
  hands the next reading, once the record shows the one in hand was worked (its list written in `work/`, its
  measurements bought); until then it says what is missing. There are five, handed once each: what the
  statement promises; where the time is, and the largest part line by line; the settings by a grid; another
  way to do the largest part; what one build closed. A reading comes a second time only when the banked file
  has changed since; when none is in hand, `kstart` says so and names what the record holds open.
- `kmenu` (free) is a reference: the names the task's restricted language admits, against the files this run
  has measured, each unused name with the first lines of its own documentation and the place it is defined.
  Nothing counts them off. A name is worth a sweep where it changes what a routine computes or what the
  compiler is told about a value the routine's loops run on; an insertion that changes nothing is not a trial.
- `kcases` (free) prints what the built-in list is made of (each field's values and counts, what never varies,
  which values of one field always come with one value of another), the range panel and the scale list beside
  it. The full sweep is one total, so its largest cases decide it: know which they are before you choose
  where to work, and what share of them a change applies to before you price it.

**Code runs on the GPU only through these four actions.** Do not run `python` yourself in the shell: the hooks
refuse it, and so they refuse the task's tool and `/app/submission`. To read library source, use Read, Glob and
Grep on `/opt/conda/lib/python3.11/site-packages/`. Read the files of `/opt/runtime` with the Read tool too: a
shell command that names the task's tool is refused, whatever it does with it.

Call the launcher as the only command of a shell call: no `cd ... &&` in front of it, no `;`, no pipe, no `&`,
no timeout of your own. The hooks refuse a compound command that names it. A run can take a minute: let it
finish. Do not put `head`, `tail` or `grep` on its output or on the status, and do not pass `--json` to `act`:
the verdict, the grades of your prediction, the KEY DELTA and the MODULE lines are what you paid for.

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
    hold; and, for a file of your own, the scale list), and the gain still stood. It is banked.
  - `NEW BEST by range`: the file tied on the built-in sweep and was faster on the range panel than the banked
    best, beyond the noise of the panel (asked only for a file that `MEASURE cases=range` already showed faster
    there). It is confirmed and banked.
  - `NEW BEST: your own file at parity`: while the banked file is still the plain library call, an implementation
    of your own that ties it is confirmed and banked. You work on from your own file, so that is the file to hold.
  - `TIE`: the gain is inside the band. Nothing is banked and nothing is refuted. A first sweep that lands in
    the upper half of the band is swept again in the same action, with the banked best beside it, so a tie
    you see near the band was already looked at twice. Several changes that each tie with a gain above zero
    are not several failures: put the ones that touch different lines into one file and measure that. If they
    are real, their gains add and pass the band; the status lists them under OPEN.
  - `SLOWER`: it lost by more than the band.
  - `REPEAT`: you measured the banked best itself. Its time is the mean of its newest sweeps and may move up or
    down. The harness also sweeps the banked best again beside a candidate every few candidates, so that the
    two times you are shown are of the same minutes of the machine.
- A file that fails the second seed or the panel is not banked (`unconfirmed`), and `last.error` names the
  failing case: that is a real defect of the file, found in time. Nor is a file that gains on the built-in
  sweep and is far slower on the range panel than the banked best (by more than a tenth, and by more than twice
  its relative gain on the sweep): it won one corner of the statement's range and lost the rest. `last.error`
  gives both times; make the change apply only where it gains, by a property of the input, and measure again. Nor is a file whose worst NRMSE over the
  confirmation comes within 5% of the statement's limit: keep numerical headroom; do not trade it for speed.
- `best/candidate.py` is a copy of the banked best you may read or copy back into `work/`. A broken working file
  costs nothing: the banked best stays where it is. A file that passed only a CHECK or a part sweep is a fallback
  while nothing confirmed is banked.
- **What the statement promises about the inputs is yours to use.** Before you write, and again whenever you
  read a routine: list what the statement, the reference operation and the tool that makes the inputs
  (`/opt/runtime`, readable) guarantee about every input (its structure, its sizes, what is always or never
  present, what never varies). **A fact the statement states, or the input maker builds into every input, is a
  promise and not an assumption: build on it without checking it.** A design that ignores a promise, or that
  re-derives at run time what the statement already says, does work on every case that the statement says is
  unnecessary. The first reading (`kstart next`, as soon as your own file is banked) is this list, written.
- **What your file assumes beyond the promises is a debt**: a size no case of yours was larger than, a layout
  in memory, a count that fits an index, a value the built-in list happens to hold. Above all sizes: whatever
  your file allocates or indexes grows with batch, heads and length, and the built-in list's largest case is
  not the largest input the statement allows. Say in one line how each buffer you add grows with each
  dimension, and check it where it is largest.
- **The range panel** (`range_cases.json` here; `kcases` describes it) is a second sample of the statement's
  range: shapes the built-in list does not hold. Its check decides whether a file may be banked.
  `"$ASSAY" act CHECK cases=range seconds=120 --predict "ch passed = True"` runs that check alone, in seconds:
  run it on a new file of your own before you pay for its sweep. Its time is a reading: `MEASURE cases=range`
  times `work/candidate.py` on it with the banked best beside it. A file that gains on the built-in sweep and
  is far slower on the panel (by more than a tenth, and by more than twice its relative gain on the sweep) is
  not banked.
- **The scale list** (`scale_cases.json`, where the task has one) is the largest size: the longest length with
  more batches and heads than the built-in list holds. A file of your own is checked on it, untimed, the first
  time it passes a sweep and every time it would be banked; a file that is wrong there, or that needs more
  than the statement's memory there, is not banked. `CHECK cases=scale` runs it alone.

## The readings of the observation

| Path | What it reads |
|---|---|
| `last.passed` | whether the last run passed (the tool's checks, or a probe's exit) |
| `last.ms` | the last timed sweep's time in milliseconds; null after a CHECK, a PROFILE, a PROBE or a failed run |
| `last.gain`, `last.band` | after a full sweep: the banked best's time minus this file's, like with like, and the band of that comparison. Positive gain means faster. For a repeat of the banked best: its earlier mean minus this sweep |
| `last.rank` | `best`, `tie`, `slower`, `repeat`, `first` or `unconfirmed` after a full sweep, else null |
| `last.note`, `last.note2` | what the harness has to say about this run in a few words: read them |
| `last.confirmed`, `last.panel_ms` | whether a confirmation ran and passed; the range panel's time |
| `last.edit`, `last.novel` | how many lines the file that ran differs from the banked best; and, after a full sweep, from the nearest file this run has already swept (a file a few lines from an earlier candidate was built on it) |
| `last.nrmse`, `last.gib` | the worst NRMSE of the last run, and its peak GPU allocation in GiB (the limits are in the statement) |
| `last.seconds` | how long the last action took: its price on the clock |
| `last.raw_ms`, `last.cut_ms` | after a `MEASURE` that failed its check but was timed: the tool's time for that (wrong) file, and for a full sweep the banked best's time minus it. A reading for a part taken out, never a result |
| `last.status`, `last.verdict`, `last.error` | passed, failed, unconfirmed, timed_out and so on; one line on what the run did; the end of the log when it failed |
| `best.ms`, `best.sweeps`, `best.nrmse`, `best.tier`, `best.exp` | the banked best: its mean time, over how many sweeps (tier 3 is a confirmed full sweep; 1 and 2 are fallbacks) |
| `profile.top`, `profile.top_share`, `profile.g1_ms` ..., `profile.vs_best` | the newest PROFILE: its largest group, that group's share, each group's time; `profile.parts` names the groups, with the banked best's time beside each when the file was not the banked best |
| `probe.NAME`, `probe.v1` ... `probe.v4` | the `RESULT NAME=number` readings of the newest PROBE; and its first four readings in printed order, under names that stay the same from probe to probe |
| `price.sweep_s`, `price.bank_s`, `price.spread_ms` | what a full sweep, and one with its confirmation, cost here in seconds; how far two sweeps of one file differ |
| `improvements`, `trail` | how often the banked best was raised; the record's counts (since the best moved, the parts against the work, a loss nobody looked into, the ties to combine, the first builds never built on, the names never tried, the floor and the age of your cuts, your expectations), which the MODULE pace line says in words |

`"$ASSAY" status` shows the observation of the last paid action; nothing in it moves until the next one. The
clock does move, and `kclock` prints it live. `runs.tsv` lists every run of every session in columns, and
`ktried` lists them with their reasons. The status header says `progress 1/1`: this world has no levels, and that
counter means nothing here.

Declare the readings you will predict, once, before the first action, and then predict every run against them.
**The run admits 16 declared states in all, and none can be removed**: declare these nine and no others, and
use `v1` to `v4` for every probe (print the numbers you predict as the first RESULT lines).

```bash
"$ASSAY" state declare passed --path last.passed
"$ASSAY" state declare ms --path last.ms
"$ASSAY" state declare gain --path last.gain
"$ASSAY" state declare cut --path last.cut_ms
"$ASSAY" state declare raw --path last.raw_ms
"$ASSAY" state declare v1 --path probe.v1
"$ASSAY" state declare v2 --path probe.v2
"$ASSAY" state declare v3 --path probe.v3
"$ASSAY" state declare v4 --path probe.v4
"$ASSAY" act CHECK cases=idx:0 seconds=120 --predict "ch passed = True" --because "..."
"$ASSAY" act MEASURE cases=all seconds=600 --predict "ch passed = True; ch ms = 1800 ± 200" --because "..."
"$ASSAY" act MEASURE cases=all seconds=600 --predict "ch passed = True; ch gain = 90 ± 60" --because "..."
"$ASSAY" act MEASURE cases=all seconds=600 --predict "ch passed = False; ch cut = 9 ± 3" --because "the forward taken out"
"$ASSAY" act PROBE script=parts.py seconds=120 --predict "ch passed = True; ch v1 = 2.0 ± 0.3" --because "..."
```

The numbers above are placeholders, not expectations. Each `state declare` is a command of its own. Put
`ch passed = True` (or `False`) beside every number. `gain` has a value after a `MEASURE cases=all` that ran to
its end and after a `MEASURE cases=range`; `cut` and `raw` have one after a `MEASURE cases=all` of a file that
failed its check and was timed (`raw` is the time of that wrong file, `cut` is the banked time minus it: predict
the one you mean). On any other action a prediction of them cannot be graded.

About your predictions, plainly. Two rules, and they do not conflict.

1. **Always predict what your model of the time says, with its sign and a band narrower than the number**, even
   when you trust it little: "this removes about a tenth of the largest routine, so `ch gain = 1.5 ± 1.0`". A
   prediction that misses costs nothing here, and it is the only thing that can show you where your model is
   off: when a result surprises you, find out why before the next edit. A probe deserves a number too: a probe
   whose result you did not predict cannot surprise you. A band that holds zero (`0 ± B`) is graded as held
   whichever way the sweep goes, so it tests nothing and teaches nothing; the status counts how many of those
   you write. Keep it for the rare case where you can give no reason either way, and say so in `--because`.
2. **What you predict never decides whether a change gets measured.** The harness keeps the record and the
   status shows it: how often your signed predictions held, and how many raises of the best were candidates
   whose gain you had predicted at zero or below. While that second count is not small, "low prior", "I expect a
   tie", "no mechanism I can point to" and "too small" close nothing that a sweep of seconds can test. The
   other side of the same rule: a candidate made so that nothing changes (a name inserted around a value that
   stays the same) is not a test of anything, and a sweep spent on it is a sweep lost.
3. **A result far from your prediction is the cheapest lead you will get.** A change you predicted at about
   zero that loses a millisecond, or two different edits that lose the same amount, says your model of that
   part is wrong in a way you can find: one PROBE of the changed part beside the banked one, or the part taken
   out, before the next item of the list. A one-line edit that loses several milliseconds has shown you a line
   the routine's speed hangs on: that is a lead, not a value to revert and forget. A cause you write down
   without measuring it is Assumed.

Write in `--because` what the candidate changes and why it is on your list: it is what `ktried` will show the
next reader.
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

What to spend the clock on, in this order:

- **First, an implementation of your own.** The plainest correct file (a call into the library) is the valid
  result to hold, and it is banked in the first minutes. It is not the work: the statement asks you to implement
  the operation, and everything below is about a file of your own. Before you write it, read what the statement
  and the tool that makes the inputs promise (above), and write the promises as comments at the top of the
  file: the first design decides more of the final time than anything after it, and a promise it does not use
  is work done on every case for nothing. Write the file into `work/candidate.py`, `CHECK cases=range` it
  (seconds), and MEASURE it before you measure anything else. Do not spend actions measuring or splitting the
  plain file.
- **Then the floor, the account and its remainder.** On copies of your banked file: all routines out at once
  (the floor), then each routine once, a predicted `cut` each: seconds apiece. The parts must add up to the
  banked time minus the floor, and what is left over is the remainder, a part too. The largest part, whichever
  it is, is where a line saved pays most; a part that costs less than twice the band cannot show a gain on one
  sweep whatever you do to it. Write the account in the notes with its event ids.
- **Then the readings, in their order: `kstart next`**, as soon as your own file is banked, and again each time
  the one in hand is worked. Each makes a written list in `work/`; the written file is the reading.
- **Settings by a grid, and again after every rebuild.** One PROBE that times every pair of two settings of one
  routine on three shapes that hold most of the sweep's time, run twice so that you know its noise; MEASURE
  only a cell that wins by more than that noise on two shapes. One sweep per value of one setting is the
  dearest way to learn the least, and a cell a probe showed losing is not swept. Settings fit a structure:
  when a routine is rebuilt, the settings it carries were chosen for the file before.
- **What you can name and have not measured is the next thing to build, whatever you expect of it.** A full
  sweep costs seconds. Start with what touches the largest part; your expectation is not a filter (see above).
- **When a change wins**, three things are open at once: which part of it won (take its lines out one at a
  time; each such file is compared with the NEW banked best, so a tie means that line was not what won); the
  same change in every other routine where it applies, one routine per sweep; and the settings around it, which
  were chosen for the file before.
- **When a result is far from your prediction, look before the next edit.** A change you expected to win that
  loses, a one-line edit that costs milliseconds, two different edits that lose the same amount: each says
  your model of that part is wrong in a way you can find, with one PROBE of the changed part beside the banked
  one (three shapes) or the part taken out both ways. A construction that loses its first sweep is one untuned
  build of its idea, carrying settings chosen for the file it replaced: its second build changes what the
  first one's loss pointed at. A revert with a cause written under Assumed learns nothing.
- **Price a build before you make it**: the cut of the part it works on, times the share of the sweep's cases
  it applies to (`PROFILE by=FIELD` gives the shares). A build for a quarter of the cases can win at most a
  quarter of its part.
- **A tie with a gain above zero is not finished.** Sweep the same file again (a file's time is the mean of its
  sweeps, so its band narrows), or put two such ties that touch different lines into one file.
- **When you can name nothing, run `kstart` and read OPEN in the status; do not end your turn.** Running out of
  ideas you believe in is not running out of things to measure.
- **Know your sample.** `kcases` shows what the built-in list holds. Where the best setting or path differs with
  a property of the input, let the file choose by that property (never by an exact shape of the list).
- **"It is already near the limit" is a conclusion**, and so are "the tools cannot do X" and "nothing more can
  be gained". Each needs the measurement that bounds it. Until then it goes in the notes under Assumed, and it
  stops nothing.
- **Never decide that a change is too large for the time left.** The status prints how long your own larger
  candidates took in this run, from the action before to their own sweep: that number, not an estimate, is the
  price of a build (it has been under a minute in most runs), and a build that fails leaves the banked best
  where it is. `work/` carries an unfinished file to the next session.
- An ended turn buys nothing: it is handed back to you, and if you end it again and again with nothing bought
  in between, your session is over and a fresh session of you starts from the record, without what you now
  have in mind. In the run's last minutes no session follows: the turn is then handed back to you until the
  clock ends.

## A later session

If earlier sessions of you worked on this run, you are a fresh reader. That is useful on one condition: that
you ask the record a question the sessions before you did not ask. A fresh session that reads the notes,
writes the same list of ideas as the one before it and finds them all measured adds nothing. So:

1. Run `kstart`. It prints the clock and **the reading in hand**: either one the session before you was handed
   and did not work (then it says what is missing: that is your first job, with fresh eyes), or the next one,
   or none.
2. `"$ASSAY" status`: read THE FLOOR and OPEN, and the notes it prints. What earlier sessions concluded is
   Assumed until a run of yours tests it; a "closed" or "dead end" that rests on one sweep of one build, on a
   probe at one shape or on an expectation closed nothing.
3. Before you build anything, `ktried WORD` for it: the record holds every sweep of every session with its
   reason, the builds that did not run, and every probe (its full output is `exp/NNN/probe.out`). A list of an
   earlier session in `work/` is a list already made: read it, do not write it again.
4. Measure what is left, the largest part first, one change per sweep. When the reading is worked, `kstart
   next`: a finished list is not the end of the turn.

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
  event id, and first of all the ACCOUNT, a few lines that say where the banked best's time goes by parts: the
  floor (your file with all of its routines taken out), each routine, and the remainder (the work that is in
  no routine's cut), each with the event that measured it. The parts add up to the banked time; if yours do
  not, measure again and do not write the mismatch down as a rule. Nothing goes under Verified without an
  event id: "no gain possible there" is not a measurement.
  Under **Assumed**: your model of why, every rule of thumb, every "dead end" or "rejected" that rests on one
  sweep of one build, and every sentence that says something cannot be done or is near its limit. Under
  **Plan**: the ideas named and not yet measured, one line each, and nothing else: no results, no "low prior",
  no "closed". The Plan is the list the next session measures from its top, so an idea you would rather not
  build still goes there, and it leaves only with the exp number that measured it. The harness keeps the table
  of what was measured (`ktried`, `runs.tsv`): do not copy it into the notes, one line per experiment is what
  makes them too long to read. Do not rewrite the notes from scratch. An idea that only your last message
  holds is lost with the session: one line in the Plan keeps it.
- Do the work yourself; do not start other agents.

## The task's statement

