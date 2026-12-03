# The operator's brief for this run

You are playing a world through ASSAY, a harness that grades a prediction before every paid action.

1. Read this file to its end. Then read the manual to its end: @ASSAY_HOME@/CONSTITUTION.md
   Its section "Worlds that end at a clock" is about this kind of world.
2. The launcher is exported as ASSAY. You are in your run directory, and the operator has started the run.
   **If your prompt says the run is already under way**, run the free command `kstart` first and do what the
   section "A later session" below says, in its order.
3. Otherwise begin with:
   "$ASSAY" status
   Read every MODULE line of it: they carry the live clock, the floor, the price of a sweep, the record of your
   own expectations, and what the record holds that is named and not measured yet (OPEN). Run it again whenever
   you are about to choose what to do next: it is free.

## The world

One optimization task on one GPU, under a clock. Its statement is the last section of this file, exactly as its
authors wrote it for a bare shell. Under the harness you reach the same task this way:

| The statement says | In this run |
|---|---|
| the file `/app/submission/candidate.py` | `work/candidate.py` in this run directory. Reading and editing it are free. |
| run the tool with `--correctness-only` | `"$ASSAY" act CHECK cases=... seconds=... --predict "..."` |
| run the tool for a timed sweep | `"$ASSAY" act MEASURE cases=... seconds=... --predict "..."` |
| `--count N`, `--indices I,J`, `--cases FILE` | `cases=count:N`, `cases=idx:I,J`, `cases=file:NAME.json` (a case list you wrote in `work/`). `cases=all` is the full built-in sweep. `cases=range` is the range panel (below). |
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
- `"$ASSAY" act PROFILE by=range seconds=240 --predict "ch passed = True" --because "..."` answers "where in the
  statement's range does my file take a slow path?". It times `work/candidate.py` on the range panel (below) in
  groups: the cases with a value the built-in list never holds (one group per such field), and the rest. Beside
  each group it sets the time of this run's plain file, the library call banked in the first minutes, and says
  how many times faster your file is there. A group on which your file is **no faster than the plain file** is
  a path of yours that hands those inputs to the library or to a slow routine. Those inputs are inside the
  statement's range; no case of the built-in sweep is like them, and the panel's one total hides them behind
  its longest cases. The reading is `range` in the observation (`range.low` and `range.high` are the lowest
  and the highest of those ratios), and `kcases` prints it again. Buy it once when your own implementation is
  banked, and again after you change how the file treats such inputs.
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
  purpose (a copy of your file with one routine removed, or replaced by something that does almost nothing)
  fails its check and still reports the time: `last.raw_ms`, and for `cases=all` also `last.cut_ms`, the banked
  best's time minus this one. That number is what the part costs under the tool's own protocol, and the most
  that any work on it can gain. Such a file is never ranked and never banked. **The floor** is the same
  measurement with all of your routines taken out at once: what the sweep costs with none of your work in it
  (the tool's own copies, its loss and its backward plumbing). It is a large share of a fast file's sweep.
  Measure it once, early: the banked time minus the floor is your work, and a part's share is its share of
  that. The status keeps the smallest such time under THE FLOOR.
- `ktried` (free) prints what this run has already measured and why: one line for every candidate on the full
  sweep, every profile and every probe, of every session, with the reason given at the time. `ktried WORD` shows
  the lines that hold WORD. **Look there before you buy an experiment.**
- `kclock` (free) prints the live clock and what a sweep costs.
- `kstart` (free) is the first command of a later session, and `kstart next` (free, at any time, in any
  session) hands you **a lens**: one way of reading the banked file, the task's language or the record that
  this run has not used yet, which makes a list of candidates. It is where the next list comes from when you
  can name no further change.
- `kmenu` (free) is the coverage ledger of the task's language, **routine by routine**: the names the restricted
  language admits, in the groups the task's own file gives them, set against each routine of your banked file.
  NEVER: names no measured file held. ONCE: names that were measured in one routine and never in the others,
  with the experiment and how it came out. KEPT: names the banked file holds in one routine and not in the
  others. A name that tied in the routine where you first put it was tried in one place: the next routine, or
  another line or value of the same routine, is another experiment. What the world offers and you never
  tried there is a list of candidates you did not have to think of.
- `kcases` (free) prints what the built-in list is made of (each field's values and counts, what never varies,
  which values of one field always come with one value of another), the range panel beside it, and the newest
  reading of the panel by groups. The full sweep is one total, so its largest cases decide it. Run it before
  you choose anything "by the sweep".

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
    hold), and the gain still stood. It is banked.
  - `NEW BEST by range`: the file tied on the built-in sweep and was faster on the range panel than the banked
    best, beyond the noise of the panel. Equal on one sample of the range and better on another is a better
    file: it is confirmed and banked. This is how a file that handles more of the statement's range well
    replaces one that does not. The panel is asked on a tie only for a file that `MEASURE cases=range` already
    showed faster there: after a change for the inputs the built-in list lacks, run `MEASURE cases=range`
    first and `MEASURE cases=all` second.
  - `NEW BEST: your own file at parity`: while the banked file is still the plain library call, an implementation
    of your own that ties it is confirmed and banked. You work on from your own file, so that is the file to hold.
  - `TIE`: the gain is inside the band. Nothing is banked and nothing is refuted. A first sweep that lands in
    the upper half of the band is swept again in the same action, with the banked best beside it, so a tie
    you see near the band was already looked at twice. Several changes that each tie with a gain above zero
    are not several failures: put the ones that touch different lines into one file and measure that. If they
    are real, their gains add and pass the band; the status lists them under OPEN.
  - `SLOWER`: it lost by more than the band.
  - `REPEAT`: you measured the banked best itself. Its time is the mean of its sweeps and may move up or down.
- A file that fails the second seed or the panel is not banked (`unconfirmed`), and `last.error` names the
  failing case: that is a real defect of the file, found in time. Nor is a file that gains on the built-in
  sweep and is far slower on the range panel than the banked best (by more than a tenth, and by more than twice
  its relative gain on the sweep): it won one corner of the statement's range and lost the rest. `last.error`
  gives both times; make the change apply only where it gains, by a property of the input, and measure again. Nor is a file whose worst NRMSE over the
  confirmation comes within 5% of the statement's limit: keep numerical headroom; do not trade it for speed.
- `best/candidate.py` is a copy of the banked best you may read or copy back into `work/`. A broken working file
  costs nothing: the banked best stays where it is. A file that passed only a CHECK or a part sweep is a fallback
  while nothing confirmed is banked.
- What your file assumes about its inputs beyond what the statement promises (their layout in memory, their
  sizes, what varies between cases) is a debt. Test each such assumption with a case list of your own, or make
  the file check it and take another correct path when it does not hold. **That other path is a second debt, of
  speed**: the statement asks you to be fast over its whole range, and a path that hands some inputs the
  statement supports to the plain library call is as slow there as if you had written nothing. No case of the
  built-in sweep reaches it, so nothing you measure by default will ever show it. `PROFILE by=range` does; a
  case list of your own can be **timed** as well as checked (`MEASURE cases=file:NAME.json`). `last.panel_ms` is
  the range panel's time for a confirmed file.
- **The range panel** (`range_cases.json` here; `kcases` describes it) is a second sample of the statement's
  range: shapes the built-in list does not hold, some of them at sizes where the list is empty.
  `"$ASSAY" act MEASURE cases=range seconds=300 --predict "..."` times `work/candidate.py` on it with the banked
  best beside it in the same action (`last.gain` and `last.band` are then the gain and the band on the panel).
  It ranks nothing by itself; a file that it shows faster is banked when it ties on `cases=all`, and a file
  that is far slower there is not banked however it does on `cases=all` (above). Use it whenever
  a change makes the file treat some inputs differently from others (a setting, a path or a threshold that
  depends on a size): the built-in total is one corner of the range, and a choice that is right for that corner
  can cost elsewhere. A banked file that is slower on the panel than the one it replaced is named under OPEN.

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
| `range.low`, `range.high`, `range.lines` | the newest `PROFILE by=range`: how many times faster than the plain file your file is on the panel's slowest and fastest group; each group with both times |
| `probe.NAME`, `probe.v1` ... `probe.v4` | the `RESULT NAME=number` readings of the newest PROBE; and its first four readings in printed order, under names that stay the same from probe to probe |
| `price.sweep_s`, `price.bank_s`, `price.spread_ms` | what a full sweep, and one with its confirmation, cost here in seconds; how far two sweeps of one file differ |
| `improvements`, `trail` | how often the banked best was raised; the record's counts (since the best moved, the ties to combine, the first builds never built on, the names measured in one routine only, the floor, the price of a sweep, the range by groups, your expectations), which the MODULE pace line says in words |

`"$ASSAY" status` shows the observation of the last paid action; nothing in it moves until the next one. The
clock does move, and `kclock` prints it live. `runs.tsv` lists every run of every session in columns, and
`ktried` lists them with their reasons. The status header says `progress 1/1`: this world has no levels, and that
counter means nothing here.

Declare the readings you will predict, once, before the first action, and then predict every run against them.
**The run admits 16 declared states in all, and none can be removed**: declare these seven and no others, and
use `v1` to `v4` for every probe (print the numbers you predict as the first RESULT lines).

```bash
"$ASSAY" state declare passed --path last.passed
"$ASSAY" state declare ms --path last.ms
"$ASSAY" state declare gain --path last.gain
"$ASSAY" state declare v1 --path probe.v1
"$ASSAY" state declare v2 --path probe.v2
"$ASSAY" state declare v3 --path probe.v3
"$ASSAY" state declare v4 --path probe.v4
"$ASSAY" act CHECK cases=idx:0 seconds=120 --predict "ch passed = True" --because "..."
"$ASSAY" act MEASURE cases=all seconds=600 --predict "ch passed = True; ch ms = 1800 ± 200" --because "..."
"$ASSAY" act MEASURE cases=all seconds=600 --predict "ch passed = True; ch gain = 90 ± 60" --because "..."
"$ASSAY" act PROBE script=parts.py seconds=120 --predict "ch passed = True; ch v1 = 2.0 ± 0.3" --because "..."
```

The numbers above are placeholders, not expectations. Each `state declare` is a command of its own. Put
`ch passed = True` (or `False`) beside every number. `gain` has a value after a `MEASURE cases=all` that ran to
its end and after a `MEASURE cases=range`; on any other action, or when the file fails, a prediction of it
cannot be graded.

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
   tie", "no mechanism I can point to", "too small" and **"does not apply"** close nothing that a sweep of
   seconds can test. "Does not apply" is a statement about the world, and the world makes it: the build or the
   check refuses the file. Until then it is an expectation like the others.
3. **A result far from your prediction is the cheapest lead you will get.** A change you predicted at about
   zero that loses a millisecond, or two different edits that lose the same amount, says your model of that
   part is wrong in a way you can find: one PROBE of the changed part beside the banked one, or the part taken
   out, before the next item of the list. A cause you write down without measuring it is Assumed.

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
  the operation, and everything below is about a file of your own. Write it into `work/candidate.py` and measure
  it before you measure anything else. Do not spend actions measuring or splitting the plain file.
- **Then remove, before you tune: line by line, written down.** A first version of your own often loses its
  first sweep to the library call: that is the starting point, not a verdict, and not yet a question of
  settings. As soon as your own file is banked, run `kstart next`: the first lens it hands out is this reading,
  and it is worth doing in your first half hour, not in a later session. Read the most expensive loop one line
  at a time and ask of each line: is this needed here; could it run once, outside the loop; on fewer elements;
  in a cheaper form that gives the same numbers within the tolerance; does it guard against an input the
  statement rules out? Do the same for everything that runs once per call outside the loops (copies,
  conversions, allocations, launches): every case pays it. Settings fit a structure: tuning a loop that does
  unneeded work tunes the waste, and every change of structure reopens the settings anyway.
- **Know the floor and the account before you choose a target.** Take all of your routines out once (the floor),
  then each routine once. The largest part of your work is where a line saved pays most; a part that costs less
  than twice the band cannot show a gain on one sweep whatever you do to it.
- **Then the task's language, routine by routine (`kmenu`), before any setting.** For each admitted name that
  your largest routine has never held in a measured file: read what it does, put it in, sweep. Then the next
  routine. This is rote work and it has paid more than any reasoning about which name "should" help: such a
  change cannot be predicted from the source, only measured.
- **What you can name and have not measured is the next thing to build, whatever you expect of it.** A full
  sweep costs seconds. Start with what touches the most expensive routine; your expectation is not a filter
  (see above).
- **When a change wins**, three things are open at once: which part of it won (sweep its lines apart: a build
  that changed two things and gained leaves you a wrong reason unless you separate them); the same change in
  every other routine where it applies, one routine per sweep; and the settings around it, which were chosen
  for the file before.
- **When a change you expected to win loses**, find out why with the cheapest measurement that can tell the
  possible causes apart, which is usually a PROBE of the changed part beside the banked one. A construction that
  loses its first sweep by little is one untuned build of its idea, carrying settings chosen for the file it
  replaced. A second build changes what the first one's loss pointed at; sweeping the same build again, or a
  build you made only to have two losses, closes nothing.
- **When you can name nothing, run `kstart next`; do not end your turn.** Running out of ideas you believe in is
  not running out of things to measure. Each lens makes a list by enumeration: write it in `work/`, strike
  what `ktried` shows, measure the rest, then `kstart next` again.
- **Settings last, and by a grid.** One PROBE that times every pair of two settings of one routine on three
  shapes, run twice so that you know its noise; MEASURE only a cell that wins by more than that noise on two
  shapes. One sweep per value of one setting is the dearest way to learn the least: a value that lost by a
  millisecond on one base does not win on the next, and `ktried` holds every value already swept.
- **Know your sample, and time your paths.** `kcases` shows what the built-in list holds and lacks. A setting,
  a path or a threshold chosen "by the sweep" is chosen by its largest cases; where the best choice differs with
  a property of the input, let the file choose by that property (never by an exact shape of the list).
  `PROFILE by=range` shows where your file is slow among the inputs the list does not hold; `MEASURE
  cases=range` sets a change beside the banked best there.
- **Watch what a sweep costs.** Something in the file that is paid once per run of the tool (work done while the
  kernels are prepared, a search made at the first call) makes every later sweep dearer. The status says when
  the price of a sweep rose and since which experiment. A gain that takes a third of the remaining
  experiments with it has to be worth them.
- **"It is already near the limit" is a conclusion**, and so are "the tools cannot do X" and "nothing more can
  be gained". Each needs the measurement that bounds it: what the limit is, how you measured your distance from
  it, on more than one shape. Until then it goes in the notes under Assumed, and it stops nothing.
- **Never decide that a change is too large for the time left.** The status prints how long your own larger
  candidates took in this run, from the action before to their own sweep: that number, not an estimate, is the
  price of a build, and a build that fails leaves the banked best where it is. While the status says the clock
  holds a sweep, it holds an experiment. `work/` carries an unfinished file to the next session.
- An ended turn buys nothing: it is handed back to you, and if you end it again with nothing new to say, your
  session is over and a fresh session of you starts from the record. In the run's last minutes no session
  follows: the turn is then handed back to you until the clock ends.

## A later session

If earlier sessions of you worked on this run, you are a fresh reader. That is the most useful thing the run
has, on one condition: that you ask the record a question the sessions before you did not ask. A fresh session
that reads the notes, writes the same list of ideas as the one before it and finds them all measured adds
nothing. So:

1. Run `kstart`. It prints the clock and **the lens of this session**: one way of making a list by reading the
   banked file, the task's language or the record, which this run has not used yet. Follow it before anything
   else.
2. Read what the lens says to read and write the list it makes in a scratch file in `work/`: one line an item,
   nothing left out because you expect little of it.
3. `"$ASSAY" status` (read THE FLOOR, THE PRICE and OPEN) and `ktried WORD` for each item of your list: strike
   what was measured, with its exp number. An idea that was closed by one sweep of one build, by a probe on one
   shape, by an argument ("does not apply", "no true fact", "the compiler already does it") or by an
   expectation is not struck: it is open.
4. The status also prints the notes of the earlier sessions. What they concluded is Assumed until a run of
   yours tests it, wherever in the notes it stands; a line that names the largest part without the floor
   beside it is a guess.
5. Measure the items left, the ones that touch the most expensive routine first, one change per sweep. When the
   list is done and minutes are left, `kstart next` hands the next lens: a finished list is not the end of the
   turn.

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
  event id, and first of all the ACCOUNT, a few lines that say where the banked best's time goes by parts (the
  floor, which is the sweep with all of your routines taken out, and then each routine), each with the event
  that measured it. Nothing goes under Verified without an event id: "does not apply" and "no gain possible
  there" are not measurements.
  Under **Assumed**: your model of why, every rule of thumb, every "dead end" or "rejected" that rests on one
  sweep of one build, and every sentence that says something cannot be done or is near its limit. Under
  **Plan**: the ideas named and not yet measured, one line each, and nothing else: no results, no "low prior",
  no "closed". The Plan is the list the next session measures from its top, so an idea you would rather not
  build still goes there, and it leaves only with the exp number that measured it. The harness keeps the table
  of what was measured (`ktried`, `runs.tsv`): do not copy it into the notes, one line per experiment is what
  makes them too long to read. Do not rewrite the notes from scratch.
- Do the work yourself; do not start other agents.

## The task's statement

