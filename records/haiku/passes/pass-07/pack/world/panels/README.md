# panels: the range panel of each task

One case list per task: a second sample of the range the task's statement supports, made of what the task's
built-in list does not hold. It is the task's own tool on these cases, timed. The world script uses it in
three places (`kernel_world.py`, `act_tool`), and the player can read it (`range_cases.json` in the run
directory, and the free command `kcases` sets it beside the built-in list):

- **Validity.** Before a file becomes the banked best it must pass the panel's check. When the timed run of the
  panel fails, the untimed check (`--correctness-only`) of the same cases decides.
- **A tie on the built-in sweep.** A file that ties on the sweep and is faster on the panel than the banked best
  (timed again beside it), beyond the noise of the panel, is confirmed and banked: `NEW BEST by range`.
- **A gross loss.** A file that gains on the built-in sweep and is slower on the panel than the banked best by
  more than a tenth, and by more than twice its relative gain on the sweep, is not banked: it won one corner
  of the statement's range and lost far more elsewhere. (The first smoke of pass 04 banked a file that gained
  5% on the built-in sweep and was 2.4 times slower on the panel; the rule was added after it.)
- **A reading.** `MEASURE cases=range` times the working file on the panel with the banked best beside it;
  `last.panel_ms` and `best.panel_ms` are the panel's times; a banked file that is slower on the panel than the
  one it replaced by less than that is banked and named in the status. Apart from these the built-in sweep
  alone ranks.

Where the cases come from: the task's public statement and the composition of the task's public built-in list,
and nothing else. Every value is inside the range the statement gives (or, where the statement gives no range,
a value the task's public case validator accepts), and every case is a shape the built-in list does not hold:
a boundary's neighbour by one, a combination the list lacks, a size in a stretch of the range where the list
is empty. Nothing here comes from a graded run, nothing is fitted to a grade, and nothing is a setting of a
solution: the panel says "this is also in the range the statement asks you to support".

**The masked task (13 cases).** Its built-in list holds batch 1 and 8 heads in all of its cases, two head
dimensions, no length between 3072 and 8191, and the larger head dimension in every case above length 3072
(tabulated from `/app/practice_cases.json`; `kcases` prints the same table in a run). The statement supports
every length from 256 to 8,192 and says that the block width "varies separately from head dimension"; it gives
no range for batch, heads or head dimension, and the public case validator admits any positive value. So the
panel holds: the boundaries and their neighbours with other batch and head counts (cases 1 to 7); three small
cases at head dimensions other than the list's two (pass 03); and, since pass 04, three cases at sizes the list
leaves empty: the longest length at the smaller head dimension, and two lengths inside the empty stretch, one
of them with two batches. The reason is in the pass-04 analysis: on a list whose total is mostly one corner of
the range, a choice made by the total is made by that corner, and a repair for another corner "does not show"
on a list that has no case there. With these cases it shows.

**The causal task (7 cases).** Its built-in list varies batch, heads, head dimension and length together; the
panel holds the boundaries' neighbours in combinations the list lacks. Unchanged since pass 00.

A task with no file here is confirmed by the second seed alone.

## The scale list (pass 07)

`<task>.scale.json`, copied to `scale_cases.json` in the run directory: the joint corner of the statement's
range, for a task whose built-in list does not hold it. The range panel varies each field at its boundaries,
with small batch and head counts at the long lengths; its largest case has the same batch x heads x length^2
as the built-in list's largest. What a file allocates, and how wide its indices must be, grow with that
product, and a file can be correct on both lists and wrong or over the statement's memory limit above them
(pass 06: a banked file that kept a buffer of that size per batch and head was graded invalid; the grader
gives no reason, so whether size was the cause is not known). The world script runs a file of the player's own
on the list untimed, the first time it passes a full sweep and at every confirmation (`kernel_world.py`,
`scale_file`); a plain file (a call into the library) is not asked.

**The masked task (1 case).** The longest length the statement supports, with three batches and sixteen
heads: batch and head counts the panel already uses, since the statement gives no range for them. **The causal
task** has no scale list: its public built-in list already holds its largest length with its largest batch
and head counts. Nothing here comes from a graded run, and I do not know whether the graders' sweep holds an
input of this size.
