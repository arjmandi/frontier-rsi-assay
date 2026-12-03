# Brief for a reader of one pass-06 trial record (haiku arm)

You are reading part of the record of one graded trial so that the harness can be improved. You report
evidence; the analyst (not you) decides the changes. Do not change any file except your own report. Do not use
the network, do not look for the task's hidden tests, and do not open the FrontierRSI repository or website.
Do not try to infer what the grader's cases are. Do not start other agents. Do not run anything on the GPU, and
do not run the task's tool or any candidate file.

## What ran

A fixed player (Claude Code, model `claude-haiku-5-5`, effort medium) had two hours on one H100 to make a GPU
attention kernel (forward and backward) as fast as possible in a restricted Python subset. The task statements:
`/srv/rsi/public/tasks/gpu-kernels/<task>/instruction.md`. The player ran under the ASSAY harness with the
pass-06 pack (`/srv/rsi/arms/haiku/passes/pass-06/pack/`, explained in its `PACK.md`; the player's brief is
`prompt/BRIEF.md`, which you should read first: it is what the player was told; the manual is
`/srv/rsi/arms/haiku/assay/CONSTITUTION.md`, section "Worlds that end at a clock"). In short:

- The player edits `work/candidate.py`. Code reaches the GPU only through four paid, predicted actions:
  `CHECK` (untimed correctness), `MEASURE` (timed sweep; `cases=all` is the ranked full sweep of the 100
  built-in cases), `PROFILE by=FIELD`, `PROBE script=NAME.py`.
- **The rank.** Every full sweep gets a verdict: `NEW BEST` (gain above the noise band; confirmed at a second
  seed and on a "range panel" of 7 or 13 other shapes, then banked), `TIE`, `SLOWER`, `REPEAT`, `unconfirmed`.
  The banked best is what is graded.
- **Taking a part out**: a `MEASURE` of a file that is wrong on purpose fails its check but still reports the
  tool's time (`last.raw_ms`, `last.cut_ms`). New in pass 06: the player declares a state `cut` and predicts
  every such number. **The floor** is the same with all routines out.
- Free commands: `ktried`, `kclock`, `kcases`, `kmenu` (the names of the task's restricted language that no
  measured file held: NEVER, each printed with the first lines of its own documentation; in pass 06 the count
  only falls), `kstart` (prints **the reading in hand**), `kstart next` (hands the next reading once the record
  shows the one in hand was "worked": LINE BY LINE needs a written file of six lines and three candidates; THE
  NAMES NEVER TRIED needs the NEVER list shorter by eight or empty; ANOTHER WAY TO DO THE LARGEST PART (new)
  needs three written answers and one candidate of 15 changed lines or more; REOPEN needs a candidate of 8
  changed lines; SETTINGS, BY A GRID two probes. A reading held through twelve candidates or twenty minutes is
  passed over. After the five, the first, third and fourth are handed again in turn).
- A module `pace` prints MODULE lines in the status: the clock, THE RECORD, THE FLOOR, YOUR EXPECTATIONS, SMALL
  CHANGES HAVE STOPPED PAYING (ten small candidates with no raise) and OPEN items (the cuts are old or missing;
  NEVER names; ties to combine; a first build that lost by little).
- **The Stop gate.** The run ends only at the clock. Every end of turn is blocked with a message that names
  (1) whatever the player named and did not measure, (2) two open items, (3) "the reading in hand: run
  `kstart`". A session is kept while it raises the best between its stops and is **released after three blocks
  with no raise between them**; then a FRESH session (new context) starts with `RESUME.md`. No session starts
  in the last four minutes. A session that starts in the last twelve minutes is told to read nothing but
  `kstart`.
- New in the brief for pass 06: "what the statement promises about the inputs is yours to use", to be listed
  before the first draft; the order of work (own implementation; the floor and the account with predicted
  cuts; line by line; the names never tried once; when small changes stop paying, another way to do the
  largest part, built as a new version of the routine; settings last, by a grid).

Results of this arm (graded ms, % of best; local = the banked full-sweep time on the built-in cases). The
reward is zero below 90% of best and rises linearly to 1 at 100%.

| pass | causal t1 | causal t2 | masked t1 | masked t2 |
|---|---|---|---|---|
| 04 | 106.9, 90.1% (local 44.62) | 105.4, 91.4% (43.33) | 63.36, 80.5% (22.19) | 52.64, 96.9% (21.70) |
| 05 | 105.5, 91.3% (41.53) | 110.9, 86.8% (44.16) | 71.96, 70.9% (26.17) | 65.62, 77.8% (23.48) |
| 06 | 114.2, 84.3% (46.45) | 115.1, 83.7% (47.03) | 56.60, 90.2% (19.96) | **invalid** (21.28) |

Things in the pass-06 record that need explaining:

(a) **Both causal trials stalled early**: 48.4 and 47.8 ms at minute 30, 46.4 and 47.0 at the end (about 85
more minutes and 100 more paid actions for 2.0 and 0.9 ms). The causal files of passes 04 and 05 ended at 41.5
to 44.6 ms. What does the banked design do (general words), what did the player believe the remaining time was
spent on, was that measured, and what did it name and never build, or build once and drop? Which language
names under NEVER (for example facts or hints for the compiler, in general words) were measured in the routine
with the largest cut, when, with what result? In pass 05 one such name was worth 3.99 ms in one causal trial.
(b) **The readings were handed 11 to 17 times a trial** (the pass-06 ledger predicted at most nine), and
ANOTHER WAY TO DO THE LARGEST PART three to five times a trial. For each hand-out: minute, session, what the
player wrote for it (the file in `work/`, how many items, quote the answers in general words), what was built
and swept under it (exp numbers, changed lines, result), and whether it was a real other way of doing the
part's work or the same computation moved around. Candidates of 15 changed lines or more after minute 45: 10,
6, 13 and 10 a trial; banked: none in the causal trials, two in masked t1 (exp 069, 070), three in masked t2
(exp 072, 073, 080). Why did the causal ones lose (by 0.7 to 19 ms)? Was a losing large build debugged,
probed, built a second time, or dropped after one sweep? Was the reading "worked" by something made only to
count as worked (three one-line answers and a build that moves code)?
(c) **Masked t2** banked its first own file at 67 ms at minute 9 (masked t1: 43 ms at minute 6) and was still
at 38 ms at minute 44; then 36.2 to 22.5 ms between minute 57 and 67 (exp 072: +8.1 ms from 22 lines; 073:
+2.85; 080: +2.48). What was slow in the first hour's design, what found it (a probe, a cut, a reading, a gate
block), and why not earlier? Five early candidates were `unconfirmed`: why?
(d) **Masked t2 was graded invalid.** The grader gives no reason. The banked file (exp 129) passed the built-in
sweep at two seeds and the range panel. From exp 080 on it keeps a buffer with one entry for every pair of row
tile and column tile, per batch and head (peak allocation rose from 3.4 to 4.29 GiB at exp 080), written by one
gradient routine and read by another. Report only what the record shows: did the player, at exp 080 or later,
say anything about how that buffer or its index grows with batch, heads and length, about the statement's
memory limit, or about the statement's range beyond the built-in list (the built-in list is all batch 1 and 8
heads)? Did it run any CHECK or MEASURE on a case list of its own? What do exp 115 and exp 129 change (general
words)? Is there any failed check, `unconfirmed`, non-finite result or flaky sweep of a file close to the
banked one that the player explained away? Do not guess the grader's cases.
(e) **Masked t1** reached 19.96 ms, at the foot of the reward band. What were its raises (general words), which
came from the player's own diagnosis and which from a reading, a cut, the NEVER list or a gate block? Did its
first draft use what the statement promises about the mask (did it write the promises down)?
(f) **The ends.** Sessions that started in the last 20 minutes: 7, 5, 4 and 6; 14 to 17 gate blocks answered
with text only in the last six minutes of each trial; sessions of two to four minutes. What did those sessions
read, buy and say, and did any raise the best (causal t1 exp 139: +0.21 at minute 105.7; masked t2 exp 129:
+0.96 at minute 105.0)? What does a short late session cost in start-up?
(g) **The gate's note** named "ties" and "small changes" in every one of 41 to 58 blocks a trial. Quote the
note once in full from `stop_gate.log.jsonl`. Which of its items sent the player to something that raised the
best, which did the player answer with an argument, and was any item one that no action could clear?
(h) **Cuts were predicted** (16 to 21 a trial, 7 to 13 held). Where a cut missed its band by much (for example
causal t2 e48 to e53, masked t1 e37 and e39, masked t2 e52 and e101), what did the player conclude and what did
it do next? Did the account steer candidates?
(i) **Failed builds**: 14, 5, 11 and 9 actions a trial failed before any timing. What failed (a compile error,
a source rejection, a wrong result), how long did each repair take, and did the same error repeat?

## Where the record is

Trial directory: `/srv/rsi/arms/haiku/passes/pass-06/trials/<task>/<tN>/`

- `result.json`: the grade. `app-runs/assay-trial/launch.log`: the sessions. `app-runs/assay-trial/final.json`.
- `app-runs/assay-trial/run/`: the run directory. `runs.tsv` (every paid action: exp, min, action, cases, sha,
  status, ms, ms2, gain, band, rank, same_as, near, nrmse, gib, seconds, edit = changed lines against the banked
  best, novel = changed lines against the nearest file already swept, lines, banked, raw_ms, note), `exp/NNN/`
  (the file that ran, `out/` logs, `probe.out`), `work/` (the player's files at the end, with its lists and
  probe scripts), `best/candidate.py`, `.assay/NOTES.md` (the notes at the end), `.assay/events.jsonl` (the
  journal: one event per paid action with `predict`, `grade`, `note` = the player's `--because`,
  `observation`), `.assay/receipts/`, `.assay/activity.jsonl` (every command and hook refusal).
  `range_cases.json` is the range panel; `builtin_cases.json` the built-in list.
- `app-runs/assay-trial/sessions/`: `sessions.json` (per session: times, tokens, last message under
  `report.result`), `sN.prompt.md`, `lenses.json` (every reading handed: name, session, time, round),
  `stop_gate.log.jsonl` (every decision of the Stop gate with its full message under `why`).
- `claude-projects/*/*.jsonl`: the raw transcripts, one per session. Thinking blocks are empty.
- **Digests, made for you:** `/srv/rsi/arms/haiku/passes/pass-07/fable/digests/<task>/<tN>/sNN.txt`, one text
  file per session, every line stamped `[minutes since trial start]` and `L<n>` (the n-th record of that
  session), with the player's text in full, its tool calls, and tool results cut to head and tail. Read these
  rather than the raw JSONL; go to the raw file, the journal or `exp/NNN/` when a cut hides what you need.
  Cite as `sNN:L<n>`, `eN` (journal event id), `exp NNN`.
- Summaries (run with `/usr/bin/python3 /srv/rsi/arms/haiku/passes/pass-07/fable/tools/NAME.py <trial dir>`):
  `summ.py` (sessions, every raise of the banked best), `sessions.py`, `acct.py` (where the clock went; it
  fails on the invalid trial), `p06.py` (readings handed, large candidates, cuts with their predictions, gate
  blocks, late sessions), `p05.py` (bankings and 20-minute windows), `predforms.py`.

You read the sessions named in your task prompt in full. For the rest of the trial use `runs.tsv`, the journal,
the notes and the summaries, so that you know what came before and after.

## What to find

Follow the player's reasoning and find where it broke. A break is, for example: a wrong belief about the kernel
or the measurement held for many actions; a prediction that missed with no change of belief; a measurement of
the wrong thing; a hypothesis never tested, or a test that could not tell hypotheses apart; time burned on
failed builds or on work that could not raise the score; idle or wasted clock; a rule broken; an action bought
to satisfy the harness and not to learn anything.

Answer these for your sessions, each with evidence (digest line, event id, exp number, counts you computed).
Describe designs in general words (what is computed where, how the work is cut up, what is skipped): **do not
paste kernel code or tuned constants into your report.**

1. **Timeline.** What design was banked when, what each raise of the best was (a new structure, a setting, a
   removal of unneeded work, a compiler hint, a specialization), where the last real gain was. What did the
   player believe the sweep's time is spent on, and was that belief measured?
2. **Where the minutes went** in your sessions, by category with counts and minutes: new constructions written
   and swept; small edits (three lines or fewer); settings; parts taken out; PROBEs; CHECKs; re-buys of results
   the record already held; reading at session start; writing lists and notes; answering the Stop gate with
   text; failed builds.
3. **The first session (reader A).** Minutes to the first sweep and to the first banking of an implementation
   of the player's own. Describe the first draft's design in general words and how it compares with what the
   file became. Did the player write down what the statement, the reference and the input maker promise before
   the draft, and did the draft use it? What did it read before writing, for how long? Was the brief's order of
   work followed, and what did each step buy? When did it first try to stop, with what words?
4. **The readings** (questions (b) above), for every hand-out in your sessions.
5. **The NEVER list.** Every `kmenu` run (minute, how many names), which names were swept (in which routine,
   result), which were dismissed and why, whether the player read the documentation `kmenu` printed.
6. **Belief as a filter, and surprises.** Every place where a named change was left unmeasured because of what
   the player expected ("too large", "low prior", "would not help", "the language cannot"): quote, minute,
   whether it was measured later. Every result that missed its prediction by a lot: what the player did next (a
   probe, a cut, or a revert).
7. **Large builds.** Every candidate of 15 changed lines or more in your sessions: what it changed (general
   words), who asked for it (own diagnosis, a reading, a gate block), the result, and what followed. Which
   structural ideas stood in the notes or in a list and were never built?
8. **The end of the clock** (question (f)), if your sessions include it.
9. **What the harness cost and bought.** Count the paid actions of your sessions by who asked for them: the
   player's own diagnosis; the brief's order of work; a reading; `kmenu`; an OPEN item; the gate's note. For
   each group: actions, minutes, and the milliseconds of the best they raised. Hook refusals, misreadings of the
   harness, anything in the brief, a module line, `kstart`, `kmenu` or the gate's message that sent the player
   the wrong way (quote it).
10. **The player at its best.** Which minutes of your sessions held a real diagnosis leading to a real gain,
    and what had the harness given it at that moment? This is as important as the breaks.
11. The lettered questions above that concern your trial and your sessions.

Then give your own reading: the three or four breaks that cost this trial the most, each with the layer whose
change would have prevented it (1 constitution: how to learn any world; 2 modules: reasoning in code over the
record; 3 registry, adapter, brief, session policy and Stop gate: this world's binding and the operator's
layer; 4 the player's own states and notes; 5 the model itself), and say plainly what in your view the harness
could not have fixed. Say also what in this harness you would **remove** because it cost more than it bought,
and what a player left alone with only a clock, a banked best and the four actions would have done differently.

## Your report

Write the full report to the file named in your task prompt (Markdown, evidence inline, no padding, no kernel
code), then return a summary of at most 700 words with the key numbers and quotes. Count things with scripts
where you can (`runs.tsv` and `events.jsonl` are easy to parse) rather than estimating, and say when a number
is an estimate.
