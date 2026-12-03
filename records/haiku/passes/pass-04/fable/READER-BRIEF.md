# Brief for a reader of one pass-03 trial record (haiku arm)

You are reading part of the record of one graded trial so that the harness can be improved. You report
evidence; the analyst (not you) decides the changes. Do not change any file except your own report. Do not use
the network, do not look for the task's hidden tests, and do not open the FrontierRSI repository or website.
Do not try to infer what the grader's cases are. Do not start other agents.

## What ran

A fixed player (Claude Code, model `claude-haiku-5-5`, effort medium) had two hours on one H100 to make a GPU
attention kernel (forward and backward) as fast as possible in a restricted Python subset. The task statements:
`/srv/rsi/public/tasks/gpu-kernels/<task>/instruction.md`. The player ran under the ASSAY harness with the
pass-03 pack (`/srv/rsi/arms/haiku/passes/pass-03/pack/`, explained in its `PACK.md`; the player's brief is
`prompt/BRIEF.md`, which you should read first, it is short; the manual is
`/srv/rsi/arms/haiku/assay/CONSTITUTION.md`, section "Worlds that end at a clock"). In short:

- The player edits `work/candidate.py`. Code reaches the GPU only through four paid, predicted actions:
  `CHECK` (untimed correctness), `MEASURE` (timed sweep; `cases=all` is the ranked full sweep of 100 built-in
  cases; `cases=idx:..` or `cases=file:..` a part), `PROFILE by=FIELD`, `PROBE script=NAME.py` (a script of the
  player's own; `RESULT name=number` lines become readings). A Python interpreter from the shell is refused.
- **The rank.** Every full sweep gets a verdict: `NEW BEST` (gain above the noise band; the file is swept again,
  at a second seed and on a small "range panel", then banked), `NEW BEST by range` (a tie on the sweep that is
  a tenth faster on the range panel), `TIE` (a first sweep in the upper half of the band is swept again in the
  same action, with the banked best beside it), `SLOWER`, `REPEAT`, `unconfirmed`. The banked best is graded.
- **Taking a part out** (new in pass 03): a `MEASURE` of a file that is wrong on purpose fails its check but
  still reports the tool's time (`last.raw_ms`, `last.cut_ms`).
- `ktried` (free) lists what the run already measured. `kclock` (free): the live clock. `kstart` (free, new):
  the first command of every later session; it prints the clock and **the lens of this session**, one of six
  ways of reading (the most expensive loop line by line; the menu of admitted names and library options; the
  account by parts; the settings part by part; the reopened verdict; the range), or "none yet: write your
  design" while the banked file is a plain one, or a short instruction when under ten minutes are left.
- A module `pace` prints MODULE lines in the status: the clock, `RESUME CHECK`, and `THE RECORD`: when the best
  last moved, what each size of change (at most 3 changed lines, 4 to 14, 15 or more) has paid ("choose the next
  experiment from that yield, not from a rule"), and `NOT YET MEASURED` (a tie swept once, no PROBE since the
  banked file changed, no part ever taken out, no timed case list of the player's own, a banked file slower on
  the range panel). On receipts: `model` (three of the last six signed predictions had the wrong sign).
- **The Stop gate.** The run ends only at the clock. Every end of turn is blocked with a message ("ASSAY stop
  gate: ..."). The world counts **work only when the banked best is raised**. A session is kept while it raises
  the best between its stops and is **released after three blocks with no raise between them**; then a FRESH
  session (new context) starts with `RESUME.md`. No session starts in the last four minutes. The gate's note
  has three forms chosen by the record: (1) banked file still plain: "write the design you have in mind now";
  (2) an implementation banked: the yield by size of change, the price of a sweep beside the player's record of
  gain predictions ("held K of N"), "the idea you set aside as too small, too risky or too large is the one to
  build now"; (3) after three failed candidates since the best moved: "if you can name no further idea, do not
  invent one: buy the measurement that would give you one".

Results of this arm so far (graded ms, % of best; local = the banked full-sweep time on the built-in cases):

| pass | causal t1 | causal t2 | masked t1 | masked t2 |
|---|---|---|---|---|
| 01 | 109.2, 88.2% (local 44.92) | 107.6, 89.5% (43.89) | 63.72, 80.1% (22.71) | 58.64, 87.0% (22.12) |
| 02 | 114.2, 84.4% (46.51) | 108.5, 88.8% (43.82) | 69.06, 73.9% (24.17) | 56.10, 90.9% (20.80) |
| 03 | 112.1, 85.9% (44.84) | 116.4, 82.7% (47.75) | 62.41, 81.8% (21.78) | 59.25, 86.1% (19.67) |

The reward band begins at 90%. Pass 03 again changed a great deal and the grades did not move. Two things in
that table need explaining in particular. (a) Causal t2 ended at 47.75 ms locally, 4 ms behind what this arm's
causal trials reached in passes 01 and 02: what did it not find, or find late, and why? Causal t1 was still
raising its best at minute 110 (three raises in three minutes): why so late? (b) Masked t2 holds the arm's
fastest local file ever (19.67 ms) and was graded worse (59.25 ms) than the pass-02 file that was 20.80 ms
locally (56.10 ms). The grade is measured by the task's graders on their own sweep; we do not know its cases
and must not guess them. What we can ask of the record is: **what does the banked file assume about its inputs
that the statement does not promise?** Does it dispatch on exact shapes of the built-in list, tune thresholds
or settings to the built-in lengths, head dimensions, batch sizes, densities or block widths, take a slower
fallback elsewhere in the statement's range? Which raises of the best were changes of that kind (a gain on the
built-in list by specializing to it), and what did the range panel (`last.panel_ms`), the player's own case
lists and its own words say about them at the time?

## Where the record is

Trial directory: `/srv/rsi/arms/haiku/passes/pass-03/trials/<task>/<tN>/`

- `result.json`: the grade. `app-runs/assay-trial/launch.log`: the sessions. `app-runs/assay-trial/final.json`.
- `app-runs/assay-trial/run/`: the run directory. `runs.tsv` (every paid action: exp, min, action, cases, sha,
  status, ms, ms2, gain, rank, same_as, nrmse, gib, seconds, edit = changed lines against the banked best,
  novel = changed lines against the nearest file already swept, banked, note, ...), `exp/NNN/` (the file that
  ran, `out/` logs, `probe.out`, `profile.tsv`), `work/` (the player's files at the end, with its scratch lists
  and probe scripts), `best/candidate.py`, `.assay/NOTES.md` (the notes at the end), `.assay/events.jsonl` (the
  journal: one event per paid action with `predict`, `grade`, `note` = the player's `--because`,
  `observation`), `.assay/receipts/`, `.assay/activity.jsonl` (every command and hook refusal),
  `.assay/world_state/` (the hold file).
- `app-runs/assay-trial/sessions/`: `sessions.json` (per session: times, tokens, last message under
  `report.result`, `permission_denials`), `sN.prompt.md`, `sN.player.out`, `stop_gate.log.jsonl` (every decision
  of the Stop gate with its full message).
- `claude-projects/*/*.jsonl`: the raw transcripts, one per session. Thinking blocks are empty.
- **Digests, made for you:** `/srv/rsi/arms/haiku/passes/pass-04/fable/digests/<task>/<tN>/sNN.txt`, one text
  file per session, every line stamped `[minutes since trial start]` and `L<n>` (the n-th record of that
  session), with the player's text in full, its tool calls, and tool results cut to head and tail. Read these
  rather than the raw JSONL; go to the raw file, the journal or `exp/NNN/` when a cut hides what you need.
  Cite as `sNN:L<n>`, `eN` (journal event id), `exp NNN`.
- Summaries: `/usr/bin/python3 /srv/rsi/arms/haiku/passes/pass-04/fable/tools/summ.py <trial dir>` (sessions,
  every raise of the banked best) and `.../tools/sessions.py <trial dir>` (per session: start, length, minutes
  to the first paid action, paid actions, gate-block lines (each block appears three times in a transcript, so
  divide by 3), idle tail).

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
   specialization to the built-in shapes, a removal of unneeded work), where the last real gain was. What did
   the player believe the sweep's time is spent on, and was that belief measured?
2. **Where the minutes went.** For your sessions, the wall clock by category, with counts and minutes: (a)
   settings of the banked design, (b) a new construction written and swept, (c) PROFILEs, (d) PROBEs (what
   each was for: parts, a grid of settings, a comparison, an account), (e) CHECKs, (f) parts taken out
   (`raw_ms`/`cut_ms`), (g) confirmation sweeps and second looks inside an action, (h) repeats and re-buys of
   results the record already held, (i) reading at session start (`kstart`, the code, the status, `ktried`,
   the notes), (j) writing notes, (k) answering the Stop gate with text, (l) failed builds (compile errors,
   source rejections, failed checks): how many and how many minutes.
3. **The first session (reader A).** How many minutes passed before the player's own implementation was first
   swept, and before it was banked? What did the player do before that (did the brief's talk of measuring delay
   it)? When did the first session first try to stop, and with what words? What did each form of the gate's
   note get: a build, a measurement, a refusal? Did the first session raise the best after its first block?
4. **The gate's note.** For each session: how many blocks, which form of the note, the player's words at each
   (quote the strongest), what it bought in answer, and whether that raised the best. Did the player treat
   "held K of N" as information? Did any session argue with the gate or declare it could not be satisfied?
   Was anything bought only to satisfy the note?
5. **The lenses (readers B and C).** For every later session: its number, the lens `kstart` gave it, the list
   it wrote (general words), what `ktried` struck, what it measured, whether it raised the best, and whether
   the raise came from the lens (does the `--because` or the list tie the change to it?) or from somewhere
   else. Which lenses produced raises and which produced only reading? Did two consecutive sessions write the
   same list? Did a lens mislead (for example "the settings" producing only ties, "the range" spending minutes
   on shapes without any use of the result)? How long from session start to its first new candidate?
6. **NOT YET MEASURED and the yield line.** Which items were shown; for each, bought or not, how soon, and
   whether what it showed was used by a later candidate (quote the `--because`). Did the player quote or use
   the yield by size of change when choosing what to build?
7. **Parts taken out and probes.** Every `raw_ms`/`cut_ms` run: what was removed, what it showed, and what the
   player did with the number. Every PROBE: what it timed, whether its prediction named a number, and whether a
   later candidate used it. Does the notes' ACCOUNT exist, with event ids, and is it right (do its parts add up
   to the sweep; was the remainder outside the player's routines ever identified)? Did a probe mislead (a probe
   result on one shape that the sweep reversed)?
8. **Ties, second looks, range.** How many TIEs; how many got the second look inside their action and how those
   resolved; raises that came out of a second look; `NEW BEST by range` (any?); `unconfirmed` (what failed, and
   what the player did); positive ties dropped; did the player repeat ties by hand. How long does a NEW BEST
   action take?
9. **Settings and specialization.** How many candidates were changes of at most 3 lines (settings, constants,
   thresholds)? How many raises came from them, and how much time in total? Were settings chosen per exact
   shape of the built-in list (a table keyed on the lengths, head dimensions or batch sizes the list holds)? Did
   the player tune by a probe grid on the built-in shapes only? Quote where the player says it is fitting the
   built-in list, or says it must not. What does the final file do for a shape in the statement's range that
   the built-in list does not hold (another length, another head dimension, another batch or head count)?
   Would it be slow there, or wrong? Did any of the player's own range lists test that, and what was done with
   the result?
10. **Predictions.** Share of full-sweep predictions on a changed file that named a signed gain; how often they
    held; the `model` receipt line (count, reaction).
11. **The end of the clock.** What the sessions of the last fifteen minutes did; sessions with no or one paid
    action and why (quote); the clock left unused at the end; any raise in the last ten minutes and what found
    it; anything left unmeasured that the player named at the end.
12. **What the harness cost.** Hook refusals (`.assay/activity.jsonl`, `permission_denials`), actions refused by
    the world, source rejections, anything in the brief, a module line, a verdict note, `kstart` or the gate's
    message that sent the player the wrong way (quote it), any statement where the player misread the harness.
13. **Wrong or untested beliefs.** Each belief about where the time goes or what cannot be done that was held
    without a test, with the quote and for how long, and whether a later measurement contradicted it. Limits
    declared ("near the roofline", "the floor", "local optimum"): where filed in the notes (Verified or
    Assumed), with or without an event id. Ideas named in notes or text and never built, and the reason given.
14. **Notes.** How `.assay/NOTES.md` grew; its size; whether the Plan held untried ideas at the end; whether
    later sessions used the Plan or the ACCOUNT; a stale or wrong line that misled a later session.
15. **Compared with the best moments.** Which minutes of your sessions were the player at its best (a real
    diagnosis leading to a real gain)? What had the harness given it at that moment (a lens, a probe, a gate
    block, a second look, a cut)? This is as important as the breaks.

Then give your own reading: the three or four breaks that cost this trial the most, each with the layer whose
change would have prevented it (1 constitution: how to learn any world; 2 modules: reasoning in code over the
record; 3 registry, adapter, brief, session policy and Stop gate: this world's binding and the operator's
layer; 4 the player's own states and notes; 5 the model itself), and say plainly what in your view the harness
could not have fixed. Say also what in this harness you would **remove** because it cost more than it bought.

## Your report

Write the full report to the file named in your task prompt (Markdown, evidence inline, no padding, no kernel
code), then return a summary of at most 900 words with the key numbers and quotes. Count things with scripts
where you can (`runs.tsv` and `events.jsonl` are easy to parse) rather than estimating, and say when a number
is an estimate.
