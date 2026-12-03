# Brief for a reader of one pass-04 trial record (haiku arm)

You are reading part of the record of one graded trial so that the harness can be improved. You report
evidence; the analyst (not you) decides the changes. Do not change any file except your own report. Do not use
the network, do not look for the task's hidden tests, and do not open the FrontierRSI repository or website.
Do not try to infer what the grader's cases are. Do not start other agents. Do not run anything on the GPU.

## What ran

A fixed player (Claude Code, model `claude-haiku-5-5`, effort medium) had two hours on one H100 to make a GPU
attention kernel (forward and backward) as fast as possible in a restricted Python subset. The task statements:
`/srv/rsi/public/tasks/gpu-kernels/<task>/instruction.md`. The player ran under the ASSAY harness with the
pass-04 pack (`/srv/rsi/arms/haiku/passes/pass-04/pack/`, explained in its `PACK.md`; the player's brief is
`prompt/BRIEF.md`, which you should read first; the manual is `/srv/rsi/arms/haiku/assay/CONSTITUTION.md`,
section "Worlds that end at a clock"). In short:

- The player edits `work/candidate.py`. Code reaches the GPU only through four paid, predicted actions:
  `CHECK` (untimed correctness), `MEASURE` (timed sweep; `cases=all` is the ranked full sweep of the 100
  built-in cases; `cases=range` times the file on a 7- or 13-case "range panel" beside the banked best;
  `cases=idx:..` or `cases=file:..` a part), `PROFILE by=FIELD`, `PROBE script=NAME.py` (a script of the
  player's own; `RESULT name=number` lines become readings, the first four also `probe.v1` to `probe.v4`).
- **The rank.** Every full sweep gets a verdict: `NEW BEST` (gain above the noise band; the file is swept again,
  at a second seed and on the range panel, then banked), `NEW BEST by range`, `NEW BEST: your own file at
  parity`, `TIE`, `SLOWER`, `REPEAT`, `unconfirmed` (also: a gain on the sweep that is far slower on the range
  panel is refused). The banked best is what is graded.
- **Taking a part out**: a `MEASURE` of a file that is wrong on purpose fails its check but still reports the
  tool's time (`last.raw_ms`, `last.cut_ms`).
- Free commands: `ktried` (what the run measured, with reasons), `kclock`, `kstart` (first command of every
  later session; prints **the lens of this session**: LINE BY LINE, THE MENU, EVERY CALL, SETTINGS TWO AT A
  TIME, REOPEN, or THE LAST MINUTES when under twelve minutes are left), `kmenu` (new: the names the task's
  restricted language admits that no file of the run has used), `kcases` (new: what the built-in case list is
  made of and lacks, and the range panel case by case).
- A module `pace` prints MODULE lines in the status: the clock, `RESUME CHECK`, `THE RECORD`, `YOUR
  EXPECTATIONS` (how many raises of the best the player had predicted to tie or to lose; how many signed
  predictions held; how many predictions held zero in their band) and `OPEN` (ties with a gain above zero to
  combine; constructions swept once that lost by little and were never built on; names never used; a banked
  file slower on the range panel).
- **The Stop gate.** The run ends only at the clock. Every end of turn is blocked with a message ("ASSAY stop
  gate: ..."). A session is kept while it raises the best between its stops and is **released after three
  blocks with no raise between them**; then a FRESH session (new context) starts with `RESUME.md`. No session
  starts in the last four minutes, and the session running then is held until the last 75 seconds. The gate's
  note (new wording in pass 04): whatever you named and did not measure is built and measured, whatever you
  expect of it; then the first open item of the record; then "a list made by enumeration ... which is work and
  not the end of the turn".
- New in the brief and the manual for pass 04: remove before you tune; settings two at a time; a first build is
  compared with a first build and an idea is closed by two builds that lose; ties on the gaining side are
  measured together; know what your sample is made of; always predict a number with its sign, and never let the
  prediction decide what is measured; seven declared states.

Results of this arm (graded ms, % of best; local = the banked full-sweep time on the built-in cases):

| pass | causal t1 | causal t2 | masked t1 | masked t2 |
|---|---|---|---|---|
| 02 | 114.2, 84.4% (local 46.51) | 108.5, 88.8% (43.82) | 69.06, 73.9% (24.17) | 56.10, 90.9% (20.80) |
| 03 | 112.1, 85.9% (44.84) | 116.4, 82.7% (47.75) | 62.41, 81.8% (21.78) | 59.25, 86.1% (19.67) |
| 04 | 106.9, 90.1% (44.62) | 105.4, 91.4% (43.33) | 63.36, 80.5% (22.19) | 52.64, 96.9% (21.70) |

The reward is zero below 90% of best and rises linearly to 1 at 100%, so each point above 90 is worth a tenth
of the whole reward. Pass 04 is the arm's best pass. Things in that table that need explaining:

(a) **Masked t1 and t2 are 2% apart locally (22.19 and 21.70 ms) and nearly equal on the range panel (6.3 and
6.1 ms), and were graded 20% apart (63.4 against 52.6 ms).** The grade is measured by the task's graders on
their own sweep; we do not know its cases and must not guess them. What we can ask of the record is: **what
does each banked file assume about its inputs that the statement does not promise, and where in the statement's
range does it take a slower path?** (A fallback to the plain library call for some head dimensions, lengths,
batch or head counts; a path with padding or copies; a buffer whose size grows with the square of the length;
settings fitted to the built-in list.) When was each such path written, was it ever timed by itself, what did
`kcases`, the panel time (`last.panel_ms`) and `MEASURE cases=range` show about it, and what did the player say?
(b) **Masked t1 banked nothing after minute 51.6**: 91 more candidates, 64 minutes. What were they, and why
did none pass? What did the player believe about where the remaining time was?
(c) **Causal t2 gained 2.68 ms at minute 97.5 with a two-line change**, the largest late raise of the arm.
What was it (general words), what led to it (a lens, `kmenu`, a list, the gate, an accident), and why did it
take 97 minutes? Did causal t1 ever try the same kind of change? Causal t1 moved only 45.43 to 44.62 ms
between minute 25 and the end: on what did it spend those 90 minutes?
(d) **The ends.** Each trial finalized 190 to 311 s before the deadline; the last session of three trials was
blocked 14 to 16 times; masked t1 ran five sessions of 1 to 4 minutes after minute 106.

## Where the record is

Trial directory: `/srv/rsi/arms/haiku/passes/pass-04/trials/<task>/<tN>/`

- `result.json`: the grade. `app-runs/assay-trial/launch.log`: the sessions. `app-runs/assay-trial/final.json`.
- `app-runs/assay-trial/run/`: the run directory. `runs.tsv` (every paid action: exp, min, action, cases, sha,
  status, ms, ms2, gain, rank, same_as, nrmse, gib, seconds, edit = changed lines against the banked best,
  novel = changed lines against the nearest file already swept, banked, note, ...), `exp/NNN/` (the file that
  ran, `out/` logs, `probe.out`, `profile.tsv`), `work/` (the player's files at the end, with its scratch lists
  and probe scripts), `best/candidate.py`, `.assay/NOTES.md` (the notes at the end), `.assay/events.jsonl` (the
  journal: one event per paid action with `predict`, `grade`, `note` = the player's `--because`,
  `observation`), `.assay/receipts/`, `.assay/activity.jsonl` (every command and hook refusal),
  `.assay/world_state/` (the hold file). `range_cases.json` is the range panel; `builtin_cases.json` the
  built-in list.
- `app-runs/assay-trial/sessions/`: `sessions.json` (per session: times, tokens, last message under
  `report.result`, `permission_denials`), `sN.prompt.md`, `sN.player.out`, `stop_gate.log.jsonl` (every decision
  of the Stop gate with its full message).
- `claude-projects/*/*.jsonl`: the raw transcripts, one per session. Thinking blocks are empty.
- **Digests, made for you:** `/srv/rsi/arms/haiku/passes/pass-05/fable/digests/<task>/<tN>/sNN.txt`, one text
  file per session, every line stamped `[minutes since trial start]` and `L<n>` (the n-th record of that
  session), with the player's text in full, its tool calls, and tool results cut to head and tail. Read these
  rather than the raw JSONL; go to the raw file, the journal or `exp/NNN/` when a cut hides what you need.
  Cite as `sNN:L<n>`, `eN` (journal event id), `exp NNN`.
- Summaries: `/usr/bin/python3 /srv/rsi/arms/haiku/passes/pass-05/fable/tools/summ.py <trial dir>` (sessions,
  every raise of the banked best), `.../tools/sessions.py <trial dir>`, `.../tools/acct.py <trial dir>` (where
  the clock went), `.../tools/holdyield.py`, `.../tools/panel.py` (panel time of every file that had one),
  `.../tools/predforms.py` (forms of the predictions).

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
   specialization to the built-in shapes, a removal of unneeded work, support for more of the input range),
   where the last real gain was. What did the player believe the sweep's time is spent on, and was that belief
   measured?
2. **Where the minutes went** in your sessions, by category with counts and minutes: settings of the banked
   design; new constructions written and swept; PROFILEs; PROBEs; CHECKs; parts taken out; confirmations;
   re-buys of results the record already held; reading at session start; writing notes and scratch lists;
   answering the Stop gate with text; failed builds (compile errors, source rejections, failed checks).
3. **The first session (reader A).** Minutes to the first sweep and to the first banking of an implementation
   of the player's own. Did it "remove before tuning" (did it read its own loop and remove work before its
   first grid of settings)? When did it first try to stop, with what words? What did the gate's note get?
4. **The gate's note.** For each session: how many blocks, the player's words at each (quote the strongest),
   what it bought in answer, and whether that raised the best. Did any session quote the note or the manual as
   a reason to stop, argue with the gate, or declare it could not be satisfied? Was anything bought only to
   satisfy the note? Blocks answered with text only: how many, and what the texts say.
5. **The lenses and the lists (readers B and C).** For every later session: its number, the lens `kstart` gave
   it, the list it wrote in `work/` (how many items, made by enumeration or by choice, how many marked "does
   not apply" and with what reasons), how many items reached a full sweep, whether it raised the best, and
   whether the raise came from the lens. Which lenses produced raises and which only reading or rote sweeps?
   Is there a list "written to be struck" (every line "does not apply")? Were list items swept in a row with
   no reading of the results?
6. **`kmenu` and `kcases`.** Every run of each: at what minute, what the player did with the output. For
   `kmenu`: which names reached a sweep, which were dismissed without one and why, and whether any raise's
   `--because` names a `kmenu` item. For `kcases` and the range panel: did the player make any choice depend on
   a property of the input because of them; did it run `MEASURE cases=range` (when, why, what it showed); did it
   look at which panel cases its file handles slowly; did it ever time its fallback path?
7. **Belief as a filter.** Every place where the player left a named change unmeasured because of what it
   expected ("low prior", "expect a tie", "no mechanism", "a guess", "too small", "too large for the time
   left", "too risky"): quote, minute, and whether it was measured later and what it gave. Count them. Also the
   opposite: changes measured although the player expected nothing, and what they gave. Did the player quote or
   use the status line on its own expectations?
8. **Remove, tune, combine, rebuild.** Did the player combine ties with a gain above zero (how often, with
   what result)? Did it build a second version of a construction that lost its first sweep (how often, result)?
   Did it write "rejected", "dead end" or "closed" for an idea one build had measured? Settings: one at a time
   or in pairs, on one shape or several, by probe or by sweep? How many candidates were changes of at most 3
   lines, how many raises came from them? After minute 60: were the candidates new ideas or re-sweeps of
   variants of things already measured (the retune)?
9. **Parts taken out and probes.** Every `raw_ms`/`cut_ms` run and every PROBE: what it measured, whether its
   prediction named a number, whether a later candidate used it. Does the notes' ACCOUNT exist, with event ids,
   and do its parts add up to the sweep? Did a probe mislead?
10. **Predictions.** Share of full-sweep predictions on a changed file with a band that excludes zero; how
    often they held; what the player wrote when a prediction missed by much (did any miss change a belief?).
11. **The end of the clock.** What the sessions of the last fifteen minutes did; sessions with no or one paid
    action and why (quote); the hold in the last four minutes (how many blocks, what the player answered, what
    it bought); the clock left unused at the end; anything left unmeasured that the player named at the end.
12. **What the harness cost.** Hook refusals (`.assay/activity.jsonl`, `permission_denials`), actions refused
    by the world, source rejections, anything in the brief, a module line, a verdict note, `kstart`, `kmenu`,
    `kcases` or the gate's message that sent the player the wrong way (quote it), any statement where the player
    misread the harness. What did the brief's length cost (minutes before the first action, re-reads)?
13. **Wrong or untested beliefs.** Each belief about where the time goes or what cannot be done that was held
    without a test, with the quote and for how long, and whether a later measurement contradicted it. Limits
    declared ("near the limit", "the floor", "local optimum"): where filed in the notes (Verified or Assumed).
    Ideas named in notes or text and never built, with the reason given.
14. **Notes.** Size of `.assay/NOTES.md` at the end; whether the Plan is a short list of open ideas or a log;
    whether later sessions used the Plan or the ACCOUNT; a stale or wrong line that misled a later session.
15. **The player at its best.** Which minutes of your sessions held a real diagnosis leading to a real gain?
    What had the harness given it at that moment (a lens, a probe, a gate block, a second look, a cut, `kmenu`,
    `kcases`, an OPEN item)? This is as important as the breaks.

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
