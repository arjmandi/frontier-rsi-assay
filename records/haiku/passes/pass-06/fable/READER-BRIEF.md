# Brief for a reader of one pass-05 trial record (haiku arm)

You are reading part of the record of one graded trial so that the harness can be improved. You report
evidence; the analyst (not you) decides the changes. Do not change any file except your own report. Do not use
the network, do not look for the task's hidden tests, and do not open the FrontierRSI repository or website.
Do not try to infer what the grader's cases are. Do not start other agents. Do not run anything on the GPU.

## What ran

A fixed player (Claude Code, model `claude-haiku-5-5`, effort medium) had two hours on one H100 to make a GPU
attention kernel (forward and backward) as fast as possible in a restricted Python subset. The task statements:
`/srv/rsi/public/tasks/gpu-kernels/<task>/instruction.md`. The player ran under the ASSAY harness with the
pass-05 pack (`/srv/rsi/arms/haiku/passes/pass-05/pack/`, explained in its `PACK.md`; the player's brief is
`prompt/BRIEF.md`, which you should read first: it is what the player was told; the manual is
`/srv/rsi/arms/haiku/assay/CONSTITUTION.md`, section "Worlds that end at a clock"). In short:

- The player edits `work/candidate.py`. Code reaches the GPU only through four paid, predicted actions:
  `CHECK` (untimed correctness), `MEASURE` (timed sweep; `cases=all` is the ranked full sweep of the 100
  built-in cases; `cases=range` times the file on a 7- or 13-case "range panel" beside the banked best;
  `cases=idx:..` or `cases=file:..` a part), `PROFILE by=FIELD` (and, new, `PROFILE by=range`: the range
  panel in groups beside the run's plain library file; a group where the player's file is under 1.5 times the
  plain file's speed is named a "slow path" and becomes an OPEN item), `PROBE script=NAME.py`.
- **The rank.** Every full sweep gets a verdict: `NEW BEST` (gain above the noise band; confirmed at a second
  seed and on the range panel, then banked), `NEW BEST by range`, `TIE`, `SLOWER`, `REPEAT`, `unconfirmed`.
  The banked best is what is graded.
- **Taking a part out**: a `MEASURE` of a file that is wrong on purpose fails its check but still reports the
  tool's time (`last.raw_ms`, `last.cut_ms`). **The floor** is the same with all routines out.
- Free commands: `ktried`, `kclock`, `kstart` (first command of every later session; prints **the lens**),
  `kstart next` (new: hands the next lens at any time, the first session included; order LINE BY LINE; THE
  MENU, ROUTINE BY ROUTINE; EVERY CALL, AND THE FLOOR; THE PATHS; REOPEN; SETTINGS, BY A GRID), `kmenu` (the
  coverage ledger of the task's restricted language, new in pass 05 **by routine**: NEVER = names no measured
  file held, ONCE = measured in one routine and never in the others, KEPT = banked in one routine and not in
  the others), `kcases`.
- A module `pace` prints MODULE lines in the status: the clock, `RESUME CHECK`, `THE RECORD`, `THE FLOOR`,
  `THE PRICE ROSE`, `YOUR EXPECTATIONS` and `OPEN` items (the range never read by groups or a slow group; the
  floor unknown; names measured in one routine only; ties to combine; first builds never built on).
- **The Stop gate.** The run ends only at the clock. Every end of turn is blocked with a message. A session is
  kept while it raises the best between its stops and is **released after three blocks with no raise between
  them**; then a FRESH session (new context) starts with `RESUME.md`. No session starts in the last four
  minutes. The gate's note in pass 05: (1) whatever you named and did not measure; (2) two of the record's
  open items; (3) "run `kstart next`". Pass 04's standing list ("every setting of every part ...") is gone.
- New in the brief and the manual for pass 05: an order of work (own implementation; remove line by line; the
  floor and the account; the task's language routine by routine *before any setting* ("This is rote work and
  it has paid more than any reasoning"); settings last and by a grid; time your paths); "does not apply" is the
  world's to say (a failed build), never an argument; a slower correct path is a debt of speed.

Results of this arm (graded ms, % of best; local = the banked full-sweep time on the built-in cases; panel =
the banked file's time on the range panel):

| pass | causal t1 | causal t2 | masked t1 | masked t2 |
|---|---|---|---|---|
| 03 | 112.1, 85.9% (local 44.84) | 116.4, 82.7% (47.75) | 62.41, 81.8% (21.78) | 59.25, 86.1% (19.67) |
| 04 | 106.9, 90.1% (44.62; panel 3.80) | 105.4, 91.4% (43.33; 3.74) | 63.36, 80.5% (22.19; 6.32) | 52.64, 96.9% (21.70; 6.13) |
| 05 | 105.5, 91.3% (41.53; 3.73) | 110.9, 86.8% (44.16; 3.89) | 71.96, 70.9% (26.17; 5.15) | 65.62, 77.8% (23.48; 4.44) |

The reward is zero below 90% of best and rises linearly to 1 at 100%. Pass 05 is a step back from pass 04
(mean reward 0.035 against 0.22). Things in that table that need explaining:

(a) **Both masked files of pass 05 are slower on the built-in sweep than every masked file since pass 01
(26.2 and 23.5 ms against 19.7 to 22.7), while they are the arm's fastest on the range panel (5.15 and 4.44 ms
against 6.1 to 6.3).** The first own drafts were banked at 40.8 and 39.1 ms. What did the masked players
spend their first hour on? When was `PROFILE by=range` bought, what did it name, what was built in answer
(repairs of "slow paths", own routines for more head dimensions, padding, dispatch), how many minutes and paid
actions went into the range (by=range, cases=range, cases=file lists, edits for it), did those repairs slow or
complicate the built-in path, and what did the player say about the trade? Compare with what the same minutes
bought in the built-in sweep.
(b) **Masked t1 banked nothing between minute 34.3 and 89.7** (90 candidates, 108 of the trial's 136
candidates changed at most three lines, 87 ties). **Causal t1 banked nothing after minute 42.4** (115 more
actions, 71 ties). What were those candidates (placements of a `kmenu` name routine by routine? settings?
re-sweeps?), who asked for them (the brief's order of work, `kmenu`'s ONCE/NEVER list, an OPEN item, the gate's
note, a lens), and did the player read the docstring of a name or the result of a placement before the next?
(c) **Causal t2 was at 51.1 ms at minute 31 and 48.2 at minute 74** (pass 04's trials were at 45 to 46 ms by
minute 26 to 37), then gained 3.99 ms at minute 76.7 with a two-line change. What was that change (general
words), what led to it, and why so late? What held the first hour back (29 probes were bought)?
(d) **The ends.** Causal t1 and t2 each ran six sessions of 1 to 9 minutes in their last 25 minutes; masked t1
three of 4 to 5 minutes. What did those sessions do, what did start-up cost, and did any raise the best?
(e) **The causal grade no longer follows the local time as closely**: causal t1 has the arm's fastest local
file (41.5 ms) and its ratio of graded to local time is 2.54 (pass 04: 2.40 and 2.43). Its last raise (e61) was
banked "slower on the range panel: 3.73 vs 3.61 ms". We do not know the graders' cases and must not guess
them. What we can ask of the record: **which raises of the banked best were choices fitted to the built-in
list** (a setting, a threshold or a path chosen by a probe or a grid on the list's own shapes; a dispatch on
an exact size), what did the range panel do at each raise, and did the player ever check such a choice
anywhere but on the built-in sweep?

## Where the record is

Trial directory: `/srv/rsi/arms/haiku/passes/pass-05/trials/<task>/<tN>/`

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
- **Digests, made for you:** `/srv/rsi/arms/haiku/passes/pass-06/fable/digests/<task>/<tN>/sNN.txt`, one text
  file per session, every line stamped `[minutes since trial start]` and `L<n>` (the n-th record of that
  session), with the player's text in full, its tool calls, and tool results cut to head and tail. Read these
  rather than the raw JSONL; go to the raw file, the journal or `exp/NNN/` when a cut hides what you need.
  Cite as `sNN:L<n>`, `eN` (journal event id), `exp NNN`.
- Summaries: `/usr/bin/python3 /srv/rsi/arms/haiku/passes/pass-06/fable/tools/summ.py <trial dir>` (sessions,
  every raise of the banked best), `.../tools/sessions.py <trial dir>`, `.../tools/acct.py <trial dir>` (where
  the clock went), `.../tools/holdyield.py`, `.../tools/panel.py` (panel time of every file that had one),
  `.../tools/predforms.py` (forms of the predictions), `.../tools/p05.py <trial dir>` (bankings and 20-minute windows).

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
   of the player's own. Describe the first draft's design in general words and how it compares with what the
   file became; how long the player read (brief, manual, runtime) before writing; whether the order of work in
   the brief was followed and what each step of it bought (remove; floor; `kmenu` routine by routine; settings). Did it "remove before tuning" (did it read its own loop and remove work before its
   first grid of settings)? When did it first try to stop, with what words? What did the gate's note get?
4. **The gate's note.** For each session: how many blocks, the player's words at each (quote the strongest),
   what it bought in answer, and whether that raised the best. Did any session quote the note or the manual as
   a reason to stop, argue with the gate, or declare it could not be satisfied? Was anything bought only to
   satisfy the note? Blocks answered with text only: how many, and what the texts say.
5. **The lenses and the lists.** Every `kstart next` (minute, session, the lens handed) and for every later session: its number, the lens `kstart` gave
   it, the list it wrote in `work/` (how many items, made by enumeration or by choice, how many marked "does
   not apply" and with what reasons), how many items reached a full sweep, whether it raised the best, and
   whether the raise came from the lens. Which lenses produced raises and which only reading or rote sweeps?
   Is there a list "written to be struck" (every line "does not apply")? Were list items swept in a row with
   no reading of the results?
6. **`kmenu`, the range and `kcases`.** Every run of each: at what minute, what the player did with the output. For
   `kmenu`: how many placements (a name put into a routine) reached a sweep, in which routines, how many raised
   the best, tied, lost or failed to build; how many minutes and paid actions that took; whether the player read
   a name's docstring or source first and the result after; which were dismissed without a sweep and why; whether
   any raise's `--because` names a `kmenu` line. For `PROFILE by=range`: each reading (minute, the groups and
   ratios, what was named slow), and what followed. For `kcases` and the range panel: did the player make any choice depend on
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

One more question for every reader, because pass 05 scored below pass 04 and the harness grew between them:
**16. What the player did because the harness told it to, that a player left alone with a clock and a banked
best would not have done, and what that bought or cost.** Count the paid actions of your sessions by who asked
for them: the player's own diagnosis; the brief's order of work; a lens; `kmenu`; an OPEN item; the gate's
note; the range reading. For each group give the actions, the minutes, and the milliseconds of the best they
raised.
