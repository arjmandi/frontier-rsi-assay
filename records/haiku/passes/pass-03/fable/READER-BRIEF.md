# Brief for a reader of one pass-02 trial record (haiku arm)

You are reading part of the record of one graded trial so that the harness can be improved. You report
evidence; the analyst (not you) decides the changes. Do not change any file except your own report. Do not use
the network, do not look for the task's hidden tests, and do not open the FrontierRSI repository or website.
Do not try to infer what the grader's cases are. Do not start other agents.

## What ran

A fixed player (Claude Code, model `claude-haiku-5-5`, effort medium) had two hours on one H100 to make a GPU
attention kernel (forward and backward) as fast as possible in a restricted Python subset. The task statements:
`/srv/rsi/public/tasks/gpu-kernels/<task>/instruction.md`. The player ran under the ASSAY harness with the
pass-02 pack (`/srv/rsi/arms/haiku/passes/pass-02/pack/`, explained in its `PACK.md`; the player's brief is
`prompt/BRIEF.md`; the manual is `/srv/rsi/arms/haiku/assay/CONSTITUTION.md`, section "Worlds that end at a
clock"). In short:

- The player edits `work/candidate.py`. Code reaches the GPU only through four paid, predicted actions:
  `CHECK` (untimed correctness), `MEASURE` (timed sweep; `cases=all` is the ranked full sweep of 100 built-in
  cases; `cases=idx:..` or `cases=file:..` a part), `PROFILE by=FIELD` (the sweep split into up to four groups;
  for a file that is not the banked best each group is shown beside the banked best's), `PROBE script=NAME.py`
  (a script of the player's own). A Python interpreter started from the shell is refused by hooks.
- **The rank.** Every full sweep gets a verdict: `NEW BEST` (gain above the noise band; the file is then swept
  again, swept at a second seed and on a small "range panel", and banked), `TIE` (gain inside the band: nothing
  banked, nothing refuted; a second MEASURE of a tied file sweeps the banked best beside it), `SLOWER`,
  `REPEAT` (the banked best itself). The banked best is what is graded at the end.
- Every action carries a prediction (`--predict "ch passed = True; ch gain = 1.0 ± 0.4"`), graded held/missed.
- `ktried` (free) lists what the run has already measured, with the reasons given at the time.
- A module `pace` prints MODULE lines: the live clock with the price of a sweep and of "a build", `RESUME
  CHECK` at a later session's first status, `THE RECORD SINCE THE BEST MOVED` (counts, and under `OPEN` what
  they leave open: "the settings are spent", "the newest different construction that lost was never split",
  no timed case list of the player's own, and so on), and receipt lines `bets`, `settings`, `model`.
- **The Stop gate.** The run ends only at the clock. Every end of turn is blocked with a long message ("ASSAY
  stop gate: ..."), which gives the clock, the record's counts since the best moved, the price of a build, and
  asks for "a candidate that changes how the work is done". The world counts **work**: a raise of the banked
  best, a candidate at least 15 changed lines from every file already swept (its first full sweep), or such a
  candidate split by PROFILE. A session is kept while work rises between its stops and is **released after
  three blocks with no work between them**; then a FRESH session (new context) starts with `RESUME.md` as its
  prompt. The brief tells a later session to read `best/candidate.py` first, write a list of its own, then run
  the status and `ktried`, then read the notes.

Pass-02 results (graded): causal t1 114.2 ms = 84.4% of best, causal t2 108.5 ms = 88.8%, masked t1 69.06 ms =
73.9%, masked t2 56.1 ms = 90.9% (the only trial of this arm ever to reach the reward band, which begins at
90%). Local banked full-sweep times at the end: causal 46.51 and 43.82 ms; masked 24.17 and 20.80 ms. For
comparison pass 01 ended at causal 44.92 and 43.89, masked 22.71 and 22.12. So pass 02 changed a great deal in
the harness and the grades did not move on average. That is the thing to explain: what the player did with
the two hours under this harness, where its reasoning broke, and what the harness cost or bought.

## Where the record is

Trial directory: `/srv/rsi/arms/haiku/passes/pass-02/trials/<task>/<tN>/`

- `result.json`: the grade. `app-runs/assay-trial/launch.log`: the sessions. `app-runs/assay-trial/final.json`.
- `app-runs/assay-trial/run/`: the run directory. `runs.tsv` (every paid action: exp, min, action, cases, sha,
  status, ms, ms2, gain, rank, same_as, nrmse, gib, seconds, edit = changed lines against the banked best,
  novel = changed lines against the nearest file already swept, banked, note), `exp/NNN/` (the file that ran,
  `out/` logs, `probe.out`, `profile.tsv`), `work/` (the player's files at the end), `best/candidate.py`,
  `.assay/NOTES.md` (the player's notes at the end), `.assay/events.jsonl` (the journal: one event per paid
  action with `predict`, `grade`, `note` = the player's `--because`, `observation`), `.assay/receipts/`,
  `.assay/activity.jsonl` (every command and every hook refusal).
- `app-runs/assay-trial/sessions/`: `sessions.json` (the runner's ledger: per session its times, tokens, last
  message under `report.result`, `permission_denials`), `sN.prompt.md`, `sN.player.out`, and
  `stop_gate.log.jsonl` (every decision of the Stop gate with its full message, `allow`, `blocks`, `paid`).
- `claude-projects/*/*.jsonl`: the raw transcripts, one per session. Thinking blocks are empty.
- **Digests, made for you:** `/srv/rsi/arms/haiku/passes/pass-03/fable/digests/<task>/<tN>/sNN.txt`, one text
  file per session, every line stamped `[minutes since trial start]` and `L<n>` (the n-th record of that
  session), with the player's text in full, its tool calls, and tool results cut to head and tail. Read these
  rather than the raw JSONL; go to the raw file, the journal or `exp/NNN/` when a cut hides what you need.
  Cite as `sNN:L<n>` (digest line label), `eN` (journal event id), `exp NNN`.
- Summaries: `python3 /srv/rsi/arms/haiku/passes/pass-03/fable/tools/summ.py <trial dir>` (sessions, every raise
  of the banked best) and `.../tools/sessions.py <trial dir>` (per session: start, length, minutes to the first
  paid action, paid actions, gate-block lines (each block appears three times in a transcript, so divide by 3),
  idle tail). Use `/usr/bin/python3`.

You read the sessions named in your task prompt in full. For the rest of the trial use `runs.tsv`, `ktried`-like
reading of the journal, the notes and the summaries, so that you know what came before and after.

## What to find

Follow the player's reasoning and find where it broke. A break is, for example: a wrong belief about the kernel
or the measurement held for many actions; a prediction that missed with no change of belief; a measurement of
the wrong thing; a hypothesis never tested, or a test that could not tell hypotheses apart; time burned on
failed builds or on work that could not raise the score; idle or wasted clock; a rule broken; an action bought
to satisfy the harness and not to learn anything.

Answer these for your sessions, each with evidence (digest line, event id, exp number, counts you computed).
Describe designs in general words (what is computed where, how the work is cut up, what is skipped): **do not
paste kernel code or tuned constants into your report.**

1. **Timeline.** What design was banked when, what each raise of the best was, where the last real gain was.
   What did the player believe the sweep's time is spent on, and was that belief measured?
2. **Where the minutes went.** For your sessions, account for the wall clock by category, with counts and
   minutes: (a) settings of the banked design, (b) a different construction written and measured on the full
   sweep, (c) PROFILEs (how many, of what, how long each, and what the player did with each result), (d) probes,
   (e) CHECKs (including any ritual CHECK at session start), (f) confirmation sweeps inside NEW BEST actions,
   (g) repeats and re-buys of results the record already held, (h) reading the brief, the manual, the code and
   the notes at session start, (i) writing notes, (j) answering the Stop gate with text, (k) idle or waiting.
3. **Different constructions.** Every candidate with `novel` >= 15 that reached a full sweep in your sessions:
   what it changed (in general words), how long it took to write, the verdict, whether it was profiled, what the
   profile showed (did it win any group?), and what the player did next with that knowledge (gave it settings of
   its own? merged the winning part into the banked design? closed it?). How many were **token** constructions:
   written quickly, predicted to lose or with no stated mechanism, bought because the gate or the status asked
   for "a different construction"? Quote the player. How many were real ideas? Which of them produced the gains?
4. **PROFILE as work.** The gate counts a profile of a novel loser as work. Did the player profile losers
   because it wanted the answer or because the gate/status/brief asked? What did a typical profile of a loser
   show, and did any `--because` of a later NEW BEST name a group from such a profile? How many minutes of your
   sessions went to profiles that changed nothing?
5. **Ties and the band.** How many TIE verdicts; how large was the band (`last.band`) against typical gains; how
   many ties were measured again and how they resolved; whether any tie with a positive gain was dropped that
   the record suggests was real (e.g. the same change later banked, or the same direction repeated); whether the
   player complained about or misread TIE/REPEAT/gain/band. How long does one NEW BEST action take (seconds),
   and how many sweeps does it hold?
6. **The Stop gate and the sessions.** For each session you read: minutes from its start to its first paid
   action and what it did in them; its first paid action (many sessions begin with a CHECK of the unchanged
   banked file on an edge-case list: why? quote); what it built; how it ended (blocks, the player's words at each,
   whether it was released). Did the player treat the gate's message as information or as an obstacle? Quote the
   strongest lines. Did any session say the gate's demand could not be met? What did sessions in the last ten
   minutes do, and why did sessions with no paid action occur (quote their text)?
7. **A later session's reading order.** Did it read `best/candidate.py` before the status and the notes? Did it
   write a list of its own, and were its three "changes of construction" new, or the same three every session?
   Did `ktried` strike them? Did it then build the largest item left, or fall back to a setting? Count, across
   your sessions, how many times the same idea was re-proposed by a fresh session and re-measured under a new
   file (a re-buy that `same_as` cannot see).
8. **Predictions.** Share of full-sweep predictions on a changed file that predicted a positive `gain` with a
   band that excludes zero; how often they held; any reaction to the `bets`, `settings` or `model` receipt lines
   (quote, and what followed within three actions).
9. **Module lines and status.** Which OPEN items were shown, and for each: acted on or not, how soon, in form
   or in substance. Did the player quote the status as a reason to stop or as a finding that nothing is left?
   Did it use the "price of a build" line? Count "too large / no time left / cannot be built in the minutes
   left" statements, with the clock at each.
10. **The sample and the range.** Did the player time a case list of its own (`MEASURE cases=file:`), or parts
    with `cases=idx:`? What for? Did it specialize its file to the built-in list (dispatch on exact shapes,
    fast path only for shapes in the list, thresholds from built-in lengths)? What does the file do for inputs
    in the statement's range that the built-in list does not hold (a slower fallback)? Did it read
    `last.panel_ms` or the "slower on the range panel" note, and act on it? Any `unconfirmed`?
11. **What the harness cost.** Hook refusals (from `.assay/activity.jsonl` and `permission_denials`: what was
    refused, minutes lost), actions refused by the world, source rejections, anything in the brief, a module
    line, a verdict note or the gate's message that sent the player the wrong way (quote it), any statement
    where the player misread the harness.
12. **Wrong or untested beliefs.** Each belief about where the time goes or what cannot be done that was held
    without a test, with the quote and for how long, and whether a later measurement contradicted it. Ideas
    named in notes or text and never built, and the reason given.
13. **Notes.** How `.assay/NOTES.md` grew; rewrites from scratch; verdicts or rules of thumb under Verified;
    whether the Plan held untried ideas at the end; whether later sessions used the Plan.
14. **Compared with the best moments.** Which minutes of your sessions were the player at its best (a real
    diagnosis leading to a real gain)? What had the harness given it at that moment (a profile, a fresh
    reading, a gate block, a tie repeated)? This is as important as the breaks.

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
