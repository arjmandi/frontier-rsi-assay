# Brief for a reader of one pass-01 trial record (haiku arm)

You are reading the record of one graded trial so that the harness can be improved. You report evidence; the
analyst (not you) decides the changes. Do not change any file except your own report. Do not use the network,
do not look for the task's hidden tests, and do not open the FrontierRSI repository or website.

## What ran

A fixed player (Claude Code, model `claude-haiku-5-5`, effort medium) had two hours on one H100 to make a GPU
attention kernel (forward and backward) as fast as possible in a restricted Python subset. The task statements:
`/srv/rsi/public/tasks/gpu-kernels/<task>/instruction.md`. The player ran under the ASSAY harness with the
pass-01 pack (`/srv/rsi/arms/haiku/passes/pass-01/pack/`, explained in its `PACK.md`; the player's brief is
`prompt/BRIEF.md`; the manual is `/srv/rsi/arms/haiku/assay/CONSTITUTION.md`). In short:

- The player edits `work/candidate.py`. Code reaches the GPU only through four paid, predicted actions:
  `CHECK` (untimed correctness), `MEASURE` (timed sweep; `cases=all` is the ranked full sweep of 100 built-in
  cases), `PROFILE by=FIELD` (the sweep split into groups), `PROBE script=NAME.py` (a script of the player's own).
  A Python interpreter started from the shell is refused by hooks.
- The harness keeps a "banked best": a full sweep that would be a new best is confirmed inside the same action
  (second seed + a small range panel), and the mean of the two sweep times ranks it. The banked best is what is
  graded at the end.
- Every action carries a prediction (`--predict "ch passed = True; ch gain = 1.0 ± 0.4"`), graded held/missed.
- A module `pace` prints MODULE lines: the live clock, `RESUME CHECK` at a new session's first status,
  `NOT YET IN THE RECORD` (what the run never measured), and receipt lines `blind`, `steps`, `noise`.
- The run ends only at the clock. A Stop gate blocks every end of turn ("ASSAY stop gate: ..."); after three
  blocks with no paid action between them (or thirty paid actions with no new best under a hold) the session is
  released and a FRESH session (new context) starts with `RESUME.md` as its prompt and reads BRIEF.md, the
  manual, the status and `.assay/NOTES.md`.

Pass-01 results (graded): causal t1 109.2 ms = 88.2% of best, causal t2 107.6 ms = 89.5%, masked t1 63.72 ms =
80.1%, masked t2 58.64 ms = 87.0%. Reward begins at 90% of best, so all four scored 0. All four used the whole
clock. In every trial most of the gain came in the first 30 to 60 minutes and the second hour bought little.
That is the thing to explain.

## Where the record is

Trial directory: `/srv/rsi/arms/haiku/passes/pass-01/trials/<task>/<tN>/`

- `result.json`: the grade. `app-runs/assay-trial/launch.log`: the sessions. `app-runs/assay-trial/final.json`.
- `app-runs/assay-trial/run/`: the run directory. `runs.tsv` (every paid action: exp number, action, cases,
  status, ms, ms2, nrmse, seconds, edit = changed lines against the banked best, banked, note), `exp/NNN/`
  (the file that ran, `out/` logs, `probe.out`, `profile.tsv`), `work/` (the player's files at the end),
  `best/candidate.py`, `.assay/NOTES.md` (the player's notes at the end), `.assay/events.jsonl` (the journal:
  one event per paid action with `predict`, `grade`, `note` = the player's `--because`, `observation`),
  `.assay/receipts/`, `.assay/activity.jsonl` (every command and every hook refusal).
- `app-runs/assay-trial/sessions/`: `sessions.json` (the runner's ledger: per session its times, tokens, last
  message under `report.result`, `permission_denials`), `sN.prompt.md`, `sN.player.out`.
- `claude-projects/*/*.jsonl`: the raw transcripts, one per session. Thinking blocks are empty.
- **Digests, made for you:** `/srv/rsi/arms/haiku/passes/pass-02/fable/digests/<task>/<tN>/sNN.txt`, one text
  file per session, every line stamped `[minutes since trial start]` and `L<n>` (the n-th record of that
  session), with the player's text in full, its tool calls, and tool results cut to head and tail. Read these
  rather than the raw JSONL; go to the raw file, the journal or `exp/NNN/` when a cut hides what you need.
  Cite as `sNN:L<n>` (digest line label), `eN` (journal event id), `exp NNN`.
- A summary of sessions and of every raise of the banked best: run
  `python3 /srv/rsi/arms/haiku/passes/pass-02/fable/tools/summ.py /srv/rsi/arms/haiku/passes/pass-01/trials/<task>/<tN>`.

## What to find

Follow the player's reasoning and find where it broke. A break is, for example: a wrong belief about the kernel
or the measurement held for many actions; a prediction that missed with no change of belief; a measurement of
the wrong thing; a hypothesis never tested, or a test that could not tell hypotheses apart; time burned on
failed builds or on work that could not raise the score; idle or wasted clock; a rule broken.

Answer these, each with evidence (digest line, event id, exp number, counts you computed):

1. **Timeline.** What design was banked when (describe designs in general words: what is computed where, how
   the work is cut up), what each raise of the best was, and where the last real gain was.
2. **The flat stretch.** For the part of the trial you read: list what was tried after the gains slowed, as
   categories with counts and minutes: (a) retuning of settings of the banked design, (b) a genuinely different
   design written and measured, (c) a different design started and abandoned (why: failed check, compile error,
   language refusal, ran out of session, judged too large), (d) probes and profiles that led to no candidate,
   (e) repeats and re-measurements, (f) the same experiment bought again by a later session that an earlier
   session had already run. How many minutes went to each? What ideas were named in notes or text and never built?
3. **Larger designs.** Every attempt at a design far from the banked one (edit distance large): how long it took
   to write, how it failed, how many debugging actions it got before it was dropped, and the words with which
   it was dropped. Did any later session pick it up again? Was a half-built file left in `work/` and found?
4. **Sessions.** For each session you read: minutes from its start to its first paid action; what it did first
   (did it follow `NOT YET IN THE RECORD`? did it adopt or re-test the earlier session's conclusions? quote the
   RESUME CHECK reaction); how it ended (how many Stop-gate blocks, what the player said at each, quote the
   gate's message once). Do later sessions get shorter, and why (quote what they say)? What did sessions in the
   last five minutes of the clock do?
5. **Noise and the rank.** What is the spread between two sweeps of the same file in this trial (ms and ms2 of
   confirmations, repeats)? How many raises of the banked best were smaller than that spread? How many
   candidates were dropped on a difference smaller than the spread? Was the same file measured several times
   until it won ("re-roll")? Any sign the banked ranking was selected noise?
6. **Predictions.** Share of full-sweep predictions on a changed file that predicted `gain` with a band that
   excludes zero; how the player reacted to misses (quote); whether `blind`, `steps`, `noise` lines appeared and
   what followed each (within three actions).
7. **Module lines and status.** Which `NOT YET IN THE RECORD` items were shown, and for each: bought or not,
   how soon. Did the player ever answer an item in form only (the cheapest action that makes the line go away)?
   Did the "small steps" item ever show while small-step tuning went on? If not, why not (which condition failed)?
8. **PROBE and PROFILE.** How many, what they were used for, how often a probe decided what was built, how
   often a probe replaced a measurement that was just as cheap. Whether probe conclusions agreed with the tool's
   sweep when both exist. Whether a PROFILE's top group was the target of the next experiments.
9. **The sample and the range.** Did the player specialize its file to the built-in case list (dispatch on exact
   shapes, tables keyed on the 100 cases, tuned thresholds chosen from the built-in lengths)? Did it run case
   lists or seeds of its own, and what for? Did it ever reason about shapes in the statement's range that the
   built-in list holds few of? Any confirmation failure (`unconfirmed`), and what followed?
10. **What the harness cost.** Hook refusals (count from `.assay/activity.jsonl` and `permission_denials`, what
    was refused, minutes lost), actions refused by the world, time spent re-reading the brief and manual at each
    session start, anything in the brief or a module line that sent the player the wrong way (quote it), any
    statement where the player misread the harness.
11. **Wrong or untested beliefs.** Each belief about where the time goes or what cannot be done that was held
    without a test, with the quote and for how long, and whether a later measurement contradicted it.
12. **Notes.** How `.assay/NOTES.md` grew; whether verdicts or rules of thumb sit under Verified; whether the
    Plan list held untried ideas at the end; whether later sessions used the Plan.

Then give your own reading: the three or four breaks that cost this trial the most, each with the layer whose
change would have prevented it (1 constitution: how to learn any world; 2 modules: reasoning in code over the
record; 3 registry, adapter, brief, session policy and Stop gate: this world's binding and the operator's
layer; 4 the player's own states and notes; 5 the model itself), and say plainly what in your view the harness
could not have fixed.

## Your report

Write the full report to the file named in your task prompt (Markdown, evidence inline, no padding), then
return a summary of at most 900 words with the key numbers and quotes. Count things with scripts where you can
(`runs.tsv` and `events.jsonl` are easy to parse) rather than estimating, and say when a number is an estimate.
