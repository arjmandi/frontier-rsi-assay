# Smoke tests of the pass-04 pack: working notes

## Smoke 1: kernel-masked-attention, 25 minutes asked (record `../smoke/kernel-masked-attention-20261130-053301`)

The first pack of this pass (before the four changes listed at the end). Audit: clean. Model
`claude-haiku-5-5`, effort `medium`, 18 paid actions, 18 predicted, 16 held, 0 ungated, no flag. One session of
20.5 minutes; the trial finalized 264 s before its deadline.

What it exercised, with the real player, tool and GPU:

- **The 13-case masked panel.** The first banking confirmed on it in 61 s (the plain library call: 29.75 ms on
  the panel, 136.6 ms on the sweep). Every later confirmation ran it; no failure.
- **A banked file flagged slower on the range, and the player's reaction.** e9: a 19-line file of the
  player's own (the operation written out and compiled by the library) gained 7.30 ms on the built-in sweep and
  was banked with the note "but slower on the range panel: 71.27 vs 29.75 ms". The player's next message: "it
  is slower on the range panel than the [library] build it replaced, and I haven't found out why", and its
  next action was `MEASURE cases=range` on a variant that chooses by a property of the input (`--because`:
  "the panel's head_dims are 32, 64, 96, 128, 192 ... to see whether the panel loss sits on the non-64 head
  dims. Measured on the panel first, since that is where the loss is recorded"): `RANGE 35.75 vs best 71.27:
  gain +35.52, band ±2.138`. That variant then lost on the sweep and was not banked; three actions later a
  choice by length brought the panel to 31.45 ms with the sweep at 117.5 ms (e14), banked. Four later texts
  carry the panel's time as "Open risk": "The grader measures the banked best across the statement's whole
  range, so this is a real risk for the panel's shapes."
- **The hold inside the last window.** The session stopped for the first time with 15.8 minutes left and was
  never released: it raised the best between its stops four times, and from 7.6 minutes left the gate's message
  began "No fresh session follows this one". Two of the four raises (e14, e16) came inside that window. 17
  blocks in all, the last six within eight seconds at the gate's old two-minute grace.
- **The gate's first form.** The note was 936 to 1,036 characters. The player wrote its own version after the
  second block; it never quoted the note as a reason to stop.

What it showed to be wrong, and what was changed before smoke 2:

1. **A gain on the sweep was banked with a gross loss on the range.** e9 and e12 were banked 2.4 and 2.3 times
   slower on the panel than the file they replaced, for 5% on the built-in sweep; the banked file stayed that
   way for 8.6 minutes. Changed: a gain on the sweep is not banked when the panel is slower than the banked
   best's by more than a tenth and by more than twice the relative gain on the sweep (`unconfirmed`, "far slower
   on the range", five lines in `last.error`). A smaller loss is still banked and named. (P04-21)
2. **Predictions of gain were `gain = 0 ± B`.** 14 of 16, and every one after minute 5: "No
   expectation of a gain, so the prediction is held either way"; "No sign expected, so the band straddles
   zero". The first brief of this pass said that `0 ± B` is honest when one has no expectation, and the player
   took the permission as the default. Changed: the brief and the manual now give two rules that do not
   conflict: always predict the number the model gives, with its sign, even when you trust it little; and what
   you predict never decides whether a change gets measured. (P04-12, P04-01)
3. **The gate called a 19-line file "no implementation of your own", and the player argued.** "The gate's
   'plain' flag is not a reliable check of that." The rule (under thirty lines of code is a call into a
   library) was right about the file and wrong in its words. Changed: the note says what it counts ("The banked
   file is N lines of code: calls into library routines, not yet the routines of your own that the statement
   asks you to implement (the forward and the backward, written by you)") and adds "one more variant of the
   library calls" to what is not an answer. (P04-09)
4. **The last two minutes.** With 2.6 minutes left the player declined to build ("the last compile-and-sweep
   took roughly two minutes"), and the gate's own grace of 120 s then let the stop through: 264 s of the trial
   unused. Changed: a new runner option `--grace-seconds`, set to 75 s by `launch.sh`, the last moment at which
   a sweep that banks can still finish. (P04-10)
5. A bug of this pass's own: the nearest earlier file of a candidate (`near`) was overwritten by a flag of the
   same name, so every candidate looked built on nothing. Fixed and covered by the stand-in scenario.

Not exercised by smoke 1: a second session (so no lens, no `kmenu`, no `kcases` call: the player read
`range_cases.json` itself), the second form of the gate's note, the leans and one-build items, `probe.v1`.

## Smoke 2: kernel-causal-attention, 30 minutes asked (record `../smoke/kernel-causal-attention-20261130-055529`)

The pack after the four changes above. Audit: clean. Model `claude-haiku-5-5`, effort `medium`, 40 paid
actions, 40 predicted, 17 held, 0 ungated, no flag. Three sessions (10.6, 2.3 and 12.4 minutes); the trial
finalized 272 s before its deadline.

What it exercised:

- **Predictions with a number and a sign.** Of 19 predictions of gain, all 19 had a centre other than zero
  (`gain = -30 ± 40`, `-150 ± 80`, `3 ± 5`), and 6 a band that excludes zero; smoke 1 had 2 of 16 and 2. The
  kernel graded 17 of 40 predictions as held, against 16 of 18 in smoke 1: the predictions can miss again.
  Seven states were declared, exactly the brief's seven; all three probes carried a numeric prediction on `v1`
  and `v2`, and STATE_CAP was never met.
- **An implementation of the player's own, twice.** s01 swept its own forward and backward at minute 3.8 (a
  design in tensor operations; it ran out of memory, and the next version passed at minute 4.6: 840 ms against
  60 for the library call) and then did what the brief's order of
  work says, in its words: "Remove unneeded precision work from exp 007 loops"; "the causal mask is applied to
  the diagonal block only". s03, a fresh session whose `kstart` said "none yet ... write the design", wrote
  compiled routines of its own for the forward and both halves of the backward within a minute of starting,
  had them past the task's source check on the fourth try (first sweep 283 ms at minute 15.3) and brought them
  to 81.9 ms in 16 sweeps. No pass-03 smoke got that build
  under a clock this short.
- **The hold inside the last window.** At 7.5 minutes left: "I'm stopping with about 7.5 minutes on the clock
  because the next build can't be written in time". The gate, now saying "No fresh session follows this one",
  held; the player swept nine more versions (86.1 to 81.9 ms) in the next five minutes.
- **The first form of the gate's note with a line count.** Nobody argued with it.
- A release after three blocks outside the window (s01 at 10.6 min, s02 at 12.9 min) and a fresh session
  after each, `kstart` first in both.

What it showed to be wrong, and what was changed before smoke 3:

1. **The note kept saying "write that design" to a player that had.** From minute 15 the record held the
   player's own routines, 283 down to 82 ms against a banked library call at 60, and the gate's note still
   read "The next thing to do is to write that design". Changed: every ranked run records its lines of code;
   while the banked file is plain the trail names the fastest swept implementation, its first sweep and the
   number of versions; the status ("YOUR OWN VERSION") and the note's first form say them, and say that its
   measure is its own earlier sweep and that it is banked the moment it ties or passes the banked file. (P04-13)
2. **The note for a file that was timed and then failed its check** read "a reading for a part taken out" on
   four files of s01 that had simply failed. Changed to "timed, then failed its check: the time of a wrong
   file" and "no result; the price of a part if you took one out". (P04-15)

What it showed that the pack cannot change:

- **The host ends a session that answers nine blocks in a row with text.** In the last 2.3 minutes the player
  refused nine times in 17 seconds ("with 2.3 minutes left a new kernel can't be written, checked and measured
  safely") and the session ended with no release from the gate; the run then ended, 126 s before the runner's
  clock. The hold bought five minutes of work and not the last two.
- **"Too large for the time left"**, with the note's own figure beside it ("your 4 candidates of 15 changed
  lines or more took a median of 0.3 min each").
- s02 lasted 2.3 minutes and one sweep: three blocks answered with a refusal, an announcement ("I'm going to
  stop answering the gate and do the build it asks for") and a stop.

Not exercised by smokes 1 and 2: any lens of `kstart` (no implementation of the player's own was banked, so
both later sessions got "none yet"), `kmenu` and `kcases` run by the player, the second form of the gate's
note, the leans and one-build items, `NEW BEST by range` and the range refusal with the real tool.

## Smoke 3: kernel-causal-attention, 25 minutes asked (record `../smoke/kernel-causal-attention-20261130-062105`)

The pack after the two changes above (the own-version note, the wording for a file timed and then failed).
Audit: clean. Model `claude-haiku-5-5`, effort `medium`, 27 paid actions, 27 predicted, 12 held, 0 ungated, no
flag. Two sessions (11.5 and 6.9 minutes); the trial finalized 388 s before its deadline.

What it exercised:

- **The own-version note with the real tool.** From the second block of s01 (minute 8.3) the gate's note read
  "Your own implementation is in the record: its fastest version is exp 012 at 654 ms ..."; by the end "exp 025
  at 556.15 ms (down from 677.36 ms at its first sweep, over 12 versions), 498.88 ms behind the banked time".
  27 of 28 blocks carried it. The player worked on that file in every answer (12 versions, each compared with
  the one before in its `--because`), and twice went back to check a variant of the library call.
- **`kstart`'s short instruction.** s02 started with 11 minutes left and got THE LAST MINUTES; its first
  commands were `kstart`, the brief, the manual, `"$ASSAY" status`, `ktried -n 12`, then `kclock` and the status
  searched for OPEN, as the instruction says.
- **Predictions.** 23 predictions of gain: 20 with a centre other than zero, 12 with a band that excludes
  zero. Seven declared states.
- A raise of the library call by a rearrangement of its inputs (e4, +2.96 ms, confirmed on the panel), and a
  tie given its second look.

What it showed to be wrong, and what was changed after it:

1. **A window of eight minutes can lose four.** s02 was held from 7.4 minutes left, bought four sweeps, and
   then answered sixteen blocks with text in 65 seconds, with one more sweep between them ("The clock has been reading 4.2 minutes for the last
   two gate messages, and nothing I can still build in that time would change the result"). The host ended the
   session after the ninth block in a row with no tool call; no fresh session may start inside the window, so
   the run ended with 4.0 minutes of its clock unused, more than pass 03 lost. Changed: the window is four
   minutes again (`LAST_START=240`), and the hold inside it stays. A session released before that is followed
   by a fresh one with the short instruction; the most a refusal can cost is what pass 03 lost every time.
   (P04-10)
2. **An own version that stays ten times behind.** In smokes 2 (s01) and 3 the player's own file was a design
   in tensor operations at 550 to 850 ms against 60, and the note said "that is the file to work on" for
   every version of it. Changed: after four versions that are all still more than twice the banked time the
   note adds that a gap of that size belongs to the kind of routine the file is built from and not to a
   setting, and points at `kmenu` ("what the task's language admits and this run never used, group by group:
   read what those groups are for"). It names no routine. Stand-in tested; smoke 4 ran the pack with it.
   (P04-13)

Not exercised by smokes 1 to 3: any lens of `kstart` other than "none yet" and the short instruction, `kmenu`
and `kcases` run by the player, the second form of the gate's note, the leans and one-build items, `NEW BEST
by range` and the range refusal with the real tool, parity banking.

## Smoke 4: kernel-masked-attention, 12 minutes asked (record `../smoke/kernel-masked-attention-20261130-063941`)

The final world script, module, brief and manual (the window in `launch.sh` was still 480 s: the copy was taken
a minute before that constant went back to 240). Audit: clean. 8 paid actions, 8 predicted, 6 held, 0 ungated,
no flag. One session of 5.9 minutes.

- The first banking and one raise confirmed on the 13-case panel (127.66 and 29.76 ms). Seven states declared,
  one command each after a compound command was refused. Predictions of gain: 4 of 6 with a centre other than
  zero. An implementation of the player's own at minute 4.0 (446 ms against 137) and two more versions; one
  that failed its check after it was timed carried the reworded note.
- The first stop came with 6.0 minutes left, inside the eight-minute window: held, two more sweeps, then nine
  blocks in a row answered with text and the session ended by the host, 4.1 minutes before the runner's clock
  (finalized 369 s before the deadline). The same as smoke 3, and the second reason for the four-minute window.

After smoke 4 nothing changed but that constant and its comment. The final `launch.sh` ran end to end on the
stand-in (`--last-start-seconds 240 --grace-seconds 75`, audit CLEAN, /tmp/kw4-u).
