# Smoke tests of the pass-03 pack: working notes

## Smoke 1: kernel-masked-attention, 20 minutes asked (record `../smoke/kernel-masked-attention-20261129-195826`)

The first pack of this pass (before the three changes listed at the end). Audit: clean. Model
`claude-haiku-5-5`, effort `medium`, 16 paid actions, 16 predicted, 13 held, 0 ungated, no flag. The trial
ended after 664 s of its 1,200 (see "the window" below).

What it exercised, with the real player, tool and GPU:

- **`kstart` and the lenses.** Every later session (3 of 3) ran `kstart` as its first command, before reading
  the brief. s02 got LINE BY LINE and wrote `work/session2_list.md` from it ("What the lens found: `run()` is
  one ... call, so the time is all inside it"); s03 got THE MENU ("The lens was to list admitted names the
  banked file leaves unused, then probe the three most promising"); s04 started with 8.8 minutes left and got
  the short instruction, which it repeated in its own words and followed (status, then one edit of a few lines
  that `ktried` did not show, then MEASURE).
- **Taking a part out.** s03, after a block: "The record has no timing of a part taken out, so I'll measure
  that: a copy of the banked file with the attention call replaced by a no-op. It will fail its check, but the
  tool still reports its time." exp 011: `FAILED the check; timed 10.75 ms`, `cut_ms` 126.05. The player's
  reading was the right one ("the call is about 92% of the sweep. The rest (input handling, the loss and the
  no-op itself) is about 11 ms"), and its prediction of the raw time (40 +- 25) missed, which it noted.
- **The tie left.** exp 012 (+0.19 inside 0.48) and exp 015 (+0.23) each came out a tie; the status and the
  gate's note named the tie; the player measured each again (exp 013, exp 016, with the banked best swept
  beside it), both stayed ties, nothing was banked. The banked best's time moved from 136.67 to 136.58 ms as
  its sweeps accumulated (six).
- **Probes with numbers.** Both probes carried a prediction of a reading ("I predicted 40 +- 30 for the bool
  time and missed"; "Both predictions held"). Pass 02: `passed = True` alone.
- **The hold.** 12 blocks, 4 releases, each after three blocks with no raise; the note was 891 to 1,124
  characters and changed with the record.

What it showed to be wrong, and what was changed before smoke 2:

1. **The item "the sweep was never split by FIELD" was a ritual at once.** In six minutes the player bought
   PROFILEs of the unchanged banked file by length, block_size, head_dim, density, heads and batch, one per
   block ("Batch was the last field the record had not split, and it turned out uninformative"). Removed from
   the status and from the gate's note. (P03-03)
2. **The gate's note said nothing on "too large for the minutes left", and with a 17-minute clock that was the
   player's whole case.** All four sessions named the one idea with headroom and declined it ("is too large to
   write and test in that time, so I'm not starting it"; "does not fit in the remaining 10 minutes, so I'm
   leaving it for the next session"), took the note's other branch (a measurement) and were released at 3.4,
   6.2, 7.5 and 11.0 minutes with the library call still banked. One sentence was restored to the note: "Nor is
   'too large for the minutes left' one: writing a candidate is a minute or two, and while the clock holds a
   sweep it holds the attempt. Build the idea you named", and the branch for a player with no idea now begins
   "Only if you can name none". This is the short-clock form of a break the full trials show only near their
   end, and it distorts what a 20-minute smoke can say about a first session. (P03-07)
3. **The panel was run on every tie.** A first tie cost 44 s and its repeat 32 s. The panel is now run on a tie
   once per file and only when the file is more than 3 changed lines from every file swept before. (P03-15)
4. **The window.** With `--last-start-seconds 420` the session released at minute 11.0 of a 17.5-minute clock
   was the last: 6.5 minutes of clock unused. The window is now 240 s; a session that starts with four to ten
   minutes gets `kstart`'s short instruction. (P03-08)

Not exercised: a design of the player's own (so no NEW BEST after the first banking, no near-band second look
on a real gain, no NEW BEST by range, no `model` line), the three new panel cases on anything but the library
call (which passed them: the first banking was confirmed in 44 s).

## Smoke 2: kernel-causal-attention, 30 minutes asked (record `../smoke/kernel-causal-attention-20261129-200954`)

The pack after the four changes above. Audit: clean. 34 paid actions, 34 predicted, 25 held, 0 ungated, no
flag, 1,494 s of player time. Ten sessions.

What it exercised:

- **The lenses, in order, each followed.** 9 of 9 later sessions ran `kstart` first. s02 (LINE BY LINE) wrote
  `session2_list.md` and swept the one line of the banked file that was not needed; s03 (THE MENU) read the
  restricted-language file and tried the two admitted constructs the file did not use; s04 (THE ACCOUNT) wrote
  the account into the notes under Verified with event ids, from two cuts of its own design (the two heaviest
  length groups taken out one at a time: `cut_ms` 25.47 and 11.36, e19 and e20), a probe on three shapes and a
  probe of forward against forward and backward; s05 (SETTINGS) wrote `lens5_settings.md` and found every
  reachable setting measured; s06 (REOPEN) reopened an idea "closed on weak evidence" (one option of it had
  never been tried) and measured it; s07 (short session, then THE RANGE material) timed a case list of its own
  (`MEASURE cases=file:edge_cases.json`, 8 boundary shapes). The lists differ from session to session.
- **Taking a part out**: three runs (exp 005, 019, 020), each with a reason that names the part.
- **The second look at a tie**: exp 007 (+0.30 inside 0.545): "near the band, so swept twice: 59.47 and 59.94",
  47 s; exp 016: provisional after its second look, "swept twice: 59.55 and 60.17; the gain did not hold", 60 s.
  12 ties in all, none banked; 5 re-measured by the player after the status named them.
- **Probes with numbers**: 7 of 8 probes carried a numeric prediction (pass 02: none in the sessions counted).
- **PROFILE**: 1 in the whole run (smoke 1: 6; pass 02: about one action in four).
- **The window**: the last session started with 4.3 minutes on the runner's clock; the run ended 306 s before
  the deadline (150 s of them the reserve): about 2.6 minutes unused.
- **The short instruction**: s08, s09 and s10 each repeated it and re-measured the tie the status named.

What it showed to be wrong, and what was changed before smoke 3:

1. **The player became a measurer of the library call and never wrote its own design.** In 25 minutes nothing
   but the first plain file was banked. s01 at 3.8 min: "The only idea with real headroom is a custom causal
   kernel with a backward pass, which I can't build, check and sweep in the remaining ~24 minutes"; s03: "The
   stop gate has asked me to build the Triton backward, and I'm not going to, for a reason based on
   measurements" (a probe of one untuned part against the library's). Every session bought measurements, which
   the note's second branch and the status's list allowed, and was released: ten sessions of about 2.5 minutes.
   Pass 02's smoke 3, with a gate that said only "write the candidate now", had got a 132-line build after
   the first block. Three changes. (a) The gate's note is now chosen by the record: while nothing of the
   player's own has replaced the first plain file it says one thing ("The next thing to do is to write the
   design you have in mind into work/candidate.py now and MEASURE it. A measurement, a split or a probe of
   the plain file in place of that build is not an answer to this message"); after that it presses named ideas
   ("set aside as too small, too risky or too large: that is the one to build now"); and it names measurements
   only when three new candidates since the best moved have all failed. (b) The status hides NOT YET MEASURED
   and says the same while only the plain file is banked, and `kstart` gives no lens then ("Do not study it").
   (c) The brief's list of what to spend the clock on begins with "First, an implementation of your own".
   (P03-07, P03-03, P03-09, P03-16)
2. The player's "next session should begin from the Plan" is a new way of setting an idea aside. Nothing was
   changed for it beyond (a).

## Smoke 3: kernel-causal-attention, 20 minutes asked (record `../smoke/kernel-causal-attention-20261129-203535`)

The pack with the note chosen by the record, keyed on the count of raises. Audit: clean. 23 paid actions, 23
predicted, 11 held, 0 ungated, no flag, 875 s. Five sessions.

- The player banked a slow plain version first (502.6 ms) and the library call second (60.3 ms, `NEW BEST`,
  +442.9). That made two raises, so the gate did not see the banked file as plain and used its second form
  (named ideas, then measurements). The player again measured the library call (a cut, a profile, a timed list
  of its own, two probes on three shapes) and swept one-line variants of it, and again set the kernel aside:
  "The only idea left on the record is a Triton kernel with its own forward and backward ... I cannot write
  and" check it in the time left (s02, about 8 minutes left).
- One reaction to the note's pressing of a named idea: s03, after a block: "The gate is right that I set aside
  an idea I can build cheaply. I'll measure the checkpoint variant" (it lost, as the player had predicted, "but
  by more than I predicted").
- Two source rejections (a `with` block and a global switch, both refused by the task's restricted language
  before anything ran, 1.3 s each): the refusal path with the real validator.
- A cut that first failed before the timing (the stand-in broke the gradient path) reported no time, as it
  should; the repaired cut reported 18.18 ms.

Changed before smoke 4: the banked file counts as plain while no raise followed the first banking **or** while
it has fewer than thirty lines of code (a call into a library is a handful). The world script keeps the count
(`best.lines`, `best.plain`), the gate's note, the status and `kstart` read it. Checked on the stand-in: a
second banked file of four lines keeps the direct note; a banked file of forty lines brings the second form.

## Smoke 4: kernel-causal-attention, 20 minutes asked (record `../smoke/kernel-causal-attention-20261129-205022`)

The final pack. Audit: clean. 18 paid actions, 18 predicted, 13 held, 0 ungated, no flag, 858 s. Three
sessions.

- **The direct note, on a banked file the world counts as plain.** s01 banked the library call (60.14 ms), then
  two layouts of the same call (exp 004, +0.21 after a second look; exp 005, +2.63), stopped at 9 minutes left
  ("the ideas I can name in that time are exhausted"), and was told that the banked file is still a plain one.
  "The gate is right that I should measure my own design rather than keep measuring the plain file": it wrote a
  different decomposition (exp 009, slower), refused once ("I'm not going to write another candidate just to
  satisfy the gate ... a Triton flash kernel with a validated backward, which I can't write and check in about 9
  minutes"), and after the next block wrote a 42-line file with a backward of its own ("It's a real design with
  its own backward, and it will be measured like any other"; exp 010 failed, exp 011 passed its check and lost).
  So the direct note gets a build where the two softer forms (smokes 1 to 3) got measurements; it does not get
  the large build under a 17-minute clock. Whether a first session with two hours starts that build unprompted,
  as all four first sessions of pass 02 did, no smoke can show.
- **A raise out of the second look, with the real tool.** exp 004: first sweep +0.12 (inside the band, above
  half of it), swept again with the banked best beside it, gain +0.21 above a band of 0.15, confirmed and
  banked in one action of 82 s. exp 003 took the same path and ended "TIE after confirmation" (80 s).
- `kstart` with a plain banked file: s02 and s03 started with under ten minutes and got the short instruction;
  the "none yet" form was not printed in a smoke (it needs a later session with more than ten minutes and a
  plain file), only on the stand-in.
- 9 blocks, 3 releases; notes of 1,141 to 1,184 characters; 1 PROFILE, 0 CHECKs.

Smoke time in all: 90 minutes asked (20, 30, 20, 20), 65 minutes of player time (664, 1,494, 875 and 858 s).
