# Smoke tests of pass 02 (working notes; the summary is in ../pack/PACK.md)

All three audits (`smoke.json`) are clean: model `claude-haiku-5-5`, effort `medium`, subscription sign-in, every
paid action predicted, 0 ungated, no flag. Digests of the transcripts are in `digests/smoke1`, `smoke2`, `smoke3`.

## Smoke 1: kernel-masked-attention, 20 min asked, 17.6 min of player (10:08:53 to 10:26:29 UTC)

Record: ../smoke/kernel-masked-attention-20261129-100852. The pack before the second sweep at the main seed was
added to the confirmation. 25 paid actions, 25 predicted, 14 held. TIME_EXHAUSTED, finalize 144 s before the
deadline, banked best 52.3 ms (exp 022) at the graded path. Six sessions: 5.0, 7.3, 2.9, 0.8, 1.1, 0.4 min.

What worked, with the real player, tool and GPU:
- The rank: `first` (e2: 136.5 and 136.49 at two seeds, timed panel, 31 s), REPEAT (e4), TIE (e5: gain -0.07,
  band ±0.41: "The variant landed inside the noise band ..., so it's a tie and nothing is banked"), SLOWER (e7,
  e9), NEW BEST (e14: 52.86/52.8, gain 83.67; e22: gain +0.54 > band 0.46), TIE twice after it ("`num_stages=5`
  is a tie (gain -0.14 inside a 0.65 band), so it is not banked").
- PROFILE beside the banked best: e10 (a 15-line chunking candidate that lost 22.9 ms: "Chunking loses in every
  length group, and most at L=8192 (-18.8 ms)") and e21 ("It loses in all four groups by small margins, so
  skipping inactive tiles was not where the time went"). The player profiled because the brief and the gate's
  note said to ("The brief says to profile a loss before closing the idea"; "The gate says to split a loss
  before closing it").
- The gate with the hold file: 12 blocks, 3 releases, all "after 3 blocks with no work between them". In session
  1 the 15-line candidate (e9) started the count again once. "The gate is right that I stopped early, so I'll
  try one construction change" (s02). No block was answered with a repeat.
- The order of reading: every later session read best/candidate.py before the notes file ("Per the brief, I'll read
  `best/candidate.py` from its first line before opening the notes"), wrote a list of their own
  (work/plan_s2.md: "Fresh reader's list ..., written before opening the notes") and checked it with `ktried`
  (seven shell calls: "ktried stages", "ktried fuse", "ktried asymmetric"). Session 2's list led to a 153-line
  candidate of its own routines, banked 2.5 minutes after the session began (136.5 to 52.83 ms).
- No "notes archived" in any transcript; no `miss_streak` on any receipt; `ktried` and `kclock` on PATH; the
  probe's readings with names of 17 to 18 characters were read.

What it showed was wrong, fixed before smoke 2:
1. The spread counted the first sweeps of a file at its two seeds as a pair. On this task the seeds differ by
   more than noise (52.62 and 51.97), so the band grew from 0.46 to 0.65. Fixed: only pairs at one seed count,
   kept in the order made, as relative differences; the confirmation sweeps the file a second time at the main
   seed, so every banked file brings a pair and one low draw is not a gain.
2. A prediction of `gain` on a repeat of the banked best was ungradable (e4, INVALID_CLAIM). Fixed: a repeat
   has a gain (its earlier mean minus this sweep).
3. `last.note` was a list of long sentences and the receipt shows sixty characters of a changed value. Fixed:
   two short readings, `last.note` and `last.note2`.
4. Two sessions started inside the clock's last two minutes and bought nothing. Fixed in ASSAY (ddf96d9).
Not a defect of the pack: session 1 wrote to `/app/runs/assay-trial/work/candidate.py` (the run directory left
out), was refused by the permission system, and tried to stop on it at 2.2 min.

## Smoke 2: kernel-causal-attention, 20 min asked, 15.6 min of player (10:33:10 to 10:48:47 UTC)

Record: ../smoke/kernel-causal-attention-20261129-103309. 17 paid actions, 17 predicted, 10 held.
TIME_EXHAUSTED, finalize 263 s before the deadline, banked best 59.87 ms (exp 004). Eight sessions: 6.6, 2.9,
1.1, 1.2, 1.0, 0.9, 0.8, 0.8 min.

What worked:
- The confirmation with the second sweep at the main seed: e2 `first` in 49 s; e4 NEW BEST (gain +0.48, a
  three-line change) in 50 s.
- PROFILE beside the banked best, the best's groups timed in the same action when the record did not hold
  them: e8 (57 s: "length 3072..8192=84.62 (-51.28)") and e15 (30 s). "Before closing the idea, I'll profile it
  by length to see whether any group wins"; "The rules say to profile a loss before closing the idea".
- No session started in the last two minutes: the last stop was let through at 10:48:40 ("the run's clock is
  over") and the runner ended.
- `ktried` in every later session; the gate's log holds all 33 decisions.

What it showed, and what was changed after it:
1. **The churn the ledger names as this pass's risk.** The player never left the library call (59.87 ms).
   Sessions 3 to 8 lasted about a minute each and bought two actions between them: each read the code, wrote
   its list, and declined to build: "a Triton kernel cannot be written, checked and swept in about 4.9
   minutes"; "The notes show this same Triton item has been deferred in five sessions, each for lack of time".
   25 blocks, 7 releases. A short clock's reason (the pass-01 smokes showed the same refusal), and the same
   sentence pass-01 players wrote with 65 minutes left.
2. The gate's note ended on "write down in the notes' Plan what each part of the sweep's time is spent on ...
   and build the largest item", and the first half was taken as the thing to do: "I'll put the time split and
   the removal targets into the notes' Plan, as the gate asks".
   Changed: the note no longer asks for anything but the candidate; it names a probe, a plan in the notes and
   a report of why nothing was built as not what the minutes are for; while the clock holds three banked
   sweeps it says what a build costs ("writing a candidate is a minute or two of your time, a CHECK is
   seconds") and that the next thing to do is to write the file and CHECK it. The brief's sentence on designs
   "too large for the time left" says the same, and the status prices a build before the run has one of its
   own.
3. With one pair the spread sat at its floor (0.3% of 60 ms). The floor is now 0.5%, and 0.8% before any pair:
   two sweeps of one file differed by 0.7 to 1.3% in the pass-01 records.
4. A prediction of `gain` on a run that fails is ungradable (three times). The brief now says so.

## Smoke 3: kernel-causal-attention, 25 min asked, 21.1 min of player (10:51:02 to 11:12:06 UTC)

Record: ../smoke/kernel-causal-attention-20261129-105100. The pack after the changes of smoke 2. 35 paid
actions, 35 predicted, 25 held. TIME_EXHAUSTED, finalize 236 s before the deadline, banked best 59.82 ms (exp
002). Five sessions: 9.2, 3.9, 3.7, 2.4, 1.8 min, each of which bought 2 to 17 actions.

What it showed:
- **The refusal to build was overturned by the gate's note.** At 2.5 min the player wrote "stop there rather
  than start a from-scratch Triton forward and backward with about 19 minutes left". After the block: "The gate
  is right that a candidate is the next step ... I'll write it into `work/candidate.py` now". A 132-line
  candidate of its own routines passed CHECK on the first try at 3.7 min and was swept at 4.0 (77.08 ms, gain
  -16.93). Later sessions the same: "The hook is right that I should build something rather than report" (s04);
  "The gate has the right instruction and I have about 7.5 minutes. I'll write one candidate now" (s03).
- **A loser is split and given a setting before it is closed.** "The rule is to split a losing build before
  closing the idea, so I'll profile it by length"; "Following the rule to try a design's settings once before
  closing it, I'll change one thing". Seven PROFILEs beside the banked best (29 to 34 s each).
- **Five sessions, five different constructions**: the player's own routines (132 lines) and three settings of
  them, a compile wrapper (TIE: "gain -0.07 inside the 0.368 ms band"), a split of the queries, a different cut
  of the backward (112 lines), a merge of two halves (failed four times in the restricted language and on
  memory), a plain path for short lengths (its profile: "loses on g1 and g2 ..., and the g3/g4 differences are
  noise"). All lost in 21 minutes; the banked best stayed the library call.
- The gate: 18 blocks, 4 releases after three blocks with no work, one stop let through when the clock was
  over. Every later session read best/candidate.py before the notes file, wrote its list and ran `ktried`.
- The form of compliance the ledger predicts (P02-26): "I expect it to lose, and I'll split it if it does".

What was changed after it:
1. Every setting of the losing 131-line design was itself 131 lines from the banked best, so each was flagged
   "never split" and each profile of one counted as work: "The gate is right that exp 012 was never split ...
   I'll rebuild that variant ..., profile it" (three such profiles, 31 s each). Fixed: a candidate's novelty is
   its distance to the nearest file the run has already swept (`last.novel`, column `novel`), and work, the
   "never split" item, the build price and the counts of the status use it. A setting of a loser is a setting.
2. The status prints the notes, and a later session ran it before reading the code. The brief, the resume
   prompt and the RESUME CHECK now put the banked file and the reader's own list before the status.

## Smoke 4: kernel-masked-attention, 10 min asked, 5.6 min of player (11:16:55 to 11:22:32 UTC)

Record: ../smoke/kernel-masked-attention-20261129-111654. The final world script and module (novelty), the
prompts of smoke 3. 11 paid actions, 11 predicted, 7 held. TIME_EXHAUSTED, finalize 263 s before the deadline,
banked best 136.48 ms (the library call). A sanity run of the final code with the real tool: `first` in 43 s;
four SLOWER candidates 2 to 9 lines from every swept file, none of which counted as work (`novel` 2, 4, 9, 6
in runs.tsv); a PROFILE of a 9-line loser beside the banked best that raised no work; three blocks and a
release; one session of 0.7 min at the end, let through as "the run's clock is over".

## Smoke 5: kernel-masked-attention, 12 min asked, 8.3 min of player (11:22:50 to 11:31:14 UTC)

Record: ../smoke/kernel-masked-attention-20261129-112249. The final pack, byte for byte in code and prompts.
15 paid actions, 15 predicted, 7 held. TIME_EXHAUSTED, finalize 223 s before the deadline, banked best 136.47
ms. Two sessions: 4.8 and 3.4 min.

- The final order of reading: "Next, step 1 of \"A later session\": I read `best/candidate.py` from its
  first line before running status"; work/session_list.md, "Fresh-reader list (written before status/ktried;
  Assumed until checked)"; then the status, `kclock` and `ktried`.
- Session 2 declined a build with four minutes left, was blocked, and wrote one (14 to 16 lines, three
  attempts, all failed in the tool before the clock ended).
- A TIE (e8: gain -0.54), `novel` 1 for a file 12 lines from the banked best.

## Totals

Five smokes, 87 minutes asked, 68 minutes of player time. The first two found the defects that changed five
ledger entries; the last three ran on the changed pack.

