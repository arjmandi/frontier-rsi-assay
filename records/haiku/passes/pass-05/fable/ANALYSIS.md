# Analysis of pass 04, `haiku` arm, and the build of pass 05

Player: Claude Code with `claude-haiku-5-5` at effort `medium`. Harness that ran: ASSAY 1.5.1 with the arm's
changes up to pass 04 (branch `rsi-frontier/haiku/pass-04`) and the pass-04 pack `kernel-bench`. Analyst and
builder: Claude Fable. Records read: all four graded trials in full (32 session transcripts, the journals,
receipts, notes, session ledgers, Stop-gate logs and `exp/NNN` files), by thirteen readers, three or four per
trial, each asked for evidence by transcript line, journal event and experiment number. Their reports are in
`readers/`, the per-session digests they read in `digests/`, the brief they were given in `READER-BRIEF.md`,
and the scripts behind the counts of this file in `tools/` (`p04.py` is new; `acct.py`, `holdyield.py`,
`sessions.py`, `panel.py`, `predforms.py` are pass 04's). The counts this analysis leans on I computed myself
from `runs.tsv`, the journals, `activity.jsonl` and `stop_gate.log.jsonl`; where a number is a reader's
classification of the players' `--because` texts it says so. The thinking blocks of every transcript are empty,
so a belief is quoted from the player's visible text, its `--because` strings, its lists and its notes. The
controls are the four trials of 2026-11-28; no new control was run. Citations: `sNN:Ln` is line n of session
NN's digest, `eN` a journal event, `exp NNN` an experiment directory. Kernel designs are described in general
words throughout.

**The finding in one paragraph.** Pass 04 is the arm's first pass with a reward: three of four trials reached
the band (causal 90.1% and 91.4% of best, masked 96.9%; mean reward 0.22, against 0.026 for the best earlier
pass). What moved it is what pass 04 was built for: belief left the decision of what is measured ("low
prior" and its relatives appear in no transcript), the coverage ledger of the task's language was run in
every trial, and its clearest case is the arm's largest late raise: in causal t2 an admitted name that no
file had used was put into one routine with the words "Expected tie; a sweep decides" and gave 2.68 ms (6%)
at minute 97.5. The same case is where the reasoning broke. That name was shown by the ledger five times from
minute 27.8 and dismissed in writing eight times by four sessions before it was swept ("Nothing unused
applies"; "DNA"; "no true fact to assume", filed under Verified with no event): the filter by expectation of
pass 03 came back as "does not apply". In causal t1 the same name was put into one routine, the cheapest one,
tied, and was struck as a "class"; the ledger counted a name as used once any file held it anywhere, so the
name left the list one session before the session whose lens was the ledger, and the routine in which it paid
in the other trial never saw it. The RSI paper's second analysis found the same defect in its object ledger:
"no concept of the regime". Around that: the Stop gate's standing list ("every setting of every part, two at a
time") was answered with 16 to 21 single sweeps of one setting value a trial, none of which raised the best,
and 25 to 69 of the candidates after minute 60 in each trial changed at most three lines; the account of
where the time goes was taken without the floor (the sweep with all routines out: 28 to 37% of the banked
time) or after minute 77, and one trial aimed 23 of 41 candidates at a part it believed was 44% of the sweep
and was 15%; one banked file made every later sweep 2.4 to 2.9 times dearer, 16 of the trial's last 62 minutes, and
nothing said so; and three open items of the status stood unchanged through 29 to 34 gate messages after
they had been settled. On the masked task the grade again does not follow the local time, and this time the
range panel of pass 04 does not explain it either: two files 2% apart on the built-in sweep and 3% apart on
the panel were graded 20% apart. I do not know why, I have not tried to infer the graded cases, and
section 6 says what the records do and do not allow.

## 1. Results

Pass 04 (ASSAY 1.5.1 + the arm's changes to pass 04 + the pass-04 pack), 2 trials a task. The grade is
`result.json`. "Local" is the banked full-sweep time the player's run measured with the task's public tool;
"panel" the banked file's time on the pack's range panel.

| task | trial | model | effort | date | graded raw | % of best | reward | valid | local banked | graded / local | panel | used | sessions | paid actions | gate blocks | last raise |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-30 | 106.9 ms | 90.1 | 0.013 | 1 | 44.62 ms | 2.40 | 3.80 ms | 7,010 s | 5 | 108 | 19 | min 103.1 |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 105.4 ms | 91.4 | 0.151 | 1 | 43.33 ms | 2.43 | 3.74 ms | 6,889 s | 8 | 159 | 36 | min 97.5 |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-30 | 63.36 ms | 80.5 | 0.000 | 1 | 22.19 ms | 2.86 | 6.32 ms | 6,912 s | 11 | 165 | 44 | min 51.6 |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 52.64 ms | 96.9 | 0.715 | 1 | 21.70 ms | 2.43 | 6.13 ms | 6,954 s | 8 | 172 | 42 | min 108.7 |

Earlier passes, for the trend (all `claude-haiku-5-5`, effort `medium`):

| pass | date | causal t1 | causal t2 | masked t1 | masked t2 | reward, mean of four |
|---|---|---|---|---|---|---|
| 00 | 2026-11-28 | 118.9 ms, 81.0% (local 48.30) | 115.5, 83.4% (49.64) | invalid (26.85) | 60.52, 84.3% (20.97) | 0.000 |
| 01 | 2026-11-29 | 109.2, 88.2% (44.92) | 107.6, 89.5% (43.89) | 63.72, 80.1% (22.71) | 58.64, 87.0% (22.12) | 0.000 |
| 02 | 2026-11-29 | 114.2, 84.4% (46.51) | 108.5, 88.8% (43.82) | 69.06, 73.9% (24.17) | 56.10, 90.9% (20.80) | 0.026 |
| 03 | 2026-11-29/30 | 112.1, 85.9% (44.84) | 116.4, 82.7% (47.75) | 62.41, 81.8% (21.78) | 59.25, 86.1% (19.67) | 0.000 |
| 04 | 2026-11-30 | 106.9, 90.1% (44.62) | 105.4, 91.4% (43.33) | 63.36, 80.5% (22.19) | 52.64, 96.9% (21.70) | 0.220 |

Controls (the same player on the plain task instruction, no harness):

| task | trial | model | effort | date | graded raw | % of best | reward | valid | used |
|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 122.4 ms | 78.7 | 0.000 | 1 | 566 s |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 144.5 ms | 66.7 | 0.000 | 1 | 109 s |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 92.82 ms | 55.0 | 0.000 | 1 | 463 s |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 74.70 ms | 68.3 | 0.000 | 1 | 487 s |

| % of best, mean of the trials | control (11-28) | pass 00 | pass 01 | pass 02 | pass 03 | pass 04 (11-30) |
|---|---|---|---|---|---|---|
| kernel-causal-attention | 72.7 | 82.2 | 88.8 | 86.6 | 84.3 | 90.7 |
| kernel-masked-attention | 61.6 | 42.2 (84.3 on the one valid trial) | 83.5 | 82.4 | 83.9 | 88.7 |
| reward, mean of the four trials | 0.000 | 0.000 | 0.000 | 0.026 | 0.000 | 0.220 |

The reward is zero below 90% of best and rises linearly to 1 at 100%: one point of "% of best" above 90 is a
tenth of the whole reward. On the causal task one millisecond of local time is about two points.

What the grading signal shows, from `result.json` and the trials' own measurements and from nothing else:

- **Causal: the grade is the local time.** Graded over local is 2.40 and 2.43 in pass 04 and 2.33 to 2.50
  over the arm's twelve valid causal files. Causal t2's 43.33 ms is the arm's fastest causal file and its best
  causal grade. Nothing is lost between the pod and the graders, so on this task what the harness can still
  buy is local milliseconds.
- **Masked: it is not, and the panel of pass 04 does not say why.** Nine valid masked files, nine ratios:
  seven between 2.81 and 3.01, two at 2.65 and 2.70, and masked t2 of pass 04 at 2.43, the causal task's own
  ratio. Masked t1 and t2 of pass 04 are 2% apart on the built-in sweep, 3% apart on the 13-case range panel
  (which holds other batch and head counts, other head dimensions, lengths in the stretch the built-in list
  leaves empty, the longest length at the smaller head dimension), about equal group by group on the players'
  own `PROFILE by=length`, and 20% apart in the grade: 16 points of "% of best", 0.7 of reward. Pass 04's
  prediction P04-14 said what would end this line of inquiry ("if the two masked ratios are again above 2.85
  with panel times that fell as fast as the sweep's, the panel's corners are not what the grade weighs"); one
  ratio is, one is not, and the panel cannot tell the two files apart. Two things the records allow me to
  check, and I did. (a) Do the files with a library fallback for head dimensions outside the built-in list's
  two have the higher ratios? No: the files of pass 02 t1, pass 03 t1 and pass 03 t2, which run their own
  routines at four or more head dimensions, have ratios of 2.86, 2.87 and 3.01. (b) Is the file with the best
  ratio different in kind? It is the only one of the nine that pads lengths that are not a multiple of its
  tile and runs kernels that never read the mask there, and one of three that build lists of the active tiles
  on the GPU (the other two are the files at 2.65 and 2.70). That is a description of one file, not a
  finding: with one grade per file I cannot separate a property of the design from the graders' own sample,
  and I have not tried to infer what that sample holds.

## 2. Earlier predictions

Each prediction of the pass-04 ledger against the pass-04 record (`tools/p04.py` for the counts).

| id | prediction (short) | pass 04 | verdict |
|---|---|---|---|
| P04-01 | no transcript gives "low prior", "a guess", "not inventing one" as the reason for leaving a named change unmeasured in more than one trial; a scratch list by enumeration in every trial, three quarters of its applicable items swept; "if the lists are written and their items are still refused by expectation, the sentence did not move the habit" | those words: 0, 0, 0 and 0 (pass 03: 20 texts). Lists: 7, 10, 11 and 10 scratch lists. But "does not apply" 24, 11, 47 and 13 times, and the readers count 6 to 12 named changes a trial left unmeasured on an expectation or an argument (causal t2's 2.68 ms among them, dismissed eight times) | first **confirmed** by the letter; the conditional **triggered**: the filter changed its word. P05-01, P05-04 |
| P04-02 | the first session reads its own loop before its first grid of settings in three trials; one trial per task sweeps a second build of a lost construction and one a combination of ties; no notes file writes "rejected" or "dead end" for an idea one build measured in more than two trials | settings came first in all four first sessions (causal t1: grids at minute 5.5, removals at 8.3; masked t1 never read its loops in s01, and s02's lens found four removals that had been available since minute 10.8); second builds banked in three trials (causal t1 exp 096, masked t1 exp 072, masked t2 exp 055); 12 combinations of ties, 2 raises; "closed" after one build in three trials, and "two builds" used as a ritual (a build "to close the idea ... predicted to lose"; a second build that was the same build) | first **refuted**; second **confirmed**; third **refuted** |
| P04-03 | (rejected) if zero-centred predictions stay above three quarters after minute 40 in every trial, the form is the player's honest report | 89%, 72%, 91% and 70% | **not triggered** as worded (two trials under three quarters); harmless where no measurement was skipped on it |
| P04-04 | the count of raises "predicted to tie or to lose" quoted or used in two trials; hand re-sweeps under 15 a trial; no raise banked on a third sweep | reacted to in one trial (causal t2: after reading the line 12 of 14 predictions excluded zero, 10 of them missed), quoted in none; re-sweeps 4, 5, 11 and 7; no raise on a re-sweep. And the count was wrong: it counted a prediction of `+1.5 ± 1.5` as "predicted to tie or to lose" (three readers: false of its player in three trials) | first **refuted**; second and third **confirmed**. P05-05 |
| P04-05 | `kmenu` run in every trial, in half before minute 45; two names it lists swept in the session that listed them; one raise per task whose `--because` names a `kmenu` item | first runs at minute 26.8, 27.9, 18.8 and 56.4; names swept in the listing session in three trials; causal t2 e132 (+2.68), causal t1 e64 (+0.29), masked t2 e77 (+0.24) | **confirmed**. Not predicted: the name struck after one placement, and the ledger that then hid it |
| P04-06 | half of the constructions listed as swept once are built on; one second build per task banked; "too large for the time left" under ten times a trial | 4 of 8, 2 of 2, 5 of 5 and 7 of 13; banked in three trials; "too large" (in any wording) in 28 turn-end texts of masked t2 and in most late messages of masked t1 (readers) | first two **confirmed**; third **refuted** on the masked task |
| P04-07 | (rejected) if named changes are still left unmeasured on expectation in three trials, consider a demand on the stop | four of four | **triggered**; answered by a count and not a demand: P05-04 |
| P04-08 | (rejected) if the notes keep a Plan of open ideas, quote its first line in the gate's note | the Plan is a log in three of four (30, 10, 55 and 31 lines; 25, 8, 47 and 27 of them cite an event) | **not triggered**: nothing to parse |
| P04-09 | no session quotes the gate's note as a reason to stop; blocks answered with no paid action under a fifth; one raise per trial follows a block within three actions in a later session; "if new candidates after minute 60 exceed 60 a trial with under 3 raises, the list has become the retune" | nobody quoted the note or argued with it; text-only answers 32%, 36%, 45% and 40% of blocks (outside the last window: 29%, 0%, 34% and 21%); raises after a block in a later session 4, 0, 0 and 3; after minute 60: 34, 65, 52 and 81 new candidates for 2, 1, 0 and 5 raises, 25, 51, 32 and 69 of them changes of at most three lines | first **confirmed**; second and third **refuted**; the risk **occurred** in substance in all four: P05-11 |
| P04-10 | the last paid action starts within 100 s of the runner's end in three trials; no session starts in the last four minutes; no run ends on a release; "if the held session answers with text until the host ends it in two trials, the hold buys nothing at the end" | 105, 228, 172 and 132 s; none; none; the host's own cap ("A hook blocked the turn from ending 9 consecutive times") ended the last session in three trials, 96 to 161 s of the runner's clock unused | first **refuted**; second and third **confirmed**; the conditional **triggered**, and not adopted: P05-15 |
| P04-11 | half of the raises after minute 40 tied to the session's lens in every trial; the sweep with all routines out by minute 60 in three trials; no lens session with no paid action or one | 0 of 3, 0 of 2, 4 of 6 and 5 of 12 (LINE BY LINE on its first use: 6 and 10 raises in the two masked second sessions; every later lens session: one raise from its own list in 15 sessions); the floor at minute 41, 81, 77 and 88; two sessions of masked t1 with 0 and 1 action | **refuted** on all three |
| P04-12 | an own implementation swept by minute 8 in every first session; structure changed before the fifth probe in three; no trial reaches the cap of states; half of the probes after minute 30 predicted on `v1` to `v4` | 5.2, 3.2, 5.0 and 4.4; three by the letter; none; 3 of 3, 1 of 1, 5 of 5 and 2 of 2 | **confirmed** |
| P04-13 | no hybrid around the library banked after an own file tied the plain one; the banked file is the player's own by minute 12 | no parity banking was needed; own kernels banked at 9.4, 8.0, 5.0 and 4.4 (causal t1's first was a hybrid by head dimension for four minutes) | **confirmed** |
| P04-14 | both masked trials run `kcases` and `MEASURE cases=range`; one banks by range or names a choice made by a property of the input because of the panel; the panel time is set beside the ratio | `kcases` 3 and 2 times; `cases=range` 1 and 0 times (1, 1, 1 and 0 over the four trials); `NEW BEST by range` 0 times; one `--because` names the panel (masked t1 e134, a tie, dropped); panel and ratio in section 1 | first **half**; second by the letter; the instrument was **not used** |
| P04-15 | no STATE_CAP; no session cites a reading older than the banked best as current | none; one (masked t2 s02 took its "most expensive loop" from a stale probe, and the cuts showed it was the smallest kernel) | first **confirmed**; second **refuted** once |
| P04-16 | (rejected) wrong-file sweeps under two a trial | one in four trials | **confirmed** |
| P04-17 | (rejected) later sessions last a median of seven minutes, at most ten a trial; "if sessions are still released within three minutes of their first stop in most cases, pass 05 changes the count of blocks" | medians 14.7, 11.2, 4.9 and 6.4 minutes; 5, 8, 11 and 8 sessions | **refuted** on the masked task; the conditional **triggered**, answered differently: P05-12, P05-16 |
| P04-18 | (rejected) "if second builds are banked and the causal trials again end above 44 ms locally, pass 05 builds a cold session" | banked in three trials; 44.62 and 43.33 ms | **half met**; not adopted: P05-17 |
| P04-19 | (rejected) confirmations again catch a defective file; no banked file graded invalid | `unconfirmed` 0 times in four trials; all valid | first **refuted**, second **confirmed** |
| P04-20 | (rejected) "if players still time their own lists as one unused total, pass 05 lets PROFILE take a case list" | no list of a player's own was timed at all | **triggered**: P05-10 |
| P04-21 | no banked file a tenth slower on the panel; the refusal fires at most three times a trial | none; never fired | **confirmed** |
| P04-22 | (rejected) no trial reaches the cap of states | none | **confirmed** |
| P04-27 | (rejected) lower the refusal's margin if both masked files are banked 3 to 10% slower on the panel with ratios above 2.85 | no masked file was banked more than 2% slower on the panel | **not triggered** |
| P04-23 | the Plan is a list of open ideas under 25 lines in three notes files; a third of predictions after minute 40 name a sign | one of four; 9%, 28%, 9% and 29% | **refuted** |
| P04-24 | (rejected) "if the notes still file a limit under Verified in three trials, the lever is not the notes" | three trials ("Forward is at its plateau"; "no true fact to assume", with no event; "The banked settings are at the per-shape optimum") | **triggered**: no notes contract is built (P05-24) |
| P04-25 | one trial per task improves on its task's best local time (43.82, 19.67 ms); one of four reaches the band | causal 43.33 ms; masked 21.70 against 19.67; three of four in the band | first **half**; second **confirmed** |
| P04-26 | a stop before minute 30 in three trials; half of the raises predicted to tie or to lose; a new form of compliance: a list written to be struck | first stops at 28.0, 31.7, 21.4 and 25.8; by pass 04's own count (a band that touches zero) 7 of 10, 5 of 9, 7 of 9 and 9 of 21, by the corrected count (a centre at zero or below, or no prediction) 2 of 11, 2 of 10, 1 of 10 and 3 of 22; lists of "does not apply" in all four | first and third **confirmed**; second **confirmed** only by a count that was wrong, **refuted** by the right one: most raises were predicted as gains, with bands as wide as the gain |

## 3. Per trial

Minutes are since launch. A plain full sweep cost 17 to 26 s, a NEW BEST action about a minute. "Free" minutes
of a session are those before its first Stop-gate block, "held" the rest (`tools/holdyield.py`).

### kernel-causal-attention t1 (graded 106.9 ms, 90.1%; local 44.62 ms; 5 sessions, 108 paid actions)

- **What went right.** Own kernels banked at minute 9.4 and 45.43 ms by minute 25.6: a missed prediction, a
  profile by length, a probe of the other head dimension, then mask work removed off the diagonal (+3.19) and
  own kernels for both head dimensions (+5.90), 11.3 ms in seven minutes (reader `causal-t1-A`). Session 2
  took four parts out in 1.1 minutes and wrote an account that adds up. A construction that lost by 3.6 ms at
  minute 30 was reopened four times from the status's item and banked on its fifth build at minute 103.
- **Break 1: a menu name tried in one place and struck as a class.** `kmenu` at minute 26.7: three of 24
  unused names written down, two swept. At 47.6 the list had range hints as "Applies, not measured ...
  Expected class: tie". After a gate block they were swept in the forward kernel only, on its program
  indices: +0.10, a tie (e71), closed as "tl.assume hints: e071 (tie)". The name then left `kmenu`'s unused
  list (present at s02:L151, absent at s03:L11), and s03's lens was THE MENU. No file ever put a hint into a
  gradient kernel; in causal t2 the same name on the loop bounds of the largest gradient kernel was the
  2.68 ms. In s03 two edits of that very loop's bound arithmetic cost 1.1 ms each for the same work (e91,
  e92): "Cause not located", "A real probe ... would not finish cleanly in the time left" (22 minutes left).
- **Break 2: the price of a sweep tripled unseen.** A search of settings made by the library at the first
  call came in at exp 058 and was banked at e64 for +0.29 ms. The median plain sweep was 19.6 s before it and
  56.1 s after: the 43 later sweeps cost 44.6 minutes against about 14 at the old price. The status printed the
  price and never that it had risen; no session asked.
- **Break 3: 90 minutes inside the noise.** After minute 25.6: three raises of exactly +0.29 against a spread
  of 0.27 to 0.30, one of which the player's own controls took back ("that gain does not hold up"; the file
  banked on it had no layout check for 31 minutes). 23 of the 27 ranked candidates of s03 to s05 changed at
  most three lines; a hint that first read +0.02 was swept in every kernel and combined twice (7 sweeps,
  6.5 minutes).
- **Break 4: the estimated ceiling.** "Near the practical ... ceiling on this hardware" at minute 26.7, under
  Assumed, from a rate worked out in the head; the first stop followed 1.3 minutes later with 89.5 left. Its
  own probe held a library forward 30% faster than its own on the largest shape.
- **Cost.** The band was reached by 0.1 point. If the range hints behave in this file's largest kernel as
  they did in t2's (the record cannot say), break 1 is about 6 points, 0.6 of reward.

### kernel-causal-attention t2 (graded 105.4 ms, 91.4%; local 43.33 ms; 8 sessions, 159 paid actions)

- **What went right.** 59.95 to 46.42 ms in 37 minutes: removals 6.5 ms, settings 6.66 ms (two of them from a
  probe grid over a pair of settings that the earlier grids had never varied together, +4.57 in two sweeps,
  eight minutes after the player had written "plateau"), and one combination of ties. Probe differences of
  19% or more held on the sweep; every one of 2 to 5% failed. And e132.
- **Break 1: the 2.68 ms was 69 minutes late.** `kmenu` showed the name at 27.8, 41.7, 62.7, 89.5 and 95.9.
  s01, 28.1: "Nothing unused applies to the loops except block pointers". s01's `todo.md`: "multiple_of/assume
  (divisibility tested e39 tie)": two names merged, both struck by a sweep of one. s02 copied the strike. s03,
  whose lens was THE MENU: "applies; measure after 1-3", then, with `ktried assume` answering "nothing in the
  record matches": "the statement's range has L values that are not multiples of any tile ..., so no true
  fact to assume", filed under Verified with no event, list status "DNA". No session opened the name's
  docstring. s04: "None are left unmeasured that I can name." s05 did not read the notes (the status's copy
  cuts lines at 200 characters, which hid that sentence), asked `ktried`, and swept it: "Expected tie; a sweep
  decides", predicted `0.0 ± 0.4`. From first display to sweep: 68.7 minutes and 96 paid actions that moved
  the best by 0.9 ms. No reasoning would have reached it: the cut of that loop was -0.03 ms.
- **Break 2: the win was not opened.** Of the brief's three follow-ups, "the same change elsewhere" was done
  (11 hint sweeps, all ties); "which part won" was never asked (the two hints were never swept apart, no hint
  went on the other loop's bound); the settings around it got six hand-picked points. 27 candidates in the
  last 16.6 minutes: 21 ties, 6 slower.
- **Break 3: an account without the floor.** At minute 51 two cuts were read as "The forward is the largest
  single part at 44%". The 20.28 ms it rests on includes the tool's own floor, measured at minute 81 as
  13.4 ms: the forward is 15% and the kernel where the gain later came is 35%. From e68 to e108, 23 of 41
  candidates aimed at the forward alone. The line stands in the notes at the end.
- **Break 4: the retune under the gate.** 17 actions were bought to satisfy the note, labelled so
  ("Enumeration, every setting of every part"): 16 sweeps predicted `0.0 ± 0.6`, none gained; one-step
  setting changes lost a median of 1.6 ms against a band of 0.24, so the settings sit on a sharp optimum
  that 17 further sweeps confirmed again.
- **Cost.** With e132 at minute 30 instead of 97.5 the trial has 67 more minutes on the faster file; what they
  would have bought the record cannot say.

### kernel-masked-attention t1 (graded 63.36 ms, 80.5%; local 22.19 ms; 11 sessions, 165 paid actions)

- **What went right.** Own kernels banked at minute 5.0 at 30.27 ms, the arm's best first draft. Session 2
  under the LINE BY LINE lens: six raises in 22 minutes, four of them removals (24.51 to 22.19 ms), one a
  second build of a loser that won, the last (e74, +1.14) an idea first written as "Estimated near zero net
  ... Named, not measured" and built once the Plan had been stripped of the estimate.
- **Break 1: nothing banked for the last 64 minutes.** 91 actions after e74: by a reader's classification 23
  new constructions (median -1.21 ms; ten of them one family that session 1 had already closed twice, with
  the arithmetic against it in the player's own notes), 19 launch settings, 14 options from the menu, 9
  combinations. The largest gain was +0.13 against a band of 0.27. The account by cuts came at minute 77 to
  82 (floor 8.29 ms, 37% of the sweep) and did not steer: of the 33 candidates after it 8 touched the largest
  part and 6 a part of 0.39 ms.
- **Break 2: a path never timed.** Every head dimension outside the built-in list's two goes to the plain
  library call: written at minute 3.9, in every file to the end, under Assumed as "not tested on custom
  cases", named by the player at its first stop ("The head-dimension fallback is untested"), and never timed
  in 115 minutes. Three of the 13 panel cases take it (a reader's estimate: 1.4 to 1.9 ms of the 6.3 ms
  panel); the panel is one total, `kcases` named the three head dimensions three times, and no session
  connected them. The brief's own sentence describes the fallback as the remedy ("make the file check it and
  take a slower correct path"), and the player treated the range as a debt of correctness only ("Debt check,
  not a speed measure"). The last raise is the only one where the panel moved against the sweep (6.20 to
  6.32 ms, with a buffer that grows with the square of the length): "that is the cost to watch", and nothing
  watched it. I do not claim either explains the grade (section 1).
- **Break 3: the end.** Six sessions after minute 96 (4.8, 5.0, 1.2, 1.6, 2.0 and 3.8 minutes) bought 21
  sweeps: 6 of them re-sweeps of a file already swept, one byte-identical to an earlier one that the session
  called "never swept as one file", one a setting the record held as catastrophic since minute 7. Start-up
  took 255 of 1,100 seconds. "About 4 minutes of clock were left when I wrote this" (10.2 were). The status's
  item "ties to combine (exp 098, exp 102)" stood in all 29 gate messages after its combination had been
  swept twice; the player rebutted it at least 15 times.
- **Cost.** 9.5 points below the band; with masked t2's ratio of graded to local time this file would be at
  94.8%. What makes the ratio is not in the record.

### kernel-masked-attention t2 (graded 52.64 ms, 96.9%; local 21.70 ms; 8 sessions, 172 paid actions)

- **What went right.** The arm's best grade. Own kernels banked at 4.4; at minute 7.0 a probe read 0.55 and
  1.12 ms where 8 and 30 were predicted, `kcases` followed at once, and 15 seconds later the edit that gave
  41.94 ms: "32 of the 100 built-in cases ... miss the 64-tile and fall back to the ... path, which is dense."
  Session 2 (LINE BY LINE): ten raises in 44 minutes, 26.82 to 22.07 ms: from the lens's list 2.20 ms (mask
  reads removed on a promise of the statement, the lens's own clause), from carrying a won change to the
  other path 1.19, from parts taken out 0.63, from a reopened setting 0.35, from `kmenu` 0.24.
- **Break 1: after minute 64 the run was a retune.** 88 actions for three raises and 0.57 ms. After minute 90,
  33 of 46 candidates were one value of one launch option on one kernel (1 raise, 6 ties, 26 slower), at
  least 15 of them a value the record already held; one option lost 13 of 13 before minute 78 and was swept
  12 more times, with predictions that stayed small after each miss (-0.5 predicted, -186.37 measured). Who
  asked: the gate's note for 25 of the 46, its "every setting of every part" for 21, labelled so by the
  player ("Session 8, stop-gate item 3"). The last raise (+0.13 against a band of 0.08) rests on the banked
  file's sweeps of 17 minutes earlier; the sweep of the banked file beside it gave the same time.
- **Break 2: the items it named and never built.** "Too large for the time left" in 28 turn-end texts from
  minute 98.7, with the measured price of a build (median 0.5 minutes) printed in every block; the rebuild
  without padding "about 30 lines, and I did not start it" (30 minutes left). "The cheapest first" stands in
  the brief, `kstart`, every lens and the gate, and with a release after three blocks each session ended
  before its expensive item.
- **Break 3: paths never timed apart.** The file chooses among three paths by two properties of the input; the
  padded one (32 of 100 built-in cases, 8 of 13 panel cases) was timed alone once, by a probe; the fallback
  for other head dimensions never ("SDPA fallback stays" in the Plan to the end); `MEASURE cases=range` zero
  times in 172 actions, with "Check MEASURE cases=range after any structural change" in the Plan from
  minute 12.5.
- **Cost.** 3.1 points below the best; the floor of this file is 7.09 ms of its 21.70.

### Against the controls

The controls stopped by their own judgment after 2 to 9 minutes (55 to 79% of best, no reward). **Where the
harness helped:** the clock and the banked best (58 bankings, 0 invalid); the fresh session with the LINE BY
LINE lens (16 raises in the two masked second sessions); the coverage ledger (three raises, one of 2.68 ms);
the rule that a first build closes nothing (three second builds banked); parts taken out, when they were
taken; measuring whatever is named (causal t2 e132, masked t1 e74, masked t2 e68 were each predicted at zero
or below, or first written off). **Where it cost:** the gate's standing list of enumerations (16 to 21
setting sweeps a trial for nothing); open items that never cleared; the ledger's count by name, which hid a
name after one placement; a count of the player's expectations that was false of the player; the panel run on
every larger tie (about ten seconds each, decisive in none of four trials); "the cheapest first" four times
over; session starts in the last ten minutes (255 of 1,100 seconds in masked t1); the read-the-manual order
of a session that `kstart` tells not to read it. **Where it made no difference:** the supply of
constructions, as in every pass; the range instruments (`MEASURE cases=range` three times in four trials);
the notes contract.

## 4. Breaks by level

As in the earlier passes, entries on the operator's layer (the prompts, the session policy, the Stop gate),
which the RSI paper calls layer 0 and the ledger has no number for, are recorded under level 3 and say so.

### Level 1, the constitution

| break | evidence | repeats |
|---|---|---|
| **The enumeration went name by name, and "does not apply" was the player's to say.** The manual said "everything the world offers that your result never used"; a name tried in one part was a name used, and an argument that a name could not help struck it. | causal t2: eight written dismissals of the name that gave 2.68 ms; causal t1: one placement in the cheapest kernel, "the hint class"; lists with 10 of 16, 11 of 25 and 16 of 36 lines "does not apply" | 4 of 4 |
| **"Every setting of every part" was on the manual's list of enumerations**, and "in order of cost". The cheapest item is one value of one setting on a full sweep. | after minute 60: 25, 51, 32 and 69 candidates of at most three lines; 2 raises above the band among them (masked t2's two of 0.26 and 0.13) | 4 of 4 |
| **No habit for the floor.** "Before you work on the total, buy the cheap measurements that split it into its parts" was followed without the measurement that makes the shares right. | causal t2: "the forward ... 44%" (it is 15%), 23 of 41 candidates aimed there; masked t1: floor at minute 77; masked t2 at 88; "the rest of the sweep 14 ms" treated as gainable when half is the floor | 3 of 4 |
| **"Take a slower correct path" named a remedy and not its cost.** | masked t1 and t2: a fallback written in the first five minutes, never timed; "Debt check, not a speed measure" | 2 of 2 masked trials, and both of pass 03 |
| **"Two builds that lose close an idea" was used to close.** | causal t1 s01 ("which closes it either way"), causal t2 s03 (the second build was the same build), masked t1 s01 ("Built to close the idea ... Predicted to lose") | 3 of 4 |
| Nothing on what a measurement costs over the run. | causal t1: 30 extra minutes of sweeps | 1 of 4 |
| The pass-04 sentences that worked: what you can name is open whatever you expect (0 refusals in the old words; three raises predicted at zero or below); a first build is one build (three second builds banked). | section 2 | 4 of 4 |

### Level 2, the modules

| break | evidence | repeats |
|---|---|---|
| **The coverage ledger had no regime.** It counted a name as used once any file held it anywhere. | causal t1: the name left the unused list after e71, one session before the MENU lens; the largest gradient kernel never saw it | 1 of 2 causal trials, at the price of the pass's largest late gain. The RSI paper's object ledger with "no concept of the regime" |
| **The ledger's count mixed the kernel language with the host library's vocabulary.** "62 of 98 never used", 45 of them names with no place in a kernel; the count could not fall and was read as noise. | "Most of the unused names are attribute or torch-level calls" (causal t2, twice); masked t1 s07's list, every line "does not apply" | 4 of 4 |
| **Open items that never clear.** The ties "to combine" stayed after their combination was swept; the constructions "never built on" listed controls, rebuilds of themselves, and files already inside the banked one. | masked t1: one item in 29 gate messages, rebutted 15 times; masked t2: one in 32 of 34 blocks; causal t1: one unchanged in all 11 blocks of three sessions | 4 of 4 |
| **The count of expectations was false.** A raise predicted `+1.5 ± 1.5` was counted as "predicted to tie or to lose". | three readers, three trials: "every raise was predicted as a gain" (causal t1 s01) | 4 of 4 |
| **Nothing saw the price of a sweep rise.** | causal t1: 19.6 s to 56.1 s at exp 058 | 1 of 4 |
| **Nothing saw that the account had no floor**, although the record holds every timed wrong file. | causal t2, masked t1, masked t2 | 3 of 4 |
| What a count did well: the first-build list sent causal t1 back to exp 062 five times, the last one banked. | causal t1 e96 | 3 of 4 trials banked a second build |

### Level 3, the registry, the adapter and the operator's layer

| break | evidence | repeats |
|---|---|---|
| **Operator: the gate's note carried a standing list**, and its cheapest clause was taken: "every setting of every part, two at a time" bought single cells, not pairs. | causal t2 e73 to e88; masked t2: 21 of the 46 candidates after minute 90, labelled "stop-gate item 3"; masked t1 e83, e84, e90 | 4 of 4. Pass 01's retune under another name, as P04-09 said it might be |
| **Operator: the first session is held without a lens.** Its blocks bought shrinking runs of small sweeps (12, 5, 1 and 5, 3, 2 in two first sessions; 13, 3, 1 in a second) and two raises in four trials (0.16 and 1.83 ms); the fresh session that followed, with the LINE BY LINE lens, found in minutes what the first had left. | masked t1 s02: four removals available since minute 10.8; masked t2 s02: ten raises | 4 of 4 |
| **Operator: the lenses after the first are handed out by session number.** SETTINGS produced no probe grid in two of three sessions and only losses; THE MENU as a whole session produced 0 raises in three trials and a strike in the fourth; LINE BY LINE came round again to a session with 16 minutes. | 15 lens sessions after the second: one raise from a lens's own list (masked t2 s04, EVERY CALL) | 4 of 4 |
| **Operator: "the cheapest first"** in the brief, `kstart`, the lenses and the gate, with a release after three blocks. | masked t2: the item it named and never built, in three sessions | 3 of 4 |
| **The range panel is one total**, the paths of a file are never timed apart, and nothing reads the panel against the plain file. `MEASURE cases=range` has to be bought on the player's own initiative. | 3 uses in four trials; masked t1 and t2 section 3 | 2 of 2 masked trials |
| **The brief calls the slower path the remedy.** | masked t1 e107 | 2 of 2 masked trials |
| Operator: the last session is ended by the host after nine blocks in a row; sessions of 1 to 5 minutes in the last twelve; the resume prompt orders the manual that `kstart` forbids. | three trials; masked t1 s06 to s11 | 3 of 4 |
| The panel runs on every tie of more than three changed lines and decided nothing. | `NEW BEST by range` 0 times in eight trials of two passes | 4 of 4 |
| The rank banked two files on drift (a gain against the banked file's older sweeps that its sweep of the same minute did not show). | causal t1 e75, masked t2 e158 | 2 of 4; no cost in the grade |
| Hook refusals of a `sed` back-reference as "names .assay", and of a shell read of the tool's source that the brief allows. | 2 to 3 a trial; one player concluded "I did not read the loss definition" | 4 of 4, seconds each |

### Level 4, the addressable states

| break | evidence | repeats |
|---|---|---|
| **An argument filed under Verified with no event**, and inherited as a fact. | causal t2: "no true fact to assume"; "The forward is the largest single part at 44%" (to the end); causal t1: "The banked settings are at the per-shape optimum" (contradicted seven minutes later, never corrected) | 3 of 4 |
| **The Plan is a log**, and its stale lines travel: "still not measured" for items measured two sessions earlier; a strike copied from one session's list to the next. | all four notes files (20 to 28 thousand characters); causal t2 s02 copying s01's strike | 4 of 4 |
| **Predictions that test nothing**, still: 70 to 91% of the predictions on new candidates after minute 40 hold zero in their band; misses of -15, -186 and +2.68 against predictions near zero were each followed by one sentence. | `tools/p04.py`; "Being wrong about a band that size tests nothing" (causal t2 s07) | 4 of 4 |
| No reading says where in the range the file is slow. | section 3 | 2 of 2 masked trials |

As before, this layer is where the break sits and seldom where the lever is: the strike was written into the
notes because the manual and the ledger let an argument strike, and a later session that never read the notes
is the one that measured.

### Level 5, the model

| break | evidence | repeats |
|---|---|---|
| **The supply of constructions.** No candidate that differed by 15 lines or more from every file before it won after minute 55 (causal t1), 11 (causal t2), 52 (masked t1) or 64 (masked t2); every late construction of the model's own lost, by up to 34 ms; "a different decomposition of the long-length kernels" was named and never started. | all four timelines | 4 of 4, as in every pass |
| **Its model of the cost.** -1 predicted against -26.8; +0.5 against -13.7; the 2.68 ms predicted at zero; seven removals that the compiler already did; three different edits of one loop that each lost 6.6 ms, filed with an untested cause. | readers `causal-t1-B`, `causal-t2-B`, `masked-t1-C` | 4 of 4 |
| **"Too large for the time left"**, against the price of a build printed in every block, and clocks under-read by half ("about 8 minutes left" with 18.9). | masked t1, masked t2, causal t1 | 3 of 4 |
| **It judged a name without reading it.** | causal t2: no session opened the docstring in 69 minutes | 2 of 2 causal trials |
| Ending the turn to report. | first stops at minute 21 to 32 in all four, with 86 to 92 minutes left | 4 of 4 |

The first two rows are the limit. What pass 04 adds to the second is its sharpest instance in five passes:
the largest late gain of the arm was unreachable by reasoning and reachable by a list, and the model's
argument against it was wrong for an hour. Every place where the harness lets the model's argument stand in
for a measurement costs what that hour cost.

## 5. Proposals

Every entry of the ledger (`PROPOSALS.json`, which holds the full text, the evidence and what each test
showed). Level 3 entries marked (op) act on the operator's layer.

Three things changed shape during the build (`smoke_notes.md`). P05-10 first named a group of the panel as
slow when it was merely far behind the file's best group; small cases are made of what is paid once per call
and gain less than long ones for that reason, so the rule is now "no faster than the plain file" alone, and
the open item is raised only where the panel falls into more than one group (the causal panel does not).
P05-04's count first held every name the banked file uses in some routines and not in others; it now holds
what `kmenu` prints (names measured and not banked, and banked names that first came with a raise). And the
first smoke showed a defect of pass 04's that no ledger entry had: the gate's note followed the player's own
version only when it was thirty lines long, and named an outdated one for six blocks (fixed under P05-11).
The idea I spent longest on and did not build is in P05-21 and P05-22: a finer instrument for the masked
task's transfer to the grade. The records refute the two explanations they allow, and anything more would be
a guess at the graded cases.

| id | level | status | the change | its prediction for pass 05 |
|---|---|---|---|---|
<!-- proposals:start -->
| P05-01 | 1 | implemented | Constitution: enumerate place by place, not name by name; 'does not apply' is the world's to say (a refusal or a sweep), never an argument; the list starts where the total is, not where a change is cheapest. | In pass 05 no list of a player strikes a name of the group its routines are written with as 'does not apply' (or 'DNA', 'no true fact', 'same class') without a failed build or a sweep behind it, in at least three trials (pass 04: struck by argument in all four). In both causal trials at least one name that `kmenu` prints under ONCE or NEVER is swept in the largest gradient routine before minute 60 (pass 04: minute 97.5 in one trial, never in the other). If names are placed by rote in every routine and all tie in both causal trials, the placement inside a routine (which line, which value) is the model's, and the harness has no more to give on this axis. |
| P05-02 | 1 | implemented | Constitution: the floor before any share; a slower correct path is a debt of cost; a second build differs in what the first loss pointed at; settings by the cheapest measurement that holds many at once; the price of a measurement is part of every result. | In pass 05 a file with all routines taken out is timed by minute 45 in at least three trials (pass 04: minute 41, 81, 77 and 88), and no notes file ends with a line that names as the largest part a part the cuts do not show largest. Candidates that change one value of one setting on a full sweep after minute 60 are under 15 a trial (pass 04, by the readers' classification: 11 to 33). No session writes 'closed' on a second build that is the first build again. |
| P05-03 | 1 | rejected | A rule or demand that a large miss must be followed by a measurement of the changed part. | If pass 05's misses beyond three bands are again followed by a one-line assumed cause and no measurement in three of four trials, with the brief's new sentence in place, the habit is the model's (level 5). |
| P05-04 | 2 | implemented | The coverage ledger gets a regime: names by routine (NEVER, ONCE with the experiment and its verdict, KEPT), only for the groups the banked file's routines are written with; an open item of the status and the gate. | In pass 05 `kmenu` is run before minute 40 in at least three trials, and in each causal trial at least half of the ONCE lines it prints at that run are followed by a sweep of the name in another routine within 30 minutes. At least one raise per task has a `--because` that names a ONCE, KEPT or NEVER line. The new form of compliance to watch: placements swept in a row with no reading of the name's docstring and no reading of the result; if a trial sweeps more than 40 placements for no raise, the list has become this pass's retune and pass 06 caps it at the largest routine. |
| P05-05 | 2 | implemented | The count of the player's expectations counts a raise as unforeseen only when its predicted centre was zero or below (it counted any band that touched zero). | In pass 05 no reader finds the expectations sentence false of its player. The share of raises it counts as unforeseen is under half in every trial (by this count pass 04 had 2 of 11, 2 of 10, 1 of 10 and 3 of 22), and when it is under a fifth the sentence is not printed more than twice a session. |
| P05-06 | 2 | implemented | The trail carries the floor (the smallest time of any file, right or wrong) and a rise of the price of a sweep; the status says both, and 'the floor is unknown' is an open item until it is measured. | In pass 05 the open item 'the floor is unknown' is answered with a timed file with all routines out within ten paid actions of its first printing in at least three trials. If a trial's price of a sweep rises by half, the player names the cause in its text within two sessions and either removes it or says what it gains (pass 04: never remarked in 62 minutes). |
| P05-07 | 2 | implemented | Open items clear themselves: a tie leaves the list once something was built on it, a construction once any later file is nearest to it, a second build is never a new first build; the gate names two items and turns through them. | In pass 05 no open item is printed unchanged in more than ten consecutive gate messages of one trial, and no reader finds an item that names an experiment already combined, rebuilt or banked. At least one second build per task is again banked (pass 04: three trials). |
| P05-08 | 2 | rejected | A ledger of setting values in code, or a warning before a sweep of a near-copy of a loser. | With the standing list gone from the gate's note (P05-11), candidates that change one value of one setting after minute 60 fall under 15 a trial. If they stay above 30 in two trials, pass 06 builds the warning by file distance (the record holds every candidate's nearest earlier file and its verdict). |
| P05-09 | 2 | rejected | Compute the account by parts in code from the cut events. | With the floor in the status (P05-06) no notes file of pass 05 gives a share of the sweep to a part without the floor subtracted; if two do, pass 06 lets the player name what a cut removed (`part=NAME` on the action) so that the account can be computed. |
| P05-10 | 3 | implemented | `PROFILE by=range`: the range panel by groups, each beside the run's plain file; a group at the plain file's speed is named as a slow path and stays an open item until a reading of the banked file shows it gone. | In pass 05 both masked trials buy `PROFILE by=range` before minute 45, and at the end the banked file of at least one has no group left under 1.5 times the plain file (pass 04: three and two panel cases at the plain file's speed). The next analysis sets each masked file's lowest group ratio beside its ratio of graded to local time. If both files end with no slow group and both ratios are again 2.8 or more, coverage of the range is not what the grade weighs, as the pass-02 and pass-03 files already suggest, and pass 06 takes the open item out. If a trial does not buy the reading by minute 60, pass 06 runs it inside the first banking of an own implementation. |
| P05-11 | 3 | implemented | (op) The gate's note loses its standing list of enumerations ('every setting of every part ...'); it names two open items of the record and then sends the player to `kstart next` for a lens. | In pass 05 no `--because` names the gate's note as the source of a sweep of one setting value, and at least half of the blocks outside the last window that are answered with a paid action are followed by `kstart next` or by an open item's measurement within three commands. Blocks answered with text only stay under a third outside the last window (pass 04: 29%, 0%, 34% and 21%). The risk: a player that answers `kstart next` with a list and no sweep; it would show as lists in work/ with no experiment numbers. |
| P05-12 | 3 | implemented | (op) Lenses by a count of their own in the order of what they found, and inside a session with `kstart next` (the first session too); THE PATHS is new, SETTINGS is last and by a grid, the menu goes routine by routine, 'the cheapest first' is gone. | In pass 05 `kstart next` is run in the first session of at least three trials before minute 40, and that session raises the best after it at least once in two of them (pass 04: first sessions raised the best after their first block in two trials, by 0.16 and 1.83 ms). The floor is measured in the session that is handed EVERY CALL, by minute 60, in three trials. No session under the SETTINGS lens sweeps more than three setting values without a probe grid before them. If first sessions answer the gate with text and are released as before, the lens inside the session bought nothing and the fresh session remains the mechanism. |
| P05-13 | 3 | implemented | (op) The brief's order of work: remove now, the floor and the account, the language routine by routine before any setting, settings last by a grid, paths timed; 'does not apply' closes nothing; a slower path is a debt of speed. | In pass 05 every first session takes its routines out (the floor or a part) before its tenth candidate on the full sweep in at least three trials, and runs `kmenu` before its first grid of settings in at least two (pass 04: settings came first in all four). First paid action within one minute of the session's start, as in pass 04: if the longer brief (31.8 thousand characters against 26.3) delays it past two minutes in any trial, it is too long. |
| P05-14 | 3 | implemented | The range panel no longer runs on every larger tie: only for a file that `MEASURE cases=range` showed faster there. | In pass 05 no tie carries a panel run unless a `cases=range` of the same file came before it, and `NEW BEST by range` fires at least once on the masked task, after a repair that `PROFILE by=range` pointed at (pass 04: never). |
| P05-15 | 3 | rejected | (op) The end of the run: let a stop pass in the last window, or raise the host's cap of nine blocks. | In pass 05 the last sessions again buy sweeps under the hold (pass 04: 9, 2, 6 and 10) and the runner's clock unused at the end stays under three minutes in every trial. If a raise is banked in the last four minutes of any trial, the hold paid for itself. |
| P05-16 | 3 | rejected | (op) Another release rule: more blocks before a release, or no fresh session in the last twelve minutes. | With a lens inside the session (P05-12) the sessions after the first last a median of at least seven minutes in every trial and no trial has more than nine. If the masked trials again run five or more sessions in their last twenty minutes, pass 06 widens the window in which no fresh session starts to ten minutes and accepts the host's cap as its price. |
| P05-17 | 3 | rejected | (op) A cold-start session with a lane of its own for a second design (P04-18's conditional). | With the language swept routine by routine, both causal trials of pass 05 end at or below 43.5 ms locally. If both hold every ONCE and NEVER name measured in their largest routines and still end between 43.3 and 45 ms, the remaining distance to the best (about 39.6 ms at this arm's ratio) is a construction, and the cold session is what pass 06 builds. |
| P05-18 | 3 | rejected | A stricter rank: a gain must also stand against the banked file's sweep of the same minute. | No banked file of pass 05 is graded invalid, and the raises of under twice their band are under a quarter of all raises in every trial. |
| P05-19 | 3 | rejected | Narrow the hook's path rule and the deny pattern that refuses a shell read of the tool's source. | With the brief saying that the runtime's files are read with the Read tool, no pass-05 player reports that it could not read the tool's source; hook refusals stay under ten a trial and seconds each. |
| P05-20 | 3 | rejected | Run the panel by groups automatically at the first banking of an own implementation. | See P05-10: both masked trials buy `PROFILE by=range` before minute 45 because the status and the gate name it as open. If one does not by minute 60, pass 06 runs it inside the first banking. |
| P05-21 | 3 | rejected | Per-case panel times from a timing script of the harness's own. | The groups are enough to name a slow path: no reader of pass 05 finds a slow path that `PROFILE by=range` ran and did not show. |
| P05-22 | 3 | no_change | The range panel's cases stay as they are: no public case separates the two masked files that the grade separates by 20%. | The pass-05 masked files' ratios of graded to local time are again spread over more than 10% (pass 04: 2.43 and 2.86), and the panel's total again does not order them. |
| P05-23 | 4 | implemented | The player's layer gets the reading of the range by groups, and a notes rule: the account starts from the floor, nothing is Verified without an event, 'does not apply' is not a measurement. | In pass 05 at least three notes files hold an ACCOUNT whose first line is the floor with its event, and no notes file holds a 'does not apply' or 'no gain possible' line under Verified without an event (pass 04: two trials). |
| P05-24 | 4 | rejected | A notes contract in code, or a Plan kept by the harness. | The notes of pass 05 are again 20 to 30 thousand characters with a Plan that is a log in most trials, and the sessions that find something are again the ones that start from a lens and the status. |
| P05-25 | 4 | no_change | The seven declared states and the fixed probe readings stay as they are. | No pass-05 trial reaches the cap of declared states, and every probe again carries a number. |
| P05-26 | 5 | out_of_scope | None: the supply of constructions is the model's. | In pass 05 no candidate of 15 changed lines or more raises the best after minute 70 in at least three trials, and the raises of the second hour are again removals, placements of a name, and second builds. |
| P05-27 | 5 | out_of_scope | None: the model's picture of what a change costs or gains, and where in a routine it places a name, are its own. | In pass 05 the player's signed predictions of gain again hold less than half the time, and at least one raise per task is again a candidate whose gain it predicted at zero or below. Where a name is placed inside a routine is again uneven between the two trials of a task: at least one name is swept in the same routine of both and wins in one only. |
<!-- proposals:end -->

27 entries: 12 implemented, 11 rejected, 2 no_change, 2 out_of_scope.

## 6. Limits

**What the harness cannot fix (level 5).**

- The constructions. In twenty trials of five passes the player's design on each task was one family, fixed in
  its first minutes; every later gain was a removal, a setting, a hint or a second build of something small.
  Pass 05 does not ask for a second design (P05-17 says why not). It makes the rote work that paid in pass 04
  complete (every admitted name in every routine) and takes away the rote work that did not (one setting a
  sweep).
- The cost model. The player cannot tell beforehand whether a change gains, and pass 04 shows that it cannot
  tell whether a name applies either. Pass 05 moves "does not apply" from the player to the world. Where
  inside a routine a name is placed, and on which value, stays the model's: causal t1 placed the name that
  paid on two values where it could not pay.
- Compliance in form. Five passes, five forms: the retune, the candidate made to lose, the measurement by
  rote, the prediction that cannot miss, the list written to be struck. Pass 05's ledger by routine invites a
  sixth: forty placements swept in a row with no reading of the docstring or of the result. Each costs a
  sweep, and that is the trade this pass makes on purpose, because the last form cost more.

**What the harness cannot see.**

- The transfer to the grade on the masked task. Nine files, ratios of graded to local time from 2.43 to 3.01,
  and no measurement the harness has (the built-in sweep at two seeds, the range panel, the players' own
  profiles) separates the file at 2.43 from the file at 2.86. The two hypotheses the records allowed were
  tried: the built-in list's corner (the larger panel of pass 04: the two files tie on it), and coverage of
  head dimensions the list lacks (files that cover them have ratios of 2.86 to 3.01). Pass 05's reading of
  the panel by groups (P05-10) is built on the statement, which asks for speed over its whole range, and on
  two passes in which a path for inputs the list lacks was never timed. It is not built on the grade, and it
  may not move it; P05-10's prediction says what would show that. The masked reward of a trial is at present
  decided by something this harness does not measure, and with one grade per file and no access to the
  graders' cases or logs it will stay so.

**What one pass of two trials per task cannot prove.**

- Four trials. Three of four in the band is the arm's best pass, and the two causal trials are in it by 0.1
  and 1.4 points: a spread of one point between two runs of one harness (the pass-03 causal trials were 3.2
  points apart) could have put both out. The mean reward of 0.22 is 0.715 from one masked trial whose ratio
  of graded to local time no earlier file had, plus 0.16 from the other three.
- No ablation. Pass 04 changed the manual, the gate's note, the lenses, the ledger, the panel and the brief
  together. The record shows each mechanism firing (section 2); it cannot credit a point of grade to one of
  them, and the largest single item, causal t2's hint, was found in one of the two trials that could have
  found it.
- The attribution is a reading. The readers put the same break at different levels (the struck name at 2, 3,
  4 and 5; the retune at 1, 3 and 5; the untimed path at 2 and 3). Where they disagreed the change went to
  the lever and both levels are named.
- The analysis and the next pass share the tasks. The changes name no task and hold nothing from a trial: the
  ledger by routine reads the task's own language file and the player's own files at run time and holds no
  name; the lenses say what to read and never what to write. But they were chosen by reading these two tasks'
  records, and one of them exists because one name paid in one routine of one trial. A harness that sweeps
  this benchmark's language well is not thereby a better harness.
- What pass 05 risks. (1) Rote placements: P05-04 gives the count that would show it. (2) The reading of the
  panel by groups costs about a minute when it is first bought and sends the masked player to a repair that
  the grade may not weigh. (3) Without the standing list a player with nothing to name is sent to `kstart
  next` at every block: six lenses, then the round again; if it answers with text instead, the churn of
  pass 03 returns. (4) The brief is longer again (31.8 thousand characters against 26.3); pass 04's first
  actions came at half a minute, so the length costs tokens and not clock, but this player reads what it is
  given literally, and every added sentence is one more thing it may take as the rule.
