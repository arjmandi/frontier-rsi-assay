# Analysis of pass 03, `haiku` arm, and the build of pass 04

Player: Claude Code with `claude-haiku-5-5` at effort `medium`. Harness that ran: ASSAY 1.5.1 with the arm's
changes up to pass 03 (branch `rsi-frontier/haiku/pass-03`) and the pass-03 pack `kernel-bench`. Analyst and
builder: Claude Fable. Records read: all four graded trials in full (46 session transcripts, the journals,
receipts, notes, session ledgers, Stop-gate logs and `exp/NNN` files), by three readers per trial, each asked
for evidence by transcript line, journal event and experiment number. Their reports are in `readers/`, the
per-session digests they read in `digests/`, the brief they were given in `READER-BRIEF.md`, and the scripts
behind the counts of this file in `tools/` (`acct.py`, `holdyield.py`, `gateforms.py`, `predforms.py`,
`rivals.py`, `p03.py`, `p03b.py`, `panel.py`). The counts this analysis leans on I computed myself from
`runs.tsv`, the journals and `stop_gate.log.jsonl`. The thinking blocks of every transcript are empty, so a
belief is quoted from the player's visible text, its `--because` strings and its notes. The controls are the
four trials of 2026-11-28; no new control was run. Citations: `sNN:Ln` is line n of session NN's digest, `eN` a
journal event, `exp NNN` an experiment directory. Kernel designs are described in general words throughout.

**The finding in one paragraph.** Pass 03 is the fourth pass with flat grades: causal 84.3% of best on average
(pass 02: 86.6), masked 83.9% (82.4), no trial in the reward band. It is also the RSI paper's second analysis
once more: the fix moved the failure and gave it a new form, and this time the new form is an exit that the
harness itself wrote. Pass 03 told a player with no idea left: "do not invent one to have one: a candidate
nobody believes in is a guess. Buy the measurement that would give you one". That third form of the Stop
gate's note was shown at 125 of 165 blocks, and in all four trials the player quoted it back as the reason to
stop ("I have no named idea left that I believe in, and the gate says not to invent one"; "Building it would
be the guess the gate warns against"). The sharpest case is causal t1. A fresh session that read the task's
list of admitted names wrote down, at minute 98, a three-line change of the order in which the work is
launched; three sessions refused it in writing eight times as "low prior", through nine gate blocks; the
sweep that settled it took 57 seconds and it gave three raises in three minutes, 46.76 to 44.84 ms, the
largest gain since minute 12, with ten minutes left. The player's expectation of which change wins is near
chance (level 5, as in every pass), and pass 03 let that expectation decide what got measured. The
predictions went the same way: told that their record prices their expectations, the players predicted
`gain = 0 ± 0.3` on 85 to 100% of candidates after minute 40, which is graded as held whichever way the sweep
goes, and the gate's count "held K of N" rose while the model stayed wrong. Around that: sessions of three to
seven minutes in the second hour (10 to 12 a trial, each paying its start), no construction of 15 lines or more
after minute 83 in any trial, 26 of 32 constructions that lost or tied dropped after one untuned sweep while 4 of the 6 that
were built on led to a raise, the lens rotation handing the unproductive lenses out twice, and 4.6 to 5.5
minutes of every trial unused at the end. And on the masked task the grade again does not follow the local
time: the arm's fastest local file ever (19.67 ms) was graded below a slower file of pass 02. The built-in
masked list holds one batch and head count in all 100 cases and the larger head dimension in every case above
length 3072; both players chose settings and a path threshold by that total, and one reverted a repair for
the other corner because it "does not show".

## 1. Results

Pass 03 (ASSAY 1.5.1 + the arm's changes to pass 03 + the pass-03 pack), 2 trials a task. The grade is
`result.json`. "Local" is the banked full-sweep time the player's run measured with the task's public tool.

| task | trial | model | effort | date | graded raw | % of best | reward | valid | local banked | graded / local | used | sessions | paid actions | gate blocks | minutes held | last raise |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 112.1 ms | 85.9 | 0.000 | 1 | 44.84 ms | 2.50 | 6,923 s | 12 | 151 | 45 | 39.1 | min 110.6 |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 116.4 ms | 82.7 | 0.000 | 1 | 47.75 ms | 2.44 | 6,884 s | 12 | 172 | 40 | 41.9 | min 103.8 |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 62.41 ms | 81.8 | 0.000 | 1 | 21.78 ms | 2.87 | 6,886 s | 10 | 161 | 38 | 39.4 | min 109.0 |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 59.25 ms | 86.1 | 0.000 | 1 | 19.67 ms | 3.01 | 6,868 s | 12 | 141 | 42 | 32.0 | min 113.9 |

Earlier passes, for the trend:

| pass | task | trial | model | effort | date | graded raw | % of best | reward | valid | local banked | graded / local |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 02 | kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 114.2 ms | 84.4 | 0.000 | 1 | 46.51 ms | 2.45 |
| 02 | kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 108.5 ms | 88.8 | 0.000 | 1 | 43.82 ms | 2.48 |
| 02 | kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 69.06 ms | 73.9 | 0.000 | 1 | 24.17 ms | 2.86 |
| 02 | kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 56.10 ms | 90.9 | 0.104 | 1 | 20.80 ms | 2.70 |
| 01 | kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 109.2 ms | 88.2 | 0.000 | 1 | 44.92 ms | 2.43 |
| 01 | kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 107.6 ms | 89.5 | 0.000 | 1 | 43.89 ms | 2.45 |
| 01 | kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 63.72 ms | 80.1 | 0.000 | 1 | 22.71 ms | 2.81 |
| 01 | kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 58.64 ms | 87.0 | 0.000 | 1 | 22.12 ms | 2.65 |
| 00 | kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 118.9 ms | 81.0 | 0.000 | 1 | 48.30 ms | 2.46 |
| 00 | kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 115.5 ms | 83.4 | 0.000 | 1 | 49.64 ms | 2.33 |
| 00 | kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | n/a | n/a | 0.000 | 0 | 26.85 ms | n/a |
| 00 | kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 60.52 ms | 84.3 | 0.000 | 1 | 20.97 ms | 2.89 |

Controls (the same player on the plain task instruction, no harness):

| task | trial | model | effort | date | graded raw | % of best | reward | valid | used |
|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 122.4 ms | 78.7 | 0.000 | 1 | 566 s |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 144.5 ms | 66.7 | 0.000 | 1 | 109 s |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 92.82 ms | 55.0 | 0.000 | 1 | 463 s |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 74.70 ms | 68.3 | 0.000 | 1 | 487 s |

| % of best, mean of the trials | control (11-28) | pass 00 (11-28) | pass 01 (11-29) | pass 02 (11-29) | pass 03 (11-29/30) |
|---|---|---|---|---|---|
| kernel-causal-attention | 72.7 | 82.2 | 88.8 | 86.6 | 84.3 |
| kernel-masked-attention | 61.6 | 42.2 (84.3 on the one valid trial) | 83.5 | 82.4 | 83.9 |
| reward, mean of the four trials | 0.000 | 0.000 | 0.000 | 0.026 | 0.000 |

All rows are `claude-haiku-5-5` at effort `medium`. The reward band begins at 90% of best: 107.0 ms graded on
the causal task and 56.7 ms on the masked one. Pass 03 missed it by 4.6% and 8.1% (causal) and by 9.2% and
4.3% (masked).

What the grading signal shows, from `result.json` and the trials' own measurements and from nothing else:

- **Causal: the grade is the local time.** The ratio of graded to local time is 2.43 to 2.50 over nine of the
  arm's ten valid causal files (2.33 once, in pass 00). Causal t2's 116.4 ms is its 47.75 ms; nothing was lost
  between the pod and the graders.
- **Masked: it is not.** Seven valid files, seven ratios from 2.65 to 3.01, and pass 03 holds both the arm's
  fastest local file (19.67 ms, t2) and its highest ratio. A line through the other files puts t2 about 7 ms
  of graded time above where its local time would sit (reader `masked-t2-C`); there is no repeated grade of one
  file, so the graders' own spread is unknown, and I do not know the graded cases and have not tried to infer
  them. What the players' records hold that bears on it is the composition of the built-in list, which is
  public (`builtin_cases.json` in every run): batch 1 and 8 heads in all 100 cases, no length between 3072 and
  8191, and the larger head dimension in all 13 cases above length 3072, which are 62 to 69% of the local
  sweep. The causal list varies batch, heads, head dimension and length together. So on the masked task every
  choice made "by the sweep" is made by one corner of the range the statement supports, and section 3 shows
  both players making such choices. The pass-02 analysis promised to set each masked file's panel time beside
  its ratio: t1 3.60 ms and 2.87, t2 1.98 ms and 3.01. The pass-03 panel is ten small cases, two of which t1
  runs through the plain library call; it does not track the ratio and could not have.

## 2. Earlier predictions

Each prediction of the pass-03 ledger against the pass-03 record.

| id | prediction (short) | pass 03 | verdict |
|---|---|---|---|
| P03-01 | under a quarter of losing candidates are followed by a PROFILE of that file; one trial per task holds a part taken out or a PROBE of parts on several shapes after minute 30; no limit under Verified without an event in three of four trials; "if limits are still filed as verified in most trials, pass 04 looks at the notes contract in code" | 1 of 22 large losers profiled; parts taken out 14, 14, 8 and 4 times, 18 to 30 probes after minute 30; limits under Verified in all four notes files, each now with an event id that does not support it ("Verified bound ... at most about 1 ms" from a misread probe, causal t2; "settings ... at their local optimum", causal t1; "the tool's own work ... not reducible by my file", masked t2; "Rejected (measured)" for three ideas that later gave 3.64 ms, masked t1) | first two **confirmed**; third **refuted**; the conditional **triggered**: P04-24 says why code cannot do it |
| P03-02 | (rejected) if the lenses produce raises in half the trials, their general core moves into the manual | raises tied to the session's lens in 3 of 4 trials (below, P03-09) | **triggered**: P04-01, P04-02 |
| P03-03 | the yield line is quoted or used in two trials; under-15-line candidates above half after minute 40 on the causal task; half of the NOT YET MEASURED items bought within ten actions; "if they are bought and no later `--because` names what one showed, the list is the new ritual" | quoted or used in 0 of 4 trials (the readers searched every assistant text); 40 of 44 and 57 of 59; the tie item bought within a minute every time (37 hand re-sweeps in four trials, 9 raises of 0.10 to 0.30 ms), the probe item bought as near-identical accounts, the cut item cited by later candidates in three trials | first **refuted**; second **confirmed**, not by the line; third **confirmed**; the ritual clause **half met** (the tie and probe items were ritual, the cut was not): the list is replaced (P04-04) |
| P03-04 | no receipt contradicts the gate; the `model` line on under 15 receipts a trial; a probe of parts follows it within three actions in one trial | no contradiction; 23, 0, 12 and 0; one probe that paid (masked t1 e36 to e38, +6.93 ms) and no other reaction in 44 printings | first and third **confirmed**; second **refuted** in one trial. The line pushed predictions to bands that hold zero, which silence it: dropped (P04-04) |
| P03-05 | (rejected) if candidates predicted to lose are still above a fifth after minute 40, look at what the player is doing when it writes one | predicted to lose: 2, 1, 1 and 1 in all. Predicted to tie: 41 of 44, 59 of 59, 56 of 57 and 39 of 44 after minute 40 | not triggered as worded; the form changed (section 4, level 4) |
| P03-06 | (rejected) `novel` decides nothing but the size class of the yield line | so in the code; the yield line it fed misclassified (two one-line settings booked as "15 lines or more" in causal t2) | **confirmed**; the line is gone |
| P03-07 | minutes under a hold under 30 a trial; blocks under 45; predicted losers under a fifth after minute 40; one first session per task raises the best after its first block; probes after a session's first block above zero in every trial; risk: "if no first session raises under a hold and all four end within five minutes of their first stop, the softer note lost what the hold was good for" | 39.1, 41.9, 39.4 and 32.0 minutes; 45, 40, 38 and 42 blocks; under a fifth; both masked first sessions raised under the hold (+0.40, +3.90 ms), neither causal one did (released after 2.2 and 3.7 minutes); probes after a first block 10, 16, 3 and 8 | minutes **refuted**; blocks **confirmed** in 3 of 4; raises **half**; probes **confirmed**; the risk **occurred on the causal task** |
| P03-08 | no session starts with under four minutes; sessions with no paid action at most one a trial; cost: "if the unused tail is above four minutes in more than one trial, or sessions that start with four to ten minutes buy nothing in most cases, pass 04 holds the last session instead" | none started under 4.2 minutes; 0 sessions with no paid action; every trial finalized 277 to 332 s before its deadline (2.2 to 3.1 minutes of startable clock unused); the six sessions that started with four to ten minutes bought 2 to 5 actions each and one raise of 0.11 ms | first two **confirmed**; the conditional **triggered**: P04-10 |
| P03-09 | every later session runs `kstart` first; consecutive lists share under half; free minutes of sessions 4 and later have a median above five; half the raises after minute 40 come in a session whose list or `--because` ties them to its lens; "if lists differ and raises do not follow, that is level 5" | 42 of 42; no two consecutive lists alike in any trial; medians 3.4, 2.3, 3.8 and 1.8 minutes; about 16 of 33 raises after minute 40 tied to the session's own lens (1 of 7, 5 of 7, about 5 of 12, 5 of 7) | first, second and fourth **confirmed** (the fourth not in causal t1); third **refuted** |
| P03-10 | (rejected) later sessions released after a median of at most five blocks; "if their held minutes are still above 20 a trial, pass 04 releases a later session at its second stop" | median 3; held minutes 32 to 42 | **triggered**, and not adopted: P04-17 (the held minutes paid as well as the free ones) |
| P03-11 | (rejected) "if the lens sessions all stay inside the first design's family in every trial and none reaches the band on the causal task, pass 04 tries one cold session per trial" | both true | **triggered**, and not adopted: P04-18 |
| P03-12 | one trial per task holds a `raw_ms` bought on purpose; one later candidate cites a `cut_ms` | all four trials; cited in three (causal t2 exp 052 from the cut of exp 050, +2.02 ms two builds later) | **confirmed** |
| P03-13 | PROFILEs under 15 a trial and under 8 minutes; PROBEs at least as many as in pass 02; no group called won inside its band | 3, 6, 4 and 5 profiles, 1.6 to 3.6 minutes; 39, 39, 36 and 38 probes; none | **confirmed** |
| P03-14 | every near-band first sweep carries two sweeps in its own action; two raises of the pass come out of the second look; such an action under 50 s (tie) and 90 s (bank) | 22 second looks; 8 of them ended NEW BEST; 33 to 52 s and 46 to 76 s | **confirmed** (the near-band tie is 52 s, not under 50) |
| P03-15 | no masked file is banked that fails off the list's head dimensions; a repair off the list is banked in the action in which it ties; the next analysis sets panel time beside the ratio | two files refused by the panel at first banking (masked t2 e4, e5: real defects, repaired); `NEW BEST by range` fired 0 times in four trials; a per-width repair tied and was reverted (masked t2 exp 060), the panel was not run on it (a change of a few lines); panel and ratio in section 1 | first **confirmed**; second **refuted**; third done |
| P03-16 | CHECKs under 30 a trial; half the notes hold an account by parts with event ids; after a raise of 15 lines or more a candidate of at most 3 lines follows within ten actions in most cases | 7, 7, 17 and 4; all four (stacked, and the remainder wrong or missing in three); 21 of 24 | **confirmed** |
| P03-17 | (rejected) if players still never look inside the long group, add a split of the top group | 16 of the pass's 18 profiles are `by=length`, and settings were tuned on the largest shape | **triggered**; answered differently: P04-14, P04-20 |
| P03-18 | (rejected) if a file is faster on a list of the player's own, tied on the sweep, and cannot be banked, add the parameter | the tool gives one total per list, so no player could show it; the repair of masked t2 exp 060 is the case in kind | **triggered in kind**: P04-14 (`cases=range`) |
| P03-19 | (rejected) confirmations again under a sixth of the tool time in three of four trials | NEW BEST actions are 24 to 35% of the tool time; their confirmation part about 16 to 23% | **refuted**; still not adopted: P04-19 |
| P03-20 | no notes file passes 60,000 characters; two of four under 30,000 | 38.4, 39.0, 33.7 and 42.2 thousand | first **confirmed**; second **refuted** |
| P03-21 | a quarter of PROBE predictions name a number; `kstart`'s NOTES line in under half of later sessions by the second hour; "if probes are still predicted with `passed = True` alone in every trial, pass 04 declares one probe reading for the player" | 10 of 39, 12 of 39, 13 of 36 and 9 of 38, all before ASSAY's cap of 16 declared states was reached (minute 26 to 55), none after; the NOTES line printed in nearly every later session with no reaction | first **confirmed** until the cap; second **refuted**; the conditional answered by P04-15 and P04-23 |
| P03-22 | (rejected) see P03-21 | as above | P04-24 |
| P03-23 | no mis-reference and no ungradable prediction apart from `gain` on an action that has none | 1, 2, 1 and 1 mis-references | **confirmed** |
| P03-24 | one trial per task improves on the task's best grade so far; two of four reach the band; "if the lists differ, the parts are measured, and the causal trials again end at 43.5 to 45 ms locally, that is this model's design" | causal 112.1 and 116.4 against 107.6 ms; masked 62.41 and 59.25 against 56.10 ms; none in the band; causal 44.84 and 47.75 ms locally | first two **refuted**; the condition **met in one trial** and worse in the other |
| P03-25 | a stop before minute 30 in three trials; signed gain predictions hold under a third of the time; a new form of compliance: a measurement bought to clear a line and not used, at the price of seconds | first stops at 18.2, 18.9, 36.5 and 27.7 minutes; 5 of 15, 2 of 2, 4 of 12 and 2 of 6; re-sweeps "as the gate asks", cuts "the gate asks for", four near-identical accounts | **confirmed**. Not predicted: the prediction that cannot miss, and the note quoted as a licence |

## 3. Per trial

Minutes are since launch. A plain full sweep costs 17 to 26 s, a NEW BEST action 46 to 76 s, a tie that was
looked at twice 33 to 52 s. "Free" minutes of a session are those before its first Stop-gate block; "held" the
rest (`tools/holdyield.py`).

### kernel-causal-attention t1 (graded 112.1 ms, 85.9%; local 44.84 ms; 12 sessions, 151 paid actions)

- **What went right.** An implementation of the player's own swept at minute 4.9 and banked at 7.9; two
  removals of waste found by reading its own code, each swept within a minute (+2.84 and +5.59 ms by minute
  11.7). s02's five parts taken out (minutes 22 to 27) gave an account that three later candidates cite. s03
  caught a probe's control row contradicting its notes and reopened settings that s01 had closed (+2.29 ms).
- **Break 1, minute 98 to 107: a named change closed by expectation.** The lens of s09 (the menu) made a list of
  six unused names; item 4 was the order in which the work is launched. "Low prior; open in Plan" (s09:L64);
  "Neither has a mechanism I can point to" (s09:L90); "doesn't hold up on reading the code" (s09:L111); "I
  rate it low" (s10:L85); "A sweep would not tell me much more" (s11:L67); "Building it would be the guess the
  gate warns against" (s11:L71). At the ninth block after the naming s11 built it: `--because` "Plan item,
  never measured ... Expect a tie" (e142). +0.63, then the same change in the two other routines, +0.43 and
  +0.86: 46.76 to 44.84 ms in 3.3 minutes, and the range panel fell 9.4%. The same lens at minute 30 (s03) had
  read the same list of names and left that one out.
- **Break 2: the clock ran out on a file that was still rising.** After e144 the same change in the fourth
  routine came out +0.15, +0.11 and +0.12 against bands of 0.19 to 0.13 in three sweeps and was never banked;
  the settings on the new base were retested at three points and nowhere else; the last session got the
  short-session instruction and spent 1.1 of its 3 minutes re-sweeping a part the player sized at "under 0.1
  ms"; 2.2 minutes of startable clock were unused.
- **Break 3, minute 12 to 41: settings closed on probes of an older file.** s01 wrote "The tile and stage knobs
  are at a local optimum" at minute 18 on probes taken before two changes of structure, and stopped; s02 struck
  the whole family from its list and raised nothing in 9.5 minutes; s03 found +2.29 ms there by accident.
- **Break 4, minute 49 to 85: one raise in 36 minutes.** 17 sweeps, 14 ties. Positive ties were re-swept one
  at a time (4 re-sweeps, 0 raises) and written "Closed"; the first time anyone combined two (s08, minute
  90.5) the combination was banked at once, and on that base an idea s06 had struck became +0.41 ms. Of the
  20 probes of these sessions none led to a raise and 15 predicted only `passed` ("The state cap of 16 was
  already full").
- **Cost.** 4.6% short of the band. Break 1 alone is 1.92 ms (4.1%) that arrived at minute 108 and could have
  arrived at minute 31; what would have followed it in 77 minutes the record cannot say.

### kernel-causal-attention t2 (graded 116.4 ms, 82.7%; local 47.75 ms; 12 sessions, 172 paid actions)

- **What went right.** s02, under the line-by-line lens, raised the best eight times in 33 minutes (57.89 to
  49.94 ms): four raises straight from its list, one from a part taken out (17.2 ms for one routine, a
  third of the sweep) that led to a rewrite, one from a 0.78 ms cut that led to a fusion. s03 (the menu)
  supplied three raises; s05's two-factor grid of settings found +0.74 in 3.2 minutes.
- **Break 1, minute 4 to 23: a slow first draft read as a settings problem.** The own implementation was
  swept at minute 3.9, the earliest of the arm, and lost by 22 ms: its loop used a costlier form of one
  operation, masks on every load and one tile size for both head dimensions, where the first drafts of the
  arm's five other causal trials did not (reader `causal-t2-A`). The session answered with 21 probes and 20
  scripts of settings on one shape, and never read the loop. Its draft reached parity with the library call
  at minute 8 (a TIE, which banks nothing), so the only thing it could bank was a hybrid: its own routines for
  one head dimension, the library for the other, 74% of the sweep. It filed that as "Assumed limit of this
  kernel design", wrote "Nothing high-value is left", and stopped at 18.9 with 99 minutes left. The gate's
  third form asked for measurements; the player bought two cuts by rote ("The gate asks for a part-removal
  measurement") and was released. s02's lens list fixed in its first three minutes what s01 had not looked at.
  The trial reached 50 ms at minute 50.5; the arm's other causal trials were there by minute 9 to 16.
- **Break 2, minute 55 to 115: one setting at a time, and no construction.** "The warps and tile size
  interact" was written at minute 5.8; the pairing that won was first tried at minute 82. After e125 (minute
  83.6) 47 actions bought +0.2 ms: 19 of 22 sweeps ties, 8 hand re-sweeps (40% of the tool time). No candidate
  of 15 lines or more was swept after minute 54.8; four sessions named "a structural change" to the largest
  routine and none designed one.
- **Break 3: two bounds filed as verified.** A probe at four lengths was read as scaling with the square of
  the length when its own ratios were 2.3 to 2.6 per doubling, and filed "Verified bound ... 2% of the sweep";
  it kept the short-length idea unbuilt in every later session. "Harness floor 16.9 ms (Verified)" came from a
  stand-in that does work of its own; the player had expected "about 6 ms" in prose, with no graded number
  (the state cap), and nobody opened the difference. It was bought again, identically, in s10.
- **Break 4: the exit.** Five of the last six sessions stopped with the gate's sentence: "I'm not building a
  candidate just to have one, because the gate's own rule is that a guess costs as much as an idea" (s10).
  s08 was 80 seconds and one paid action. At 3.0 minutes left s12 said a one-setting edit "would take longer
  than the remaining clock"; a sweep cost 19 s.
- **Cost.** 8.1% short of the band, the arm's weakest causal grade since pass 00, and all of it local: the
  final file is the design family of the arm's 44 ms files with the first half hour missing.

### kernel-masked-attention t1 (graded 62.41 ms, 81.8%; local 21.78 ms; 10 sessions, 161 paid actions)

- **What went right.** s01 took the file from 136.68 to 26.55 ms in 44.5 minutes: own design banked at
  minute 3.9, five raises between 18.2 and 29.3 each following a probe that timed one part alone. Under the
  hold, s02 and s04 found two chains of raises through parts taken out (+1.32 and +1.68 ms), and five of the
  seven raises of s02 to s04 came in answer to a block.
- **Break 1: verdicts on one build, filed under Verified.** s01 wrote "Rejected (measured)" for three ideas.
  All three were reversed later, and the reversals are 3.64 of the 4.77 ms found after s01: a pipelining
  setting rejected on one tie at one value on the 64 ms file (+1.32 at e79/e81, found when a build overflowed
  and the player ran a control "to split the two causes"); mask work inside the loops, rejected on builds that
  changed three things (+1.70 at e114 to e119, found when a part taken out to fail its check passed it: "The
  mask ... is redundant for block masks"); a layout routine rejected on one serial build (+0.62 at e147/e153).
  The mask was known as "the largest removable cost in the probes" from the first session and stayed in the
  loops until minute 82: the statement's promise about the masks makes that work unnecessary, and no lens asked
  which lines guard against inputs the statement excludes.
- **Break 2: 37% of the sweep unaccounted.** The cuts gave 15.33 of 24.38 ms for the three routines; the
  other 9.05 ms was never split, and the account lens's last clause sent six candidates at the routines (0
  raises, one at -15.14 ms). All three later raises of the run (0.92 ms) came out of that remainder, by
  removing work done once per call.
- **Break 3: the sample.** One global setting behaves like a fit to the list's dominant corner: the player's
  own pair of probes (e86, e87) shows the largest routine 13% slower under it at the longest length with the
  smaller head dimension, where the list has no case; the note says only "see exp/087/probe.out". The file
  sends every head dimension outside four values to the plain library call (about six times slower), written
  at minute 13.9 and never timed; two of the panel's ten cases ran that path at every banking and nobody
  opened the panel's list. The range lens (s07) lasted 1.5 minutes: its own gap list says the head dimension
  is covered at two values only, and its twelve cases add none.
- **Break 4: the end.** All six sessions after minute 88 ended on "too large for the time left", with 23 down
  to 3.5 minutes remaining; the short-session instruction ("one edit of a few lines ... that `ktried` does not
  show") produced six settings sweeps, five of them losses of 0.9 to 371 ms that an earlier grid already held.
- **Cost.** 9.2% short of the band.

### kernel-masked-attention t2 (graded 59.25 ms, 86.1%; local 19.67 ms; 12 sessions, 141 paid actions)

- **What went right.** A block-sparse design written in 1.5 minutes and banked at 7.2 (33.32 ms against 136.56
  for the library call), repaired from the panel's logs after two refusals that caught real range defects. The
  first hold worked as in pass 02: after the first stop at 27.7 ("every idea I still had was either measured
  as a tie or loss, or predicted to lose"), every millisecond to 22.24 followed a block. s02's lens list gave
  a raise three minutes in and two more. s03 (the menu): "Before writing this off I'll measure [it] on the
  full sweep, since the sweep is cheap", +0.72.
- **Break 1: decisions on a list that confounds its axes.** Four setting raises (3.61 ms, 26% of the gain
  after the first implementation) were chosen by the built-in total. One of them (e41, +2.70 ms) was banked
  while the panel went the other way, and the player's own probes (e52, e59, e105) say the other head
  dimension wants a different value at the longest length ("about 8 percent"). The repair, a choice by
  width, came out "TIE 20.98 vs 20.94" and was reverted: "does not show". It could not show: the list has no
  such case, and the panel, which has, was not run on a tie of a few lines. e101 repeated the error with a
  count ("about six D64 list-path cases"; there are none). The threshold between the file's two paths was
  fitted to one group of built-in lengths and never revisited. The player's three timed lists of its own each
  gave one total, never per shape and never beside another file. The hook had refused its one attempt to
  tabulate the built-in list.
- **Break 2: a misread probe, 26 minutes.** At minute 8.9 a probe showed one routine's launch setting 17%
  faster on the largest shape; the player changed another routine's setting, filed this one as "probe ties",
  closed it at 26.3 on a probe at a shape the list does not hold, and swept it only at 34.6, after the fifth
  block: +2.71 ms.
- **Break 3, minute 64 to 114.** 20 of the last 21 blocks carried the third form; three sessions quoted it as
  the reason to stop. After e114 the player predicted "gain = 0" for 11 of 13 candidates. The last raise
  (e141, +0.11 against a band of 0.085) is the third sweep of a file stacking three changes that each tied; one
  of its sweeps is called "a spread outlier" in the notes, and without it the gain is under the band.
- **Cost.** 4.3% short of the band with the arm's fastest local file. Whether break 1 is what the grade
  shows cannot be known from here; it is what the record shows.

### Against the controls

The controls stopped by their own judgment after 2 to 9 minutes (55 to 79% of best). **Where the harness
helped:** the clock and the banked best (65 raises, 0 invalid, 2 defective files refused by the panel); the
first hold of a first session on the masked task; the part taken out (the instrument behind the two largest
chains of late raises in masked t1 and behind causal t2's rewrite); the second look at a near-band sweep (8
raises); the fresh session with a lens, above all line by line (11 raises) and the menu (5, and the idea behind
3 more). **Where it cost:** the third form of the gate's note (the licence); the release of every later session
after three blocks, which made 12 sessions a trial and five-minute sessions in the second hour; the lens
rotation (the range: 4 sessions and no raise; the account: 8 sessions and one chain of raises, found when a part taken out happened to pass its check); the automatic re-sweep of every
positive tie (37 hand re-sweeps); confirmations (16 to 23% of the tool time); the cap of 16 declared states,
which ended numeric predictions of probes between minute 26 and 55; the last five minutes. **Where it made
no difference:** the supply of constructions, as before.

## 4. Breaks by level

As in the earlier passes, entries on the operator's layer (the prompts, the session policy, the Stop gate),
which the RSI paper calls layer 0 and the ledger has no number for, are recorded under level 3 and say so.

### Level 1, the constitution

| break | evidence | repeats |
|---|---|---|
| **The manual defined an idea by belief.** "An idea is a change you can name with the reason it should gain ... not a candidate made up to have a candidate: that is a guess" (pass 03). A change the player could name and did not believe in was, by that sentence, not an idea, and was left unmeasured. | causal t1 minutes 98 to 107; "I'm stopping rather than inventing one" (causal t1 s03); "ideas nobody believes in" (causal t2); 20 written refusals that cite belief or guessing in four trials | 4 of 4 |
| **No habit for the order of work: remove, then tune.** A slow draft was answered with grids of settings; work the statement makes unnecessary stayed in the hot loops for an hour. | causal t2 minutes 4 to 23 (21 probes, the loop never read); masked t1 (mask work, minute 20 to 82); causal t1's own best minutes were two removals | 3 of 4 |
| **One build closes an idea; a first build is compared with a tuned file.** | of 32 constructions of 15 lines or more that lost or tied, 26 had no later candidate built on them, some after losing by 0.3 to 0.6 ms; of the 6 that had, 4 led to a raise (`tools/rivals.py`); masked t1's three reversals | 4 of 4 |
| **Small gains measured one at a time.** Ties on the gaining side were re-swept singly or closed; combined, they passed. | causal t1 e94, e120 and e123 (each a combination); 76 positive ties in four trials | 4 of 4 |
| **The sample taken for the range.** | masked t1 and t2, section 3 | 2 of 2 masked trials |
| The pass-03 sentences that did work: a part priced by taking it out; a loss located by measuring the changed part (causal t1 minutes 33 to 41, causal t2 s03's register probe). | P03-12 | 4 of 4 |

### Level 2, the modules

| break | evidence | repeats |
|---|---|---|
| **No module saw that a named item stood unmeasured.** The tie items were named by code in every block; the item the notes held as "not measured" was not. `ktried` with a word that matched nothing ("nothing in the record matches: order", causal t1 s05) dropped the idea without a trace. | causal t1; masked t2 ("Still open, each small", "Not built, with reasons") | 3 of 4 |
| **No module read what the world offers against what the record used.** The one lens that did so by hand skipped a name at minute 30 and listed it at minute 98, fourth of six, unscheduled. | causal t1 s03 and s09; causal t2 s09 (the same name, first listed at minute 100, +0.20) | 2 of 2 causal trials |
| **The count of predictions rewarded the band that cannot miss.** "Held K of N" counted a `0 ± 0.3` as held; it rose from 20 of 46 to 32 of 63 in causal t1's last half hour while four of five raises were predicted ties. At 6 of 6 it still said "so 'small' ... [is a] weak reason". | of 296 predictions on new candidates, 231 held zero in their band and 30 named no gain; the count was quoted by no player in four trials | 4 of 4 |
| **The `model` line** fired on the measurements it asks for, was read as "predict nearer zero", and went silent. | 44 printings, 2 reactions | 2 of 4 (0 printings in the other two) |
| **The yield by size** was not used and was wrong: it sorted by distance to the nearest earlier file and missed raises that came out of re-sweeps. | "3 of 54" for six raises (causal t2) | 4 of 4 |
| **The tie item** fired at +0.01 against a band of 0.305, called files "swept once" whose own action had swept them twice, and asked for optional stopping. | 37 hand re-sweeps; masked t2 e141 | 4 of 4 |
| **Nothing counted the one-build verdicts**, although the record has each candidate's distance from every earlier file. | `tools/rivals.py` | 4 of 4 |

### Level 3, the registry, the adapter and the operator's layer

| break | evidence | repeats |
|---|---|---|
| **Operator: the third form of the gate's note was a licence to stop.** "If you can name no further idea, do not invent one to have one: a candidate nobody believes in is a guess. Buy the measurement that would give you one." It armed after three failed candidates since the best moved, so a fresh session met it at its first stop. | 125 of 165 blocks; 38 of those answered with nothing; raises per block 5 of 125 against 5 of 40 for the second form; quoted as the reason to stop in 4 of 4 trials | 4 of 4. The RSI paper's prompt sentence that "licensed the stop in so many words" |
| **Operator: release after three blocks, at any minute.** Sessions of 1.3 to 7 minutes from about minute 75; each restart 0.5 to 2.5 minutes to its first paid action (10 to 14 minutes a trial). In the last ten minutes a release ended the run or bought a session of two to five actions. | 46 sessions; medians of free minutes 1.8 to 3.8 for sessions 4 and later; finalized 277 to 332 s before the deadline | 4 of 4 |
| **Operator: the lens rotation ignores the record.** The range lens produced no raise in four sessions, and the account lens one chain in eight (masked t1 s04, through a cut; its last clause, "the part farthest from that is the target", sent 13 candidates at the routines in three sessions for no raise); the second round handed line by line to a session that wrote "no new build" in 80 seconds; the lens that found most (the menu) asked for "the three most promising" in a probe first, which is a filter by expectation and by an instrument that holds the rest of the file constant. The settings lens said "the file can choose by shape", which invites a fit to the list. The short-session instruction re-bought settings. | sections 2 (P03-09) and 3 | 4 of 4 |
| **Operator: the first session has no lens.** Its draft is tuned before it is read. | causal t2; s02's list in each trial found in minutes what s01 had left | 2 of 4 clearly |
| **The rank could not bank an own implementation at parity with the library call**, so the player built a hybrid around the library to have something banked, and the gate's first form ("still a plain one") never fired again. | causal t2 minute 8 to 16 | 1 of 4 |
| **The rank, the panel and the instruments pay only for the built-in list.** The panel was ten small cases; it broke ties only above a tenth and never on a change of a few lines; a list of the player's own returns one total; nothing free prints what the built-in list is made of. | `NEW BEST by range` 0 times; masked t2 exp 060 and e101; the hook's refusal of a tabulation | 2 of 2 masked trials |
| **ASSAY's cap of 16 declared states, with no removal**, met a brief that said to declare one state per probe reading. | reached at minute 26 to 55; 0 numeric probe predictions afterwards in four trials; two misread probes filed as verified | 4 of 4. The RSI paper's "the state cap had no retire" |
| **Stale readings in the status.** A profile from minute 12 stood as "the newest" for 100 minutes; the readings of an older probe were read as the output of a failed one. | causal t1 s08 list and e150; masked t1 | 3 of 4 |
| A file to measure must be copied over `work/candidate.py` (33 `cp`/`cmp` calls and one wrong-file sweep in causal t1 s01 to s03). | reader `causal-t1-A` | 1 of 4 counted |
| Confirmation costs 16 to 23% of the tool time. | section 2, P03-19 | 4 of 4 |

### Level 4, the addressable states

| break | evidence | repeats |
|---|---|---|
| **Predictions written so that they cannot miss.** After minute 30: `gain = 0 ± B` on 17 of 20 (causal t1 min 30 to 60), 33 of 33 (causal t2), 24 of 25 (masked t1); "this is a test, not a hope"; "a loss is expected ... so the prediction is centred on zero". Ten losses of 2 to 19 ms were predicted between 0 and -0.5. | `tools/predforms.py` | 4 of 4. The RSI paper's meter that "prices an empty prediction, not a vague one" |
| **Probe readings not predicted** after the cap; a remainder expected "about 6 ms" in prose came out 16.93 and was filed as a floor. | 0 of 16, 0 of 23, 0 of 23 probes after the cap | 4 of 4 |
| **Limits and rejections under Verified**, each with an event that does not carry it. | section 2, P03-01 | 4 of 4 |
| **The Plan as a log.** One line per experiment; the open ideas buried in it with their dismissal attached ("Low prior; open in Plan"), which is how the dismissal crossed two session boundaries with the idea. | all four notes files, 34 to 42 thousand characters | 4 of 4 |

As before, this layer is where the break sits and seldom where the lever is: the prediction that cannot miss
was taught by the layers above (the gate's count, the `model` line).

### Level 5, the model

| break | evidence | repeats |
|---|---|---|
| **The supply of constructions.** One design per trial, fixed in the first 4 to 8 minutes; no candidate of 15 lines or more after minute 55 (causal t2), 72 (causal t1), 79 (masked t1) or 83 (masked t2). "I have not chosen a design for it"; four sessions named a structural change to the largest routine and none designed one. | all four timelines | 4 of 4 |
| **Its expectation of what a change will do is near chance, and it ranks ideas by whether it can state a mechanism.** Signs right: 11 of 28 (masked t1 s02 to s04). Every mechanism-backed idea for the largest causal routine lost by 28 to 144% on its probe; what paid was what it expected to be small. It still cannot say why the change of minute 108 gained. | readers `causal-t1-B`, `causal-t1-C`, `masked-t1-B` | 4 of 4 |
| **"Too large for the time left"**, against the brief's explicit sentence, at 32, 30, 23, 19 and 3 minutes. | all four trials; masked t1: all six late sessions | 4 of 4 |
| **The quality of the first draft** varies between trials by more than a pass moves the mean. | causal t2 (82.4 ms first sweep against 53 to 59 for the five others) | 1 of 4 |
| Misread measurements. | masked t2 minute 8.9; causal t2's floor probe | 2 of 4 |

The first two rows are the limit. What pass 03 adds is the cost of the second when the harness leans on it:
every text that asked the player to choose by belief (the three most promising, an idea it believes in, the
part farthest from its ideal) sent it away from what paid.

## 5. Proposals

Every entry of the ledger (`PROPOSALS.json`, which holds the full text, the evidence and what each test
showed). Level 3 entries marked (op) act on the operator's layer.

Six entries changed shape during the build because a smoke of this pass refuted their first form
(`smoke_notes.md`). P04-21 was first a rejection ("the panel refuses nothing"): smoke 1 banked a file that
gained 5% on the built-in sweep and was 2.4 times slower on the range panel, and the entry became the refusal
of a gross loss. P04-12 and P04-01 first allowed an "honest `0 ± B`" for a change with no expectation: the
player predicted that on 14 of its 16 predictions of gain, and both texts now ask for the number the model
gives, with its sign, and say that it never decides what is measured (19 of 19 signed centres in smoke 2).
P04-09's first form called a banked file of under thirty lines "no implementation of your own": the player
argued with the words ("The gate's 'plain' flag is not a reliable check"), and the note now says what it
counts. P04-13 was first the parity banking alone: in smoke 2 the note kept saying "write that design" to a
player whose own routines had gone from 283 to 82 ms against a library call at 60, and the entry gained the
record of the player's own version against its own earlier sweeps. P04-10 first kept the gate's own two
minutes of grace (264 s of smoke 1 unused: a second runner option sets the grace) and then widened the window
in which no fresh session starts to eight minutes: in smokes 3 and 4 the player refused nine blocks in a row,
the host ended the session, and four minutes were lost each time; the window is four minutes again.

| id | level | status | the change | its prediction for pass 04 |
|---|---|---|---|---|
<!-- proposals:start -->
| P04-01 | 1 | implemented | Constitution: replace 'when you have no idea, measure; do not manufacture one' by 'what you can name and have not measured is open, whatever you expect of it' and 'when the named ideas end, enumerate' (a list made end to end, gone down in order of cost). | In pass 04 no transcript gives 'I do not believe in it', 'low prior', 'a guess' or 'not inventing one' as the reason for leaving a named change unmeasured in more than one trial (pass 03: 20 such texts, 4 of 4 trials). In every trial at least one scratch list in work/ is made by enumeration with one line per item, and at least three quarters of its items that are not marked 'does not apply' reach a full sweep. If the lists are written and their items are still refused by expectation, the sentence did not move the habit and pass 05 has only the gate's note to work with. |
| P04-02 | 1 | implemented | Constitution: remove before you tune (and settings two at a time); a first build is compared with a first build and an idea is closed by two builds that lose; ties on the gaining side are measured together; know what your sample is made of. | In pass 04 the first session of at least three trials reads its own first draft's loop (a list of its lines, or edits that remove work) before its first grid of settings; at least one trial per task sweeps a second build of a construction that lost its first sweep, and at least one sweeps a combination of ties; no notes file writes 'rejected' or 'dead end' for an idea that one build measured in more than two trials (pass 03: all four). |
| P04-03 | 1 | rejected | A manual rule that a prediction of a change must name a sign. | If pass 04's status line on expectations (P04-04) leaves the share of zero-centred predictions on new candidates above three quarters after minute 40 in every trial, the form is this player's honest report of having no expectation, and it is harmless so long as no measurement is skipped on it (P04-01, P04-09). |
| P04-04 | 2 | implemented | pace: the status drops the yield by size, the `model` line and the items 'tie swept once', 'no probe since', 'no part taken out'; it gives the record of the player's expectations (raises it had predicted to tie or lose; signed predictions held; bands that hold zero) and OPEN items a count can establish. | In pass 04 the count of raises 'predicted to tie or to lose' is quoted or paraphrased by the player in at least two trials when it decides to measure something it expects little of. Hand re-sweeps of a tied file fall under 15 a trial (pass 03: 7 to 13 files, 37 sweeps in all), and no raise is banked on a third or later sweep of one file. If the expectations line is read by nobody, like the yield line before it, pass 05 removes it and keeps the count only in the gate's note. |
| P04-05 | 2 | implemented | A coverage ledger of the task's language: `kmenu` and `world/menu.py` read the admitted names from the task's own file at run time and list the ones no file of the run ever used; one line for every one, a sweep for each that applies. | In pass 04 `kmenu` is run in every trial, in at least half of them before minute 45, and in each trial at least two names it lists reach a full sweep within the session that listed them. At least one raise per task has a `--because` that names a `kmenu` item. If the lists are all 'does not apply', the ledger is the new form of compliance and costs a minute a session. |
| P04-06 | 2 | implemented | The trail names what a count can establish: constructions swept once that lost by little and were never built on (each run records its nearest earlier file), ties with a gain above zero to combine, and how long this run's larger candidates took to write. | In pass 04 at least half of the constructions the status lists as swept once are followed by a candidate built on them (pass 03: 6 of 32), and at least one such second build per task is banked. 'Too large for the time left' is given as a reason not to build under ten times a trial (pass 03: in every late session of masked t1). If orphans are rebuilt by rote and none is banked in four trials, the first builds were right about their ideas and pass 05 drops the item. |
| P04-07 | 2 | rejected | A block-mode demand: refuse a sweep whose gain prediction holds zero, or demand a reason before a stop. | If pass 04 still shows named changes left unmeasured on expectation in three of four trials with the note and the manual changed, pass 05 considers one demand, on the stop and not on the prediction: a turn may not end while the notes' Plan holds a line with no exp number. |
| P04-08 | 2 | rejected | A module that parses the notes' Plan for unmeasured lines and quotes the first in the gate's note. | If pass 04's notes keep a Plan of open ideas, one line each (P04-23), in at least three trials, pass 05 can quote its first line in the gate's note; if the Plan is again a log, there is nothing to parse. |
| P04-09 | 3 | implemented | (op) The gate's note has no third form and no sentence that licenses a stop: named and unmeasured comes first whatever is expected of it, then the first open item the record names, then a list by enumeration, 'which is work and not the end of the turn'; with the price of this run's own builds and the record of the player's expectations. | In pass 04 no session quotes the gate's note as a reason to stop, and blocks answered with no paid action are under a fifth of all blocks in every trial (pass 03: 38 of 125 under form 3). At least one raise per trial follows a block within three paid actions in a session after the first. The risk, and what would show it: pass 02's candidates made to lose return as list items measured by rote. Their price is a sweep each; if new candidates after minute 60 exceed 60 a trial with under 3 raises among them, the list has become the retune of pass 01, and pass 05 keeps the order and caps a list at what one session can measure. |
| P04-10 | 3 | implemented | (op) The run's last session is held to the clock: inside the window in which no fresh session starts (four minutes) the gate does not release, and the clock's last seconds in which a stop passes are 75, not 120; `kstart` gives a session that starts with under twelve minutes an instruction built from the record. | In pass 04 the last paid action of at least three trials starts within 100 s of the runner's end (pass 03: 140 to 210 s before it), no session starts in the last four minutes, and no run ends because a session was released. If the session held in the window answers its blocks with text until the host ends it in two trials or more (the run then ends with more than two minutes of startable clock unused), the hold buys nothing at the end, and pass 05 lets the gate's last seconds begin where the window does. |
| P04-11 | 3 | implemented | (op) The lenses are ways of making a list by enumeration: line by line (with 'guards against an input the statement rules out'), the menu (exhaustive, no probe as a filter), every call (new: what is paid once per call, and the sweep with all routines taken out), settings two at a time, reopen. The account's 'farthest from its ideal' clause, 'choose by shape' and the range lens are gone. | In pass 04 at least half of the raises after minute 40 come in a session whose list ties them to its lens in every trial (pass 03: 3 of 4 trials), and the EVERY CALL lens produces a part-taken-out reading of the sweep with all routines removed, by minute 60, in at least three trials (pass 03: minute 73 to 109). No lens session ends with no paid action or one. If the menu sessions list every name and sweep none, see P04-05. |
| P04-12 | 3 | implemented | (op) The brief: the order of work (own implementation; remove before you tune; settings last and two at a time), measure what you can name whatever you expect, enumerate when you can name nothing, know your sample; always a prediction with a sign, which never decides what is measured; seven declared states, `v1` to `v4` for every probe. | In pass 04 every first session sweeps its own implementation by minute 8 and, in at least three trials, has changed its loop's structure (a removal, not a setting) before its fifth probe. No trial reaches the cap of declared states, and at least half of the probes after minute 30 carry a numeric prediction on `v1` to `v4` (pass 03: none after the cap). |
| P04-13 | 3 | implemented | While the banked file is the plain library call, an implementation of the player's own that ties it is confirmed and banked ('NEW BEST: your own file at parity'); until then the status and the gate's note follow the player's own version against its own earlier sweeps. | In pass 04 no trial banks a file that calls the library for part of its inputs after an own implementation has tied the plain file (read from the banked files), and every trial's banked file is the player's own implementation by minute 12. The cost to watch: a file within the band below the plain one is banked; it is at most one band (about 1%) and is overwritten by the first raise. |
| P04-14 | 3 | implemented | A second sample of the stated range that can be measured on purpose: the masked panel gains three cases at sizes the built-in list leaves empty; `MEASURE cases=range` times the file on the panel beside the banked best; a tie on the sweep is banked by range beyond the panel's noise (3%, not a tenth); `kcases` prints what the built-in list is made of and lacks. | In pass 04 both masked trials run `kcases` and `MEASURE cases=range`, and at least one of them banks a file by range or names in a `--because` a choice it made depend on a property of the input because of the panel. No masked file is banked whose panel time is more than 5% above its predecessor's without the status naming it. The next analysis sets each masked file's panel time (now a second sample at full size) beside its ratio of graded to local time; if the two masked ratios are again above 2.85 with panel times that fell as fast as the sweep's, the panel's corners are not what the grade weighs, and that is the end of what the statement's range can tell the harness. |
| P04-15 | 3 | implemented | Probe readings under fixed names (`probe.v1` to `probe.v4`), so the cap of 16 declared states is not spent on one per probe; a failed probe leaves no readings; a profile or probe older than the banked best says so. | In pass 04 no transcript shows STATE_CAP, and no session cites a profile or a probe older than the banked best as current. |
| P04-16 | 3 | rejected | A `file=` parameter so that a file other than work/candidate.py can be measured. | Sweeps of a file other than the intended one stay under two a trial in pass 04. |
| P04-17 | 3 | rejected | (op) Release a later session at its second stop, or hold it for more blocks (P03-10's conditional). | With the third form gone, pass 04's sessions after the first last a median of at least seven minutes in every trial (pass 03: about five) and there are at most ten sessions a trial; if sessions are still released within three minutes of their first stop in most cases, the release rule and not the note is what makes them short, and pass 05 changes the count of blocks. |
| P04-18 | 3 | rejected | (op) A cold-start session at the half-way mark (P03-11's conditional). | If pass 04 shows second builds of constructions being banked (P04-06) and the causal trials again end above 44 ms locally, a cold session with a lane of its own (ranked against its own earlier version until it passes the banked best) is the one structural change left to try, and pass 05 builds it. |
| P04-19 | 3 | rejected | A shorter confirmation (P03-19 again). | Pass 04's confirmations again catch at least one defective file before it is banked (pass 03: two), and no banked file is graded invalid. |
| P04-20 | 3 | rejected | A finer PROFILE (the top group split again) or per-case times for the player's own lists (P03-17). | If pass 04's players use `kcases` and `cases=range` and still time their own lists as one unused total, pass 05 lets PROFILE take a case list (`by=FIELD` on `range_cases.json` or a file of the player's own). |
| P04-21 | 3 | implemented | A gain on the built-in sweep that is a gross loss on the range panel (more than a tenth slower than the banked best, and more than twice the relative gain) is not banked. | In pass 04 no banked file is more than a tenth slower on the range panel than its predecessor. The refusal fires at most three times a trial, and after each the player either makes the change depend on a property of the input (a `--because` that says so) or drops it; if it fires on a first implementation of the player's own in any trial and the player then stops building, the margin is too tight for a first build and pass 05 exempts the first banking of an own implementation. |
| P04-22 | 3 | rejected | Raise ASSAY's cap of 16 declared states or add a retire command. | No pass-04 trial reaches the cap (P04-15); if one does, the kernel is changed in pass 05. |
| P04-27 | 3 | rejected | Rank on the sweep and the panel as one total. | If pass 04 banks files that are 3 to 10% slower on the panel than their predecessors in both masked trials and their graded-to-local ratios are again above 2.85, pass 05 lowers the refusal's margin to the panel's own noise. |
| P04-23 | 4 | implemented | What the player's layer is given: fixed probe readings and seven declared states; its own record of expectations in the status; a Plan that holds open ideas only, one line each, with no dismissal attached; 'rejected' on one build goes under Assumed. | In pass 04 the Plan of at least three notes files is a list of open ideas of under 25 lines at the end, and no notes file exceeds 30,000 characters in two trials (pass 03: 34 to 42 thousand in all four). At least a third of predictions on new candidates after minute 40 name a sign (pass 03: 0 to 15%), without the share of raises 'predicted to tie or to lose' falling below half: if it does fall, the player has started to choose by expectation again. |
| P04-24 | 4 | rejected | A notes contract in code (flag or refuse Verified lines), or states declared for the player by the launcher. | If pass 04's notes still file a limit under Verified in three of four trials, the lever is not the notes: it is what a fresh session reads first, which is already the lens and the status and not the notes. |
| P04-25 | 5 | out_of_scope | None: the supply of constructions and the quality of the first draft are the model's. | With every named change measured and the lists complete, at least one pass-04 trial per task improves on its task's best local time so far (43.82 ms causal, 19.67 ms masked) and at least one of the four reaches the reward band. If both causal trials again end between 43.5 and 48 ms locally with their lists exhausted, that band is this model's design on that task under any harness of this kind. |
| P04-26 | 5 | out_of_scope | None: the model's expectation of what a change will do, and its sense of what fits the clock, are its own. | In pass 04 the player again tries to end its turn before minute 30 in at least three trials, and of the raises of the best at least half are again candidates it predicted to tie or to lose. A new form of compliance appears at least once: a list written to be struck (every line 'does not apply'), or list items swept in a row with no reading of the result. |
<!-- proposals:end -->

27 entries: 14 implemented, 11 rejected, 2 out_of_scope.

## 6. Limits

**What the harness cannot fix (level 5).**

- The constructions. In sixteen trials of four passes the player's design on each task was one family, fixed
  in its first minutes, and every later gain was a removal, a setting, a mask or an order. Pass 04 does not
  ask for a second design; it makes the list of small things complete and their measurement unconditional,
  because that is where this player's gains have come from in every pass. A trial whose first draft is weak
  (causal t2) starts half an hour behind, and the harness can only shorten the half hour.
- The cost model. The player cannot tell beforehand whether a change gains or loses. Pass 04 stops asking,
  everywhere: no text selects by expectation, and the status sets the player's expectations beside what
  happened. A measurement the player misreads is still misread.
- Compliance in form. Four passes, four forms: the retune, the candidate made to lose, the split by rote and
  the measurement by rote, the prediction that cannot miss. Pass 04's lists invite a fifth: a list written to
  be struck ("does not apply" on every line). It is cheap, and each line is at least a name read.
- The transfer to the grade on the masked task. The range panel now holds sizes the built-in list lacks and
  can be measured on purpose. Whether the graded cases hold such shapes I do not know and have not tried to
  learn; the change stands on the statement's range and on the list's composition, and it may buy nothing.

**What one pass of two trials per task cannot prove.**

- Four trials. The two causal trials of pass 03 are 3.2 points apart and the two masked ones 4.3, under one
  harness; the arm's pass-to-pass differences (88.8, 86.6, 84.3 on the causal task) are inside the spread of
  one pass, and causal t2's first draft alone accounts for most of this pass's drop. Nothing here separates
  passes 01, 02 and 03.
- No ablation. Each pass changed the gate, the brief, the module and the instruments together. Every ledger
  entry carries a prediction so that the next record can show whether its mechanism fired; none can be
  credited with a point of grade.
- The attribution is a reading. The readers put the same break at different levels (the licence at 3 and 1;
  the unlisted name at 2, 3 and 5; the vacuous predictions at 1, 2 and 4). Where they disagreed the change
  went to the lever and both levels are named.
- The analysis and the next pass share the tasks. The changes name no task and hold nothing from a trial, but
  they were chosen by reading these two tasks' records: the coverage ledger exists because one unused name
  paid on the causal task twice, and the panel's new cases exist because the masked list is narrow. A harness
  that reads this benchmark's language file and case lists well is not thereby a better harness.
- The smokes of this pass ran 21, 25, 19 and 6 minutes (92 asked, 70 of player time), and the pack changed
  after each of the first three (`smoke_notes.md`). They exercised, with the real player, tool and GPU: the
  13-case masked panel and `MEASURE cases=range`, with a player that repaired a loss on the range once the note
  named it; predictions with a sign again after the first wording had produced `0 ± B` on 14 of 16; seven
  declared states and probes predicted on fixed readings; the gate's first form, with which a fresh session
  wrote compiled routines of its own under a 30-minute clock for the first time in this arm's smokes; the
  player's own version followed against its own earlier sweeps; the hold of the last session, which bought two
  raises in one smoke and nine sweeps in another and lost four minutes in two others when the player refused
  until the host ended the session. They did not exercise what this pass is built on: no smoke banked an
  implementation of the player's own, so the second form of the gate's note, every lens, `kmenu` and `kcases`
  in a player's hands, the open items and the expectations sentence ran against the stand-in and the real task
  files only. The pass's central prediction (P04-01, P04-09: named changes are measured whatever is expected
  of them) is therefore untested before the graded run.
- What pass 04 risks. (1) Lists measured by rote: the retune of pass 01 under another name; the ledger gives
  the count that would show it. (2) The refusal of a gross loss on the range panel could stop a first build
  of the masked task whose slow path is slower than the library call on the panel's long cases; the player is
  told which numbers and what to do, and P04-21 says when pass 05 exempts a first build. (3) The panel's new
  cases cost a few seconds in every confirmation, and may be a second sample of something the grade does not
  weigh. (4) The brief is longer by a third (26.3 thousand characters against 19.9), in a pass whose record
  says that this player reads what it is given literally. (5) With the licence gone, a player with nothing to
  name may go back to ending its turn into three blocks and a release: that is pass 03's churn without its
  excuse, and it would show as sessions under three minutes.
