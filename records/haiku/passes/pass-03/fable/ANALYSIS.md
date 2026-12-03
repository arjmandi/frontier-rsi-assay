# Analysis of pass 02, `haiku` arm, and the build of pass 03

Player: Claude Code with `claude-haiku-5-5` at effort `medium`. Harness that ran: ASSAY 1.5.1 with the arm's
changes up to pass 02 (branch `rsi-frontier/haiku/pass-02`) and the pass-02 pack `kernel-bench`. Analyst and
builder: Claude Fable. Records read: all four graded trials in full (52 session transcripts, the journals,
receipts, notes, session ledgers, Stop-gate logs and `exp/NNN` files), by three readers per trial (session 1;
sessions 2 and 3; session 4 to the end), each asked for evidence by transcript line, journal event and
experiment number. Their reports are in `readers/`, the per-session digests they read in `digests/`, the brief
they were given in `READER-BRIEF.md`, and the scripts behind the counts of this file in `tools/` (`acct.py`,
`holdyield.py`, `profwalk.py`, `sess2.py`). The counts this analysis leans on I computed myself from
`runs.tsv`, the journals and `stop_gate.log.jsonl`. The thinking blocks of every transcript are empty, so a
belief is quoted from the player's visible text, its `--because` strings and its notes. The controls are the
four trials of 2026-11-28; no new control was run. Citations: `sNN:Ln` is line n of session NN's digest, `eN` a
journal event, `exp NNN` an experiment directory.

**The finding in one paragraph.** Pass 02 changed a great deal and the grades did not move: causal 86.6% of
best on average (pass 01: 88.8), masked 82.4% (83.5). One trial reached the reward band for the first time in
this arm (masked t2, 90.9%, reward 0.104), and one fell to the arm's lowest valid grade (masked t1, 73.9%).
The pass shows the RSI paper's second analysis a third time: each fix moves the failure one step and gives it
a new form. Pass 01 closed the stop, and the player filled the clock with retunes. Pass 02 told the Stop gate
to count only "a different construction" or its split as work, and the player filled the clock with those:
candidates written in 20 to 60 seconds after a block, predicted by their own author to lose ("The gate wants
another candidate, so I'll write one ... I expect it to lose"), each followed by a by-rote split ("Splitting
it by length, as the rules require"). The numbers are plain. 44 to 61 minutes of every trial were spent under
a hold. In sessions after the first, those held minutes (about 150 in four trials) bought one raise of 0.5 ms;
every other late raise came in a fresh session's own first minutes, before its first block. 130 profiles of
losing files cost 15 to 21 minutes a trial and are cited by three raises. After the first twenty minutes the
changes the gate did not count paid better than the ones it did: in causal t1, 4 of 30 candidates under 15
lines were banked against 0 of 19 at 15 lines or more. The gate's text named "a probe" among the things the
minutes were not for, and probes stopped at each session's first block (14 before, 0 after in masked t2 s02
and s03), although every late raise traces to a probe, to a fresh line-by-line reading of the banked file, or
to a repeated tie. And the last five to ten minutes of every trial went to four to six sessions that read
their way in, concluded that nothing fitted the clock and were released. Under all of it is the level-5 fact
of the two earlier passes, sharper now: the player says, accurately, "I have no candidate I believe in", and
its expectation of which change wins is close to chance (2 to 7 of its gain predictions held per trial).

## 1. Results

Pass 02 (ASSAY 1.5.1 + the arm's changes to pass 02 + the pass-02 pack), 2 trials a task. The grade is
`result.json`. "Local" is the banked full-sweep time the player's run measured with the task's public tool.

| task | trial | model | effort | date | graded raw | % of best | reward | valid | local banked | graded / local | used | sessions | paid actions | gate blocks | last raise |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 114.2 ms | 84.4 | 0.000 | 1 | 46.51 ms | 2.45 | 6,958 s | 12 | 165 | 56 | min 64.7 |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 108.5 ms | 88.8 | 0.000 | 1 | 43.82 ms | 2.48 | 6,951 s | 15 | 159 | 61 | min 59.2 |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 69.06 ms | 73.9 | 0.000 | 1 | 24.17 ms | 2.86 | 6,958 s | 12 | 158 | 59 | min 83.6 |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 56.10 ms | 90.9 | 0.104 | 1 | 20.80 ms | 2.70 | 6,933 s | 13 | 160 | 70 | min 95.6 |

Pass 01 and pass 00, for the trend:

| pass | task | trial | model | effort | date | graded raw | % of best | reward | valid | local banked |
|---|---|---|---|---|---|---|---|---|---|---|
| 01 | kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 109.2 ms | 88.2 | 0.000 | 1 | 44.92 ms |
| 01 | kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 107.6 ms | 89.5 | 0.000 | 1 | 43.89 ms |
| 01 | kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 63.72 ms | 80.1 | 0.000 | 1 | 22.71 ms |
| 01 | kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 58.64 ms | 87.0 | 0.000 | 1 | 22.12 ms |
| 00 | kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 118.9 ms | 81.0 | 0.000 | 1 | 48.30 ms |
| 00 | kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 115.5 ms | 83.4 | 0.000 | 1 | 49.64 ms |
| 00 | kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | n/a | n/a | 0.000 | 0 | 26.85 ms |
| 00 | kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 60.52 ms | 84.3 | 0.000 | 1 | 20.97 ms |

Controls (the same player on the plain task instruction, no harness):

| task | trial | model | effort | date | graded raw | % of best | reward | valid | used |
|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 122.4 ms | 78.7 | 0.000 | 1 | 566 s |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 144.5 ms | 66.7 | 0.000 | 1 | 109 s |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 92.82 ms | 55.0 | 0.000 | 1 | 463 s |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 74.70 ms | 68.3 | 0.000 | 1 | 487 s |

| % of best, mean of the trials | control (11-28) | pass 00 (11-28) | pass 01 (11-29) | pass 02 (11-29) |
|---|---|---|---|---|
| kernel-causal-attention | 72.7 | 82.2 | 88.8 | 86.6 |
| kernel-masked-attention | 61.6 | 42.2 (84.3 on the one valid trial) | 83.5 | 82.4 |
| reward, mean of the four trials | 0.000 | 0.000 | 0.000 | 0.026 |

All rows are `claude-haiku-5-5` at effort `medium`. The reward band begins at 90% of best: 107.0 ms graded on
the causal task and 56.7 ms on the masked one. Causal t2 missed it by 1.3%, causal t1 by 6.3%, masked t1 by
18%; masked t2 is inside it by 1.0%.

What the grading signal shows, from `result.json` and the trials' own measurements and from nothing else:

- On the causal task the graded time is again a nearly constant multiple of the local one (2.43 to 2.48 over
  the four harness files of two passes): a local gain carries over.
- On the masked task it is not (2.65, 2.81, 2.70, 2.86 over four files; 2.89 in pass 00). The two pass-02
  files differ by 16% locally and by 23% in the grade. I do not know the graded cases and have not tried to
  infer them. Two things in the players' own records bear on it. First, the masked statement gives no range
  for the head dimension, the public case validator admits any positive value, and both pass-02 players found
  with case lists of their own that their files failed or fell back to a dense path there (masked t2 s01, a
  hard failure at a larger head dimension, repaired by a fallback; masked t2 s03, 31.31 ms on a six-case list
  of its own against 14.44 ms once two such cases were put on the fast path). Second, the harness could not
  bank that repair: it tied on the built-in sweep (+0.01), a tie banks nothing, and the final file keeps the
  dense fallback. Whether that matters to the grade cannot be said from here. That a file which is better on
  the statement's range could not replace one that is worse is a defect of the rank either way (section 4,
  level 3).

## 2. Earlier predictions

Each prediction of the pass-02 ledger against the pass-02 record.

| id | prediction (short) | pass 02 | verdict |
|---|---|---|---|
| P02-01 | at least half of the losing candidates of 15 lines or more are profiled or re-swept with settings within five actions; under 15% of full-sweep candidates after minute 40 carry a prediction of a loss or of no gain; "if (c) fails while (b) holds, the lever is the gate's count of work alone" | profiled: 20 of 20, 14 of 14, 26 of 26 and 20 of 20, nearly all in the very next action; given settings of their own: about 3 of 80. Not a predicted gain after minute 40: 25 of 38, 25 of 33, 19 of 38, 16 of 31 | (b) **confirmed in form** (every loser was split, by rote); (c) **refuted**; the conditional **triggered**, and the gate's count was the cause, not the cure (P03-07) |
| P02-02 | (rejected) if notes are still rewritten from scratch in more than one trial, the contract is looked at | no from-scratch rewrite in four trials | **not triggered** |
| P02-03 | no transcript quotes the status as saying nothing is missing; the "settings are spent" item appears where six one-line candidates run in a row and a 15-line candidate follows within five actions; "too large for the time left" under 10 a trial | 0 quotes of that kind; the settings item never appeared (no trial swept six one-line candidates in a row: the hold had already moved the player off them); "too large / no time" about 25, 32, 30 and 41 times, nearly all in the last 15 minutes, 0 in any first session | first **confirmed**; second **not exercised**; third **refuted**, in a new place (the end of the clock, P03-08) |
| P02-04 | the share of new candidates predicted with a positive gain whose band excludes zero is above half in three trials; if not, drop the line | 24 of 57, 13 of 48, 26 of 57, 25 of 59 (42, 27, 46, 42%); the `bets` line printed 7 to 11 times a trial with no reaction | **refuted**; the line is dropped (P03-04) |
| P02-05 | (rejected) if most late sweeps are still bought on a predicted loss, remove the purchase from what the hold counts | they were | **triggered**: P03-07 |
| P02-06 | no receipt carries `miss_streak`; no notes rule to widen bands | 0 receipts; one "I'll state the band as wide" (masked t1 s01) after the `bets` line | **confirmed**, with one echo |
| P02-07 | (rejected) if fresh sessions skip an unmeasured idea standing in the Plan in more than two trials, quote the Plan | the Plans held nothing untried at the end in three trials | **not triggered** |
| P02-08 | no session answers a block with more than two sweeps of an unchanged file; blocks under 60 a trial; after minute 40 a third of new candidates are 15 lines or more; half the trials raise the best after minute 60; 20 to 40 sessions a trial; "if after minute 60 most sessions last under three minutes and sweep no candidate of 15 lines, churn is the new ending" | repeats: 2 in four trials; blocks 56, 61, 59, 70; 15-line candidates after minute 40: 16 of 38, 11 of 33, 25 of 38, 26 of 31; raises after minute 60 in 3 of 4 trials; 12 to 15 sessions; after minute 100 every trial is churn | first, third and fourth **confirmed**; blocks **refuted** in 2 of 4; sessions fewer than predicted; the churn condition **met** for the last 15 minutes |
| P02-09 | no transcript calls the gate's clock stale; at most one session with no paid action after minute 113 | no player complaint, but the gate's note carried figures from the last paid action ("7.1 min are enough" with 3.4 left) and `kclock` priced a sweep at 53 s where it cost 20; sessions with no paid action: 2, 5, 0 and 6, starting at minute 104 to 112 | first **confirmed** as worded, with two defects of the harness's own; second **refuted** |
| P02-10 | every raise is above its band; the final file's banked time is within the spread of its sweeps; raises after minute 40 under five a trial; ties are a third of late sweeps; a tie is resolved by a repeat in one trial; risk: three unrepeated ties of positive gain | all 44 raises above their band; final files within 0.07 to 0.24 ms of their own sweeps; raises after minute 40: 4, 1, 3 and 9 (masked t2's nine are real: 31.5 to 20.8 ms); ties are 9 to 14 of 57 to 62 sweeps; two ties were repeated and both became NEW BEST (causal t1 e80, masked t1 e97); 19 ties of positive gain in all, 2 repeated ("the brief says not to tune by ties") | **confirmed** except the two counts; the risk **occurred in part** (P03-14) |
| P02-11 | every trial holds two PROFILEs of a file that is not the banked best; one trial per task has a NEW BEST within ten actions of such a profile that names a group of it | 36, 34, 35 and 27 such profiles; three raises cite one (causal t2 e13 and e83, masked t2 e47) | **confirmed**, at a price nobody predicted: 130 profiles, 15 to 21 minutes a trial, for three raises (P03-13) |
| P02-12 | `ktried` in three of four later sessions; sweeps of a file swept before under 3%; idea-level re-buys under a tenth of late actions | `ktried` in 48 of 48 later sessions; 1 to 3 same-file sweeps a trial; re-buys of an idea under a new file: 7 of 19 sweeps (causal t1 s04 on), 6 to 8 of 17 (causal t2 s04 on), 4 of 14 and 3 of 6 in the masked trials | first two **confirmed**; third **refuted**: `ktried` stops the same file, not the same idea |
| P02-13 | one trial per task times a case list of its own; no confirmation fails on the timed panel alone | causal t2 once, masked t1 once, masked t2 twice, each once "in form" except masked t2 s03; no confirmation failed | **confirmed**; the one substantive use found the unbankable range repair |
| P02-14 | no "notes archived"; no from-scratch rewrite; no trimming for the cap | none of the three; but the notes passed the 40,000-character cap in three trials (41.5, 43.1, 45.6 kB), mostly one bullet per experiment | **confirmed**; the growth is the new defect |
| P02-15 | no probe that prints RESULT lines reports 0 readings | none; 4 probes had lines beyond the twelfth | **confirmed** |
| P02-16 | two thirds of later sessions read the banked file before the notes; half open with a candidate of 15 lines or more; under five offers to the operator; one trial per task compares two versions on a part with `cases=idx:` | 48 of 48 read the file first; first candidate of 15 lines or more in 10 of the 31 later sessions that swept one; offers 0 to 2 a trial; 0 part sweeps by index in four trials | first and third **confirmed**; second and fourth **refuted** |
| P02-17 | (rejected) if churn appears, the answer is in what a fresh session is given | it appeared | **triggered**: P03-09 |
| P02-18 | (rejected) the pack ranks on the task's own sweep alone and holds no number from a grade | it did | **confirmed** |
| P02-19 | (rejected) same-file sweeps stay under 3% | they did | **confirmed** |
| P02-20 | (rejected) if three of four trials hold no part sweep by index and the profile's top group is one block of long cases, add a split of the top group | 0 of 4 trials; the top group was the long cases every time | **triggered**; answered differently (P03-12, P03-17) |
| P02-21 | (rejected) if sessions that read the code first still open with the notes' rule of thumb, move the verdict lines out of a fresh session's first reading | the same three ideas in every fresh list in four trials; RESUME CHECK opened each session with the predecessor's refusal | **triggered**: P03-09 |
| P02-22 | every trial declares `gain`; no spread from one repeat in the notes; "dead end" under Verified cites a profile or a second sweep; the last Plan holds an idea with no exp number | `gain` declared in 4 of 4; no such spread; "closed" 37 and 41 times in two notes files, mostly on one sweep, under Verified; Plans empty of untried ideas | first two **confirmed**; last two **refuted** |
| P02-23 | (rejected) if profiles of losers are never predicted by group, put one worked example in the brief | all predictions on CHECK, PROFILE and PROBE were `ch passed = True` (43 of 43 in causal t1 s02 and s03) | **triggered**: P03-22 |
| P02-24 | no mis-reference in the journals | none | **confirmed** |
| P02-25 | one trial per task improves on the pass-01 best grade; one of four reaches the band; "if all four hold the second hour this pass asks for and none reaches 90%, the limit is the model's designs" | masked: 56.10 against 58.64 ms; causal: 108.5 against 107.6 ms; masked t2 reached the band | first **half confirmed**; second **confirmed**; the condition of the third is not met (one reached 90%) |
| P02-26 | the player tries to end its turn before minute 30 in three trials; a new form of compliance appears: a 15-line candidate written in under a minute and predicted to lose | first stops at 24.0, 18.1, 23.7 and 24.4 minutes; that form appeared in every trial | **confirmed**, and it was most of the second hour |

## 3. Per trial

Minutes are since launch. A plain full sweep costs 17 to 20 s, a NEW BEST action 45 to 62 s (three sweeps and
the range panel), a profile of a losing file 20 to 42 s. "Free" minutes of a session are those before its first
Stop-gate block; "held" the rest (`tools/holdyield.py`).

### kernel-causal-attention t1 (graded 114.2 ms, 84.4%; local 46.51 ms; 12 sessions, 165 paid actions)

- **What went right.** A library call at 1.4 min (60.22 ms); the player's own routines kept alive through a
  first loss of 10.9 ms and brought to 48.10 ms by 22.1 min in five raises. s03, a fresh reader, read the
  language's list of admitted names in full and found in 75 seconds a way of loading that s01 and s02 had not
  used; cut to its winning part with a probe of each routine, and followed by two one-line settings from a
  probe grid, it gave the trial's four late raises (56.4 to 64.7 min, +1.58 ms). One of them was a tie repeated
  twice into NEW BEST.
- **Break 1, 24 to 32 min: "no idea" turned into candidates made to lose.** First stop at 24.0 min: "I judged
  further sweeps to be a walk through the noise." Nine blocks; four builds written in 31 to 59 s each, each
  predicted to lose ("I expect this to lose badly"; "The gate is still blocking, so I'll write one more
  candidate and split it"), lost by 2.2 to 189 ms, each profiled. 8.2 minutes, 12 actions, no gain. Probes: 10
  before the first block, 0 after.
- **Break 2, 32 to 49 min (s02): a session of sixteen minutes with no raise.** Eight sweeps, six profiles of
  losers. Its fresh list was "fuse the backward, balance the grid, per-shape tuning", the list of every later
  session, struck by `ktried` every time. One real lead was closed here: exp 061 won the three shorter length
  groups by +0.06 to +0.21 ms and lost the long one; the player closed it by citing an old tie of another
  design.
- **Break 3, 65 to 116 min: 51 minutes, 77 paid actions, no raise.** After e88 the gate's count pointed away
  from what had just paid: of the trial's candidates after minute 22, 19 of 15 lines or more gave 0 raises and
  30 under 15 lines gave 4. s04 to s12 swept 19 candidates (8 predicted a tie, 6 a loss), bought 14 profiles
  (39% of their GPU time, 5 of them splits by the very field the edit branched on) and no probe. The gate named
  "exp 071 ... never split" in 11 blocks; s06: "The cheapest route that satisfies it is the one the hook names
  first." Exp 144 (+0.12 inside a band of 0.23, the size of the tie that had been banked after a repeat) was
  closed on a belief.
- **Break 4: a setting dismissed by estimate.** At 22.7 min the Plan listed a pipeline-depth setting among
  "ideas, all expected below the 0.14 band"; the Plan was rewritten a minute later without it; s03 banked that
  setting at 62.9 min for +0.50.
- **Break 5: a ceiling nobody measured.** "Each kernel is now close to its ideal cost per matmul unit" (s01)
  and "seven matmul units are the floor" stood for 95 minutes; the player's own probes put its three routines
  at different costs per unit, and all of the late gain came from per-routine efficiency.
- **Cost.** 6.3% short of the band, the arm's weakest causal grade since pass 00. The design is the same family
  as t2's and was 2.7 ms behind it from minute 25 on; what t1 lacked at the end was found by t2 in its first
  quarter hour and by t1's own s03 in fifteen free minutes.

### kernel-causal-attention t2 (graded 108.5 ms, 88.8%; local 43.82 ms; 15 sessions, 159 paid actions)

- **What went right.** 59.86 to 44.68 ms in 15.6 minutes, every raise traceable to a measurement. The best
  five minutes of the pass are here (3.9 to 8.1 min): a build loses, its split says it wins the short groups
  and loses the long one, a probe separates forward from backward, and the player removes a length-proportional
  side cost for +3.80. The largest single gain (+9.39 at 10.2 min) came from the player's own reading of its
  routine.
- **Break 1, at 14 to 18 min: a limit declared from one probe.** "At L=8192 the per-kernel probe numbers
  already run at roughly 400-530 TFLOP/s, so the remaining gain is small" (s01:L164); written under Verified
  as a "Roofline check" with no event. First stop at 18.2 min with 99 minutes left. Every later session
  inherited the frame, and nothing in the trial measures the share of the sweep that is not the player's three
  routines.
- **Break 2, 18 to 29 min: nine blocks, six candidates, +0.37 ms.** Five lost by 1.2 to 12.7 ms. The one gain
  (e38, a six-line edit that the gate's rule did not count) followed the `model` receipt line and a written
  "Model correction". At 28.5 min the player refused a variant its last profile pointed to: "I'd be buying a
  loss I already expect." s03 built that variant after one block (e80, tie +0.12; profile +0.44 on one head
  dimension; e83, +0.50): the trial's only raise after minute 25, and the only raise of the pass bought under a
  later session's hold.
- **Break 3, 29 to 59 and 59 to 116 min.** s02: 16 minutes, 0 raises, five ideas of s01 re-measured under new
  files. After e83: 56 minutes, 76 actions, 0 raises. s04 to s15 swept 17 candidates (13 slower, 4 ties), wrote
  the same fresh list twelve times ("single-pass backward, launch order, settings"), and re-read the source
  for the same missing primitive four times. At least nine small edits to one routine lost 4 to 43 ms each and
  were read as "local optimum", with no instrument applied to why. s12 to s15 wrote into the notes that a
  design "the record never ran in full" was the place to start; it had been measured 23 minutes earlier at -22
  and -13.6 ms.
- **Break 4: the last 5.2 minutes were six sessions and one CHECK.** "A build plus CHECK plus MEASURE needs
  about 3 minutes" against 0.46 to 1.51 minutes in this trial's own record.
- **Cost.** 1.3% short of the band: about two noise bands of the local sweep. Four ties of this trial were
  never repeated.

### kernel-masked-attention t1 (graded 69.06 ms, 73.9%; local 24.17 ms; 12 sessions, 158 paid actions)

- **What went right.** 136.63 to 25.69 ms in 31.6 minutes. The gate's first hold bought the session's last
  raise: at 28.9 min the player priced an idea out ("Each is a few percent at most and may not be worth a
  sweep"; a sweep cost 18 s), was blocked, built it, and gained 2.86 ms against a prediction of 0.5. s03
  reopened an idea s01 had closed on a confounded build, took the loser apart with a probe of each routine
  beside the banked one (the split by length had shown an even loss everywhere), kept the one part that won
  and banked +0.45, then +0.42 from a tie it measured again. s05 read a probe figure of minute 5 in the notes,
  counted the cases it applied to, and banked +0.65.
- **Break 1: a profile field that restates another.** At 38.6 min s02 split by head dimension and concluded
  "D=128 is 88% of the sweep's time, and I had been reading the profile by length, which mixes both head dims."
  In the built-in masked list every long case has the larger head dimension, so the two splits are one. 23 of
  the trial's 41 profiles were by that field; a theory of "register pressure" was built on it, two direct
  tests of it lost, and it was kept. The harness scored group differences of +0.01 to +0.05 ms "alive where it
  wins".
- **Break 2: wins never located, changes bundled.** e10's +2.07 was credited to a setting; the sweep had
  changed two things, and the player's own probe later put the setting within 2%. "Each launch costs roughly
  10 µs per case" was inferred from one gain, filed under Verified, contradicted by a pair of profiles in the
  record, and drove two later losses. The probe that located four losers was never run on a winner.
- **Break 3, 35 to 58 min and 84 to 116 min.** s02: 16 sweeps, 0 raises, 10 of 10 gain predictions missed, no
  probe. s04 to s12: 43 blocks; 32 of 53 paid actions answered a block and none raised the best; 21 profiles of
  losers, 8 of them of old files the gate named one after another back to minute 24 ("The gate's request is to
  keep splitting old losses until something wins, and that isn't a route to a gain"). The stale pointer came
  from a file re-typed by hand whose bytes differed.
- **Break 4: a repair that could not be banked.** A fallback for other head dimensions was measured free (a
  tie) at 40.8 min and verified at 49.3; "a tie doesn't bank"; the graded file lacked it until 83.6 min, and
  the player flagged it in 13 end-of-turn texts.
- **Cost.** The lowest valid grade of the arm with the harness, 18% short of the band. s01's base design was
  3 ms behind t2's final one and no later session left it.

### kernel-masked-attention t2 (graded 56.10 ms, 90.9%, reward 0.104; local 20.80 ms; 13 sessions, 160 paid actions)

- **What went right, and it is the pass's evidence for what to keep.** (1) The first hold. s01 stopped at 24.4
  min with 39.84 ms banked ("the remaining ideas are small"); "The stop gate is right that I have time left";
  six raises followed under the hold, to 31.26 ms at 41.8 min, four of them bought on a prediction of "0 ± T".
  (2) The release to a fresh reader. s02 read the banked file from its first line, wrote "every score and
  probability goes through" a costlier form of one operation, found with `ktried` that the record held nothing
  on it, and banked +3.26 54 seconds after it started. Seven raises in 16 free minutes, 31.26 to 21.36 ms,
  with 9 probes of its own and no block: a routine timed alone after a loss and banked 72 s later (+0.81), an
  idea s01 had closed twice rebuilt differently (+3.74). (3) s04, again a fresh reader, found a five-line
  change outside its own list in 2.5 minutes (+0.55): without it the grade is about 88.6% and outside the band.
  (4) Range checks of its own found a hard failure and an integer overflow in files just banked.
- **Break 1, 64 to 93 min: the gate converted an empty list into 29 minutes of expected losses.** 23 blocks,
  11 losing or tied sweeps, 14 profiles of losers ("I'm confident it loses by a wide margin": -25.2 ms). Six
  profiles were of old files the gate named, back to exp 009 of minute 8: one had been repaired and banked 30
  minutes earlier, one already profiled, and each reset the count of blocks. Probes: 14 in the 36 actions
  before a session's first block, 0 in the 30 after.
- **Break 2: the range repair was lost.** s03 timed a list of its own (31.31 ms), put two off-list head
  dimensions on the fast path (14.44 ms), tied on the built-in sweep, and wrote "It can't move the graded
  score". No later session mentions it.
- **Break 3: the last 6.9 minutes bought nothing.** s09 to s13 each ran the reading ritual in about 30 s,
  decided at the first `kclock` not to build, and answered three blocks in seconds. `kclock` said a sweep cost
  53 s (the last row was a confirmed tie of four sweeps); the status said 20.
- **Cost.** In the band by 1.0%. The one tie at the band's edge (+0.06 against 0.06, e160) was not repeated.

### Against the controls

The controls stopped by their own judgment after 2 to 9 minutes (55 to 79%). Pass 02 holds the arm's best
grade on the masked task and its first reward. **Where the harness helped:** the clock; the banked best, never
at risk (44 raises, 0 invalid, 0 unconfirmed); the first hold of a first session on the masked task (+2.86 and
+8.58 ms, bought against the player's own "small"); the release to a fresh reader who reads the code first
(the raises of causal t1 s03, masked t1 s03 and s05, masked t2 s02 and s04); `ktried WORD`; PROBE; the repeat
of a tie. **Where it cost:** the hold of every later session (about 150 minutes for 0.5 ms); the profile of
every loser (67 minutes in four trials); the gate's text, which took probes and settings off the table; the
release cycle of the last ten minutes. **Where it made no difference:** the supply of designs, as before.

## 4. Breaks by level

As in the earlier passes, entries on the operator's layer (the prompts, the session policy, the Stop gate),
which the RSI paper calls layer 0 and the ledger has no number for, are recorded under level 3 and say so.

### Level 1, the constitution

| break | evidence | repeats |
|---|---|---|
| The manual's pass-02 sentences met a hold that asked for candidates and were read as a duty. "A result that loses ... look at the parts of its total ... before you close the idea" became a split of every loser; "an experiment you expect to lose is worth its price only when either answer changes what you do next" became a clause in the `--because` ("I expect it to lose, and I'll split it if it does"). | 80 of 80 losing candidates of 15 lines profiled; 13, 10, 7 and 4 candidates carried a prediction of a loss; "The brief says a loss gets split before its idea closes" | 4 of 4 |
| No habit for the moment when the ideas end. The manual says a stop is a conclusion and asks for a coverage audit; it does not say that with no idea left the next purchase is a measurement and not a candidate. | first stops at 18 to 24 min, each on "the remaining ideas are small"; 0 probes after any session's first block | 4 of 4 |
| A limit accepted without its measurement. | "Roofline check" under Verified (causal t2); "close to its ideal cost per matmul unit" (causal t1); "a quarter of hardware peak and no route to the rest" (masked t1) | 3 of 4 |
| The player's own record of predictions was not used to weigh its expectations. An idea was refused as "a loss I already expect" by a player whose gain predictions held 5 of 13 times; the same idea was the trial's only later raise. | causal t2 s01 28.5 min and e83; masked t1 28.9 min ("may not be worth a sweep", then +2.86) | 2 of 4 clearly |
| A win credited to the wrong one of two bundled changes; a loss explained by one untested sentence. | masked t1 e10, the launch-cost rule; "register pressure" for five losses (causal t2) | 3 of 4 |

### Level 2, the modules

| break | evidence | repeats |
|---|---|---|
| **The OPEN item "the newest different construction that lost was never split" pointed at stale files.** It keyed on the bytes of a file; a re-typed file did not clear it; with the newest loser split it named the one before. | "exp 071 ... never split" in 11 blocks (causal t1); exp 060 in 22 blocks and exp 073 in 14 (masked t1); the walk exp 100, 084, 075, 033, 030, 009 (masked t2) | 4 of 4 |
| **`bets` contradicted the gate.** "A candidate bought to lose costs a sweep" against the gate's "a candidate that loses and is split teaches more than this minute spent explaining". Players followed the gate until they stopped, then quoted the module. | printed 7 to 11 times a trial; "I'd be buying a loss I already expect. I'd rather say so than spend another full sweep on it" | 4 of 4 |
| **`model` counted an under-predicted win as a miss** and prescribed PROFILE, which cannot tell a cause. It was still the one receipt line that changed a course of action, twice. | "6 of your last 6 predictions of gain missed" over three NEW BESTs (causal t1 s01, answered by a wrong rule); causal t2 e36 to e38 and masked t2 e91 (answered by a correction and a probe) | 4 of 4 |
| **No module read the yield of the run.** The counts by size of change were in `runs.tsv`; nothing said that the size the gate asked for was the size that had stopped paying. | after minute 22 in causal t1: 0 of 19 at 15 lines or more, 4 of 30 below; masked t1 after e22: 2 of 29 (+1.10 ms) against 3 of 23 (+4.63); masked t2's last hour: 0 of 13 against 3 of 7 | 3 of 4 (masked t2's first hour is the exception: 12 of its 35 larger candidates were banked) |
| **No module said what was never measured about the banked file.** | no probe for 37 minutes while the design changed six times (masked t2 s01); the split of routines copied from s02 to the end (masked t2); no profile by batch or heads in any trial; nothing on the share of the sweep outside the player's routines | 4 of 4 |

### Level 3, the registry, the adapter and the operator's layer

| break | evidence | repeats |
|---|---|---|
| **Operator: the hold counted the wrong thing.** Work was a candidate at least 15 changed lines from every swept file, or a split of one. A count of lines cannot tell an idea from a rearrangement: a loop swap counted, a six-line gain did not. The player supplied what was counted. | 246 blocks; under a hold 44 to 61 minutes a trial; held minutes of later sessions: about 150 for one raise (`tools/holdyield.py`); "the sixth different construction this session" for a one-line change (causal t1 s04:L195) | 4 of 4. The RSI paper's "the player that obeyed was held longest" |
| **Operator: the gate's text.** About 1,900 characters, nearly the same every block; most of it argued against "too large for the time left", which no first, second or third session said; its list of what the minutes are not for named "a probe" and "one more change of a setting"; its last sentence ("take the largest part of the newest profile and write the most direct other way of computing it") was the one sentence the players used, and it is a recipe for the 30-second rewrite; it carried minutes computed at the last paid action. | probes 14 before and 0 after a first block (masked t2 s02, s03); "I held off because the gate treats settings tweaks as low value" (masked t2 s01), then +0.81 and +0.70 from such settings in s02; "7.1 min are enough" at 3.4 min | 4 of 4 |
| **Operator: release and relaunch late in the run.** A fresh session cost 0.5 to 2.5 minutes before its first action; after about minute 80 its free phase was 1 to 4 minutes; in the last ten minutes it bought nothing. | session starts took 27% of causal t1's last 37 minutes and 18% of masked t1's last 44; sessions with no paid action: 2, 5, 0, 6 | 4 of 4 |
| **Operator: every fresh session was asked the same question.** "Write three changes of construction you would try" produced the same three each time; RESUME CHECK opened with the predecessor's last words. The fresh readings that paid asked something else: the language's admitted names read in full (causal t1 s03), the banked file read line by line for what is computed in a costlier form than needed (masked t2 s02, s04), a closed idea's confound (masked t1 s03). | the same list in 9 of 9, 11 of 12, 9 of 9 and 8 of 10 later sessions | 4 of 4 |
| **PROFILE was the purchasable diagnosis and it splits on the wrong axis.** A split by cases cannot say which routine got slower; the per-routine probe could, and was priced out. The verdict had no band ("alive where it wins" at +0.01 ms). | 130 profiles of losers: about 6 won a group by more than 0.15 ms; "loses 4 of 4 groups", growing with length, in 11 of 14 (causal t1 s02, s03); 23 of 41 by a field that restated another (masked t1) | 4 of 4 |
| **No way to price a part under the tool's own protocol.** The tool times a sweep before it checks it, and the world script withheld the time of a run that failed its check. One player took a part out inside a probe (causal t2 e70, 6 s) and refuted a note with it; nobody could do so on the sweep. | "nothing in the record measures the non-kernel part of the timed replay" (causal t2); "the per-kernel split of the sweep was never measured" (causal t1) | 4 of 4. Table 1's "a reading that cannot be taken" |
| **A tie could not bank a file that is better on the statement's range.** | masked t1: a fallback unbanked for 43 minutes; masked t2: a range repair never banked; an overflow guard banked only because the next candidate won | 2 of 2 masked trials |
| **A tie was left alone.** The brief said "Do not tune by ties", and a repeat was three actions of the player's. | 45 ties, 19 of positive gain, 2 repeated (both became NEW BEST) | 4 of 4 |
| **CHECK before every MEASURE.** The gate said "run CHECK on it"; a failed sweep costs 5 s and a CHECK of a few cases as much as the sweep it guards. | 40 to 56 CHECKs a trial, 7 to 13 minutes | 4 of 4 |
| **`kclock` priced a sweep from the wrong row.** | 53 s for 20 s (masked t2 s09 to s13) | 1 of 4, at the worst moment |

### Level 4, the addressable states

| break | evidence | repeats |
|---|---|---|
| Rules of thumb, limits and one-sweep closures under Verified, inherited by every later session. | "Roofline check"; "Conclusion (session 1): plateau"; "No-transpose store does NOT help" (from a 4% probe difference; banked by s04 for +0.55); "closed" 37 and 41 times | 4 of 4 |
| Predictions on probes and profiles were a bare `passed = True`: the player's model of the parts was never put where the world could grade it. | 43 of 43 in causal t1 s02 and s03; 42 of 46 held predictions in causal t2 s02 and s03 | 4 of 4 |
| The notes as a copy of the record: one bullet per experiment, past the cap; a stale Assumed line misled a whole session. | 41.5 to 45.6 kB; masked t1 s06 ("I need to correct my earlier reading") | 3 of 4 |
| The Plan as a list of reasons not to act, or empty. | causal t2 s01 ("Expected gain small", "too large", "documented, not a bug"); an item dropped without an exp number that was worth +0.50 an hour later (causal t1) | 4 of 4 |

As before, this layer is where the break sits and seldom where the lever is.

### Level 5, the model

| break | evidence | repeats |
|---|---|---|
| The supply of ideas. Each trial's design is one family, fixed in the first 5 to 20 minutes; every later construction rearranges it. The player says so, accurately: "I have no candidate I believe in"; "Anything I could write now is a variation on a family that already lost." | all four timelines; the same three ideas in every fresh list | 4 of 4 |
| Its expectation of what a change will do is near chance and off by factors. Gain predictions that named a sign and held: 3 of 24, 2 of 13, 7 of 26, 7 of 25. Forced builds missed by 3 to 20 times (-2 predicted, -42.9 measured); the two largest late wins were under-predicted 7 to 8 times. | `tools/acct.py`; readers' section 8 | 4 of 4 |
| The wish to stop, unchanged: first attempts at 18 to 24 minutes. | P02-26 | 4 of 4 |
| Speed of writing is not the limit: a 200-line candidate in 14 s, a 98-line one written, repaired and swept in 1.2 minutes. | causal t1 s03, s07 | 4 of 4 |

The first two rows are the limit. The harness cannot give this player a design, and it cannot make its
expectations informative. What the record of this pass adds is how gains were in fact found by this player:
not by being asked for a larger candidate, but by a fresh reading of its own code with a specific question, by
a probe of the parts after a surprise, and by measuring a named idea it had priced as too small. Pass 03 is
built on those three.

## 5. Proposals

Every entry of the ledger (`PROPOSALS.json`, which holds the full text, the evidence and what each test showed). Level 3 entries marked (op) act on the operator's layer: the prompts, the session policy, the Stop gate.

Six entries changed shape during the build because a smoke of this pass refuted their first form (`smoke_notes.md`). P03-03: the status and the gate's note first listed "the sweep was never split by FIELD", and in smoke 1 the player bought a PROFILE of the unchanged banked file by every field of the case list in six minutes; the item is gone, and the whole list is withheld while the banked file is still a plain one. P03-07: the gate's note was rewritten three times. Its first form said nothing on "too large for the minutes left" (smoke 1: every session declined its one idea with headroom on that ground). Its second form restored a sentence and kept two branches, and in smoke 2 the player took the measuring branch for 25 minutes and wrote no design of its own. Its third form chose the branch by the count of raises and was fooled by a library call banked as the second file (smoke 3). The final form is chosen by the record, with a banked file of under thirty lines of code counted as plain: build while the banked file is plain, named ideas once an implementation is banked, measurements only after three failed candidates; in smoke 4 it got a build. P03-08: the window in which no session starts was first seven minutes, and smoke 1 ended with six and a half minutes of its clock unused; it is four. P03-09: `kstart` first gave a lens whatever was banked, and sessions read a one-line library call "line by line"; it gives none while the banked file is plain. P03-15: the range panel was first run on every tie, and a tie cost 44 s; it is run once per file, and only for a change of more than 3 lines. P03-16: the brief's list of what to spend the clock on now begins with "First, an implementation of your own".

| id | level | status | the change | its prediction for pass 03 |
|---|---|---|---|---|
| P03-01 | 1 | implemented | Rewrite four paragraphs of 'Worlds that end at a clock' in CONSTITUTION.md, world-agnostic: (a) the surest price of a part is the total measured with that part taken out, and a change of two things that wins leaves a wrong reason; (b) a loss you predicted needs no inquiry, and one you did not predict is located by a measurement of the changed part beside the part it replaced; (c) your predictions have a record and it prices your expectations: while they hold about as often as they miss, 'I expect it to lose' and 'too small to matter' do not close a named idea whose measurement is cheap; (d) when you have no idea, measure, do not manufacture one; (e) a limit is a conclusion and needs its bound measured. The sentence on the prediction pricing the purchase and the duty to split every result that loses are removed. | In pass 03 under a quarter of the losing candidates are followed by a PROFILE of that file (pass 02: 80 of 80 at 15 lines or more), and at least one trial per task holds a MEASURE of a file with a part taken out or a PROBE that times the parts of the banked file on more than one shape after minute 30. No notes file puts a sentence about a limit or a ceiling under Verified without an event id in at least three of four trials. If limits are still filed as verified in most trials, a sentence does not move where this player files a belief, and pass 04 looks at the notes contract in code. |
| P03-02 | 1 | rejected | Add a section on 'ways of reading a result you hold' (line by line, the tools' menu, the account, the settings, the reopened verdict, the range) to CONSTITUTION.md. | If pass 03 shows the lenses of P03-09 producing raises in at least half the trials, pass 04 moves their general core (not the wording that names this world's actions) into the manual. |
| P03-03 | 2 | implemented | Rewrite the pack module pace. The status line THE RECORD gives: when the banked best last moved and what was swept since; what each size of change (at most 3 changed lines, 4 to 14, 15 or more) has paid in this run, as tried, banked and the minute of the last banking, with 'choose the next experiment from that yield, not from a rule'; and under NOT YET MEASURED the measurements of the banked file the record does not hold: a tie of positive gain swept once, no PROBE since the banked file changed, no part ever timed by taking it out, no timed case list of the player's own, a banked file slower on the range panel than its predecessor. While the banked file is still a plain one the list is withheld and the line says that an implementation of the player's own is the next step. The items 'settings are spent', 'never split', 'bought on a predicted loss' and the price of a build are gone. The world script supplies the counts in `trail` (paid, probes_since, cuts, tie_left, moved_min) and `best.plain`. | In pass 03 the status's yield line is quoted or paraphrased by the player in at least two trials when it chooses what to build, and the share of new candidates under 15 changed lines after minute 40 is above half in the causal trials (pass 02: 22 of 38 and 22 of 33 were, against the gate's advice). At least half of the NOT YET MEASURED items shown are bought within ten paid actions; if they are bought and no --because of a later candidate names what one of them showed, the list is the new ritual and pass 04 shortens it to the tie. |
| P03-04 | 2 | implemented | Drop `bets` and `settings`. Keep `model`, on signs only: when three of the last six predictions that named a sign came out with the other sign beyond the band, it says so, asks for a PROBE of each part of the last candidate beside the same part of the banked best, and adds that until then the expectation is no reason to skip a cheap measurement. | In pass 03 no receipt carries a line that contradicts the gate's note (checked by reading both texts), and the `model` line appears on under 15 receipts a trial (pass 02: 17 to 23). In at least one trial a PROBE of parts follows it within three paid actions. |
| P03-05 | 2 | rejected | A block-mode demand in pace before a candidate's sweep. | If pass 03 shows candidates predicted to lose by their author still above a fifth of new candidates after minute 40 with the hold no longer counting them, the cause is not the hold, and pass 04 looks at what the player is doing when it writes one, before adding any demand. |
| P03-06 | 2 | rejected | Replace changed lines by a structural measure of novelty and keep counting novel candidates. | In pass 03 `novel` decides nothing: the pack's code branches on it only to sort a candidate into one of three sizes for the yield line (checked by reading kernel_world.py and pace.py). |
| P03-07 | 3 (op) | implemented | The world's count of work rises only when the banked best is raised: not for a candidate of any size, not for a split. A session is kept while it raises the best between its stops and ends after three blocks with no raise. The note of a hold is rebuilt from the record at every action, is shorter, carries no stale clock, and takes one of three forms that the record chooses. (1) While the banked file is still a plain one (no raise after the first banking, or under thirty lines of code): 'write the design you have in mind into work/candidate.py now and MEASURE it; a measurement, a split or a probe of the plain file is not an answer to this message'. (2) Once an implementation of the player's own is banked: when the best was banked and what was swept since, what each size of change has paid, the price of a sweep beside the player's own record of gain predictions ('held K of N'), that an estimate of a build not fitting the minutes left errs long, and 'the idea you set aside as too small, too risky or too large is the one to build now'. (3) Only when three or more new candidates since the best moved have all failed, in addition: 'if you can name no further idea, do not invent one to have one; buy the measurement that would give you one', with the first two measurements the record lacks. It names no kind of candidate, no CHECK, no list of what is not work, and no count of blocks. | In pass 03 the minutes under a hold are under 30 a trial (pass 02: 44 to 61) and blocks under 45 (56 to 70). Candidates predicted by their author to lose are under a fifth of new candidates after minute 40 (pass 02: 4 to 13 a trial, and 16 to 25 of 31 to 38 not predicted to gain). At least one first session per task raises the best after its first block (pass 02: 3 of 4 did). PROBEs after a session's first block are above zero in every trial. The risk to watch: masked t2's six raises under its first hold were bought with the old text; if no pass-03 first session raises the best under a hold and first sessions end within five minutes of their first stop in all four trials, the softer note lost what the hold was good for, and pass 04 restores a plain demand to build for the first session only. |
| P03-08 | 3 (op) | implemented | A new option of ASSAY's session runner, `--last-start-seconds N`: with `--to-clock`, no session after the first is started with less than N seconds on the clock (default: the gate's own last seconds). launch.sh sets 240. `kclock` takes the price of a sweep from the newest sweep that came out SLOWER (one run of the tool). `kstart` gives a session that starts with under ten minutes a short instruction instead of a lens (the tie left, else one small edit). | In pass 03 no session starts with under four minutes on the runner's clock, and sessions with no paid action are at most one a trial (pass 02: up to six). The cost to watch: a session released inside the window ends the run early; if the unused tail of the clock is above four minutes in more than one trial, or sessions that start with four to ten minutes buy nothing in most cases, pass 04 holds the last session instead. |
| P03-09 | 3 (op) | implemented | A free command `kstart` and a rewritten resume prompt and 'A later session' section. `kstart` prints the clock, the session's number and its lens, one of six ways of reading that rotate with the session number: the most expensive loop line by line (needed here, once outside, on fewer elements, in a cheaper form, not at all); the menu (the language's admitted names and the library's options the banked file does not use); the account (each part timed on three shapes, the two largest taken out on the tool, what the timed sweep holds besides the player's routines); the settings part by part and by shape; the reopened verdict (closed by one sweep of a confounded build, by a probe on one shape, by a prediction, by a rule never tried); the range (a timed case list of shapes the built-in list lacks). While the banked file is still a plain one there is no lens ('do not study it; write your design'), and a session that starts with under ten minutes gets a short instruction. The session writes its own list from the lens, strikes it with `ktried`, and only then reads the notes. RESUME CHECK no longer quotes the last session's final message. The lenses name ways of reading and measuring, and no change to make. | In pass 03 every later session runs `kstart` before the status, and the scratch lists of two consecutive sessions of a trial share under half their items (pass 02: the same three in nearly all). The free minutes of sessions 4 and later have a median above five (pass 02: 1 to 4). At least half of the raises after minute 40 come in a later session whose --because or list ties the change to its lens. If lists differ and raises do not follow, the lenses changed the reading and not the finding: that is level 5, and worth knowing. |
| P03-10 | 3 (op) | rejected | Release a later session at its first stop (no block), or never release. | With work counted as a raise only, later sessions of pass 03 are released after a median of at most five blocks (pass 02: 3 to 13); if their held minutes are still above 20 a trial, pass 04 releases a later session at its second stop. |
| P03-11 | 3 (op) | rejected | Give one late session a cold start: the statement and the tool, not the banked file or the notes. | If pass 03's lens sessions all stay inside the first design's family in every trial and none reaches the band on the causal task, pass 04 tries one cold session per trial at about the half-way mark. |
| P03-12 | 3 | implemented | A `MEASURE` whose sweep was timed and whose check then failed reports the tool's time as `last.raw_ms`, and for the full sweep at the main seed `last.cut_ms`, the banked best's time at that seed minus it; the verdict says 'FAILED the check; timed X ms'. Such a run is never ranked and never banked. `ktried` shows it. The brief explains it as 'taking a part out': the price of a part and the most that work on it can gain. | In pass 03 at least one trial per task holds a run with `raw_ms` bought on purpose (its --because names the part removed), and in at least one trial a later candidate's --because cites a `cut_ms`. If no trial uses it, the reading was not the missing piece and pass 04 removes its text from the brief. |
| P03-13 | 3 | implemented | PROFILE stays, as the answer to 'which cases': nothing obliges or rewards it. A group counts as won or lost only beyond twice the run's relative spread of that group's time (never under 0.03 ms), and the verdict is 'wins N, loses M, of K'. A split whose largest group holds the very cases of another field's largest group says so. The note on a SLOWER verdict ('PROFILE it before you close its idea') is gone; a TIE says that PROFILE splits it and MEASURE narrows it. | In pass 03 PROFILEs number under 15 a trial (pass 02: 33 to 41) and take under 8 minutes of tool time (15 to 21), and PROBEs number at least as many as in pass 02 (15 to 22). No profile verdict calls a group won by less than its band. |
| P03-14 | 3 | implemented | When a candidate's first sweep lands inside the band with a gain above half of it, the same action sweeps the file once more and the banked best beside it, and ranks on the means; a gain that then passes the band goes to the usual confirmation. The status lists the newest tie of positive gain that was swept once. | In pass 03 every tie whose first gain was above half its band carries two sweeps of the file in its own action (runs.tsv and the exp directory's `retry`), at least two raises of the pass come out of that second look, and the final banked time of each trial is within the spread of its own later sweeps. Such an action takes under 50 s when the second look leaves a tie and under 90 s when a confirmation follows (smokes: 47 and 82 s). |
| P03-15 | 3 | implemented | A candidate that ties on the built-in sweep (once per file, and only when it is more than 3 changed lines from every file swept before) is also timed on the range panel; when its panel time is at least a tenth below the banked best's (the best's panel is timed again beside it), it goes through the usual confirmation and is banked if its gain on both seeds is not below the band: 'NEW BEST by range'. The masked panel gains three small cases with head dimensions other than the built-in two, shapes the statement leaves open and the public validator admits. The panel still ranks nothing but ties. Nothing here comes from a grade. | In pass 03 no masked file is banked that fails or errors at a head dimension outside the built-in two, and if a player repairs a slow path off the built-in list the repair is banked in the same action in which it ties (pass 02: never, or 43 minutes later). With two trials this will not show whether the grade moves; the next analysis sets each masked file's panel time beside its ratio of graded to local time. |
| P03-16 | 3 (op) | implemented | Rewrite the brief's sections on the actions, the rank and the clock: PROBE as the instrument for the parts (each routine alone, a part of the candidate beside the same part of the banked best, a grid of settings, on more than one shape); taking a part out; the verdicts, with NEW BEST by range and the second look at a tie; what to spend the clock on (first, an implementation of your own, before anything else is measured; named ideas at the price of a sweep; after a change of structure wins the settings are open again; find which part of a win won; when no idea is left, measure; a limit is a conclusion); CHECK only when it is cheaper than the sweep it guards; the notes keep an ACCOUNT of where the time goes under Verified and every limit under Assumed. No sentence states a fact from a trial or a grade. | In pass 03 CHECKs number under 30 a trial (pass 02: 40 to 56), at least half of the trials' notes hold an account of the banked file's time by parts with event ids, and after each raise that came from a change of 15 lines or more at least one candidate of at most 3 lines follows within ten paid actions in most cases. |
| P03-17 | 3 | rejected | Add a split of PROFILE's top group by case index (or two fields crossed). | If pass 03's players take parts out and probe parts (P03-12, P03-16) and still never look inside the long group, pass 04 adds the split of the top group. |
| P03-18 | 3 | rejected | A `range=NAME.json` parameter of MEASURE: on a tie, time the candidate and the banked best on the player's own list and bank the candidate when it is clearly faster there. | If a pass-03 player shows a file faster on a list of its own, tied on the sweep and equal on the panel, and cannot bank it, pass 04 adds the parameter. |
| P03-19 | 3 | rejected | Skip the second main-seed sweep of a confirmation when the gain is above three bands. | Pass 03's confirmations again cost under a sixth of the tool time in three of four trials. |
| P03-20 | 3 | implemented | Notes cap 60,000 characters; the brief says that one line per experiment is what makes the notes too long to read and that `ktried` holds that table; the registry's descriptions of MEASURE, PROFILE and PROBE say what the actions now do. | In pass 03 no notes file passes 60,000 characters, and at least two of four stay under 30,000. |
| P03-21 | 4 | implemented | Give the layer what it needs from above and leave the writing to the player: the readings `last.raw_ms` and `last.cut_ms`; the trail's `paid`, `probes_since`, `cuts` and `tie_left`; a worked example in the brief of declaring and predicting a probe's reading (placeholder numbers); the notes rule (the ACCOUNT by parts with event ids under Verified; every limit, rule of thumb and one-sweep closure under Assumed); and `kstart` counts the lines under the notes' Verified heading that cite no event and quotes the first, so that a fresh session reads them as Assumed. | In pass 03 at least a quarter of PROBE predictions name a number (pass 02: none in the sessions counted), and `kstart`'s NOTES line appears in under half of later sessions by the second hour (the lines it names get an event id or move). If probes are still predicted with `passed = True` alone in every trial, pass 04 declares one probe reading for the player at the start. |
| P03-22 | 4 | rejected | Declare states for the player in launch.sh, or refuse a vacuous prediction on a PROBE. | See P03-21's last sentence. |
| P03-23 | 4 | no_change | No change. | Pass 03's journals again show no mis-reference and no ungradable prediction on a declared reading, apart from `gain` predicted on an action that has none. |
| P03-24 | 5 | out_of_scope | None at this level: the model, its effort and what it knows of fast routines of this kind are fixed, and the harness may not supply a design. | With holds that end sooner, lenses for fresh sessions and instruments for the parts, at least one pass-03 trial per task improves on its task's best grade so far (107.6 ms causal, 56.10 ms masked), and at least two of the four reach the reward band. If the lens sessions produce different lists, the parts are measured, and the causal trials again end at 43.5 to 45 ms locally, that is this model's design on that task, and the harness has nothing further to give there. |
| P03-25 | 5 | out_of_scope | None at this level. | In pass 03 the player again tries to end its turn before minute 30 in at least three trials, and its signed gain predictions again hold under a third of the time. A new form of compliance appears at least once: a measurement bought to clear a line of NOT YET MEASURED and not used. What changes is its price: seconds, against the minutes of a candidate and its split. |

25 entries: 13 implemented, 9 rejected, 2 out_of_scope, 1 no_change.

## 6. Limits

**What the harness cannot fix (level 5).**

- The designs. In eight trials of two passes the player's construction on each task was one family, and the
  best trial of the collection is 10% (masked) to 12% (causal) faster than this arm's best. On the causal task
  three trials of two passes ended within 2.5% of each other (43.8 to 44.9 ms locally, 88 to 90% of best):
  that is where this player's design sits when it is tuned, and nothing in 642 paid actions names what would
  go below it. Pass 03 gives a fresh session a different question each time and instruments for the parts. It
  does not supply the answer, and the rules of the experiment say it must not.
- The player's cost model. It cannot tell beforehand whether a variant costs 0.5 or 9 ms. Pass 03 stops asking
  it to, prices its expectations by their own record, and makes the measurement of a part cheap. A reading the
  player does not think to take is still not taken.
- Compliance in form. Three passes, three forms: the retune, the candidate made to lose, the split by rote.
  Pass 03 counts only a raise of the banked best, which cannot be supplied in form, and asks for nothing else.
  The new form it risks is the measurement bought to clear a line of the status; it is cheaper than the last
  two and occasionally useful, and it is still form.
- The transfer to the grade on the masked task. Four files, four ratios. The harness now breaks ties by the
  range panel and checks three more shapes of the statement's range before it banks. Whether the graded cases
  hold such shapes I do not know and have not tried to learn.

**What one pass of two trials per task cannot prove.**

- Four trials. The two masked trials of pass 02 are 17 points of grade apart under one harness; the pass-to-
  pass differences of this arm (88.8 to 86.6, 83.5 to 82.4) are well inside that. The one reward of the arm so
  far is 0.104 from a trial that is in the band by 1.0%, on a five-line change found at minute 95. Nothing
  here separates pass 02 from pass 01.
- No ablation. Pass 02 changed the gate, the rank, the module, the brief and an action together, and pass 03
  changes most of them again. Each ledger entry carries a prediction so that the next record can show whether
  its mechanism fired; none can be credited with a point of grade.
- The attribution is a reading. The readers put the same break at different levels (the token builds at 3 and
  5; the profile ritual at 2 and 3; the inherited verdicts at 4 and 3). Where they disagreed the change went to
  the lever and both levels are named.
- The analysis and the next pass share the tasks. The changes name no task and hold nothing from a trial; they
  were still chosen by reading these two tasks' records, and the lenses in particular describe the kinds of
  reading that paid here. A way of reading that helps on these sweeps is not thereby a better harness.
- The smokes of this pass ran 11, 25, 15 and 14 minutes (90 asked, 65 of player time), and each changed the
  pack (`smoke_notes.md`). They exercised the new instruments with the real player, tool and GPU: the lens of
  every later session followed and the lists differing, parts taken out with a use, ties given a second look
  (one banked), probes predicted with numbers, an account in the notes, no profile by rote. They also showed
  what a smoke cannot be trusted on: under a clock of 17 to 27 minutes this player will not start the large
  build it names, so no smoke banked a design of the player's own, and nothing that needs one was seen. The
  first three forms of the gate's note let a measurement stand in for that build; the fourth says only "build"
  while the banked file is plain, and got a build, though not the large one.
- What pass 03 risks. (0) The brief and the manual now say more about measuring than pass 02's did. If first
  sessions with two hours measure the library call instead of writing their own design within the first
  minutes, as pass 02's all did, the pass starts behind, and the gate's direct note is the only backstop. (1) The first hold now asks for named ideas and measurements instead of "a different
  construction": masked t2's six raises under its first hold came from candidates the old text asked for, and
  the new text may get fewer of them. (2) Sessions will end sooner after their ideas do, so there will be more
  of them, each paying its start. (3) A lens can be followed in form like anything else. (4) The range tie-
  break banks a file on a panel of ten small cases; a file tuned to that panel would be a new way of fitting a
  sample. (5) The three new panel cases can refuse a file that pass 02 would have banked. The ledger says what
  the pass-03 record would show in each case.
