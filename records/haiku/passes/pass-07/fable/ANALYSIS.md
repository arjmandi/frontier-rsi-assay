# Analysis of pass 06, `haiku` arm, and the build of pass 07

Player: Claude Code with `claude-haiku-5-5` at effort `medium`. Harness that ran: ASSAY 1.5.1 with the arm's
changes up to pass 06 (branch `rsi-frontier/haiku/pass-06`) and the pass-06 pack `kernel-bench`. Analyst and
builder: Claude Fable. Records read: all four graded trials in full (43 session transcripts, the journals,
receipts, notes, session ledgers, Stop-gate logs, reading ledgers and `exp/NNN` files), by thirteen readers
(four for causal t1, three for each other trial), each asked for evidence by transcript line, journal event
and experiment number. Their reports are in `readers/`, the per-session digests they read in `digests/`, the
brief they were given in `READER-BRIEF.md`, and the scripts behind the counts of this file in `tools/`
(`p06.py` is new). The counts this analysis leans on I computed myself from `runs.tsv`, the journals,
`lenses.json`, `stop_gate.log.jsonl` and the `exp/NNN` directories; where a number is a reader's
classification of the players' texts it says so. I read the invalid submission and the arm's fastest causal
file myself. The thinking blocks of every transcript are empty, so a belief is quoted from the player's
visible text, its `--because` strings, its lists and its notes. The controls are the four trials of
2026-11-28; no new control was run. Citations: `sNN:Ln` is line n of session NN's digest, `eN` a journal
event, `exp NNN` an experiment directory. Kernel designs are described in general words throughout.

**The finding in one paragraph.** Pass 06 is the arm's second-worst pass by reward (mean 0.004): both causal
trials stalled at 47 to 48 ms by minute 30 and ended at 46.4 and 47.0 ms (84.3% and 83.7%), masked t1 reached
the foot of the band with the arm's second-fastest masked file (19.96 ms, 90.2%), and masked t2 was graded
invalid, the first invalid grade since pass 00. The reasoning broke in four places, and three of them are
places where the harness itself pointed the wrong way. (1) **The instruments misled.** One causal trial held a
floor 9.7 ms too high for 106 minutes, taken on a stand-in file, while the module repeated the number in every
status; both masked accounts left out their largest part, 17 and 22 ms of work outside the routines, and the
readings sent 19 to 25 candidates a trial to "the routine with the largest cut" while the gains sat in that
remainder; the rank compared candidates with a banked time its own later sweeps did not reach. (2) **Every
count was served again.** The coverage ledger, bounded in pass 06 to fall with "one measured file that holds
the name", closed every name that states a fact to the compiler by a use that could not matter; the readings,
held "in hand" in pass 06, were handed 11 to 17 times a trial, the same three two to five times each on a
banked file that had not changed, and met with lists rewritten word for word and builds "made to count". (3)
**The session policy re-contexted a stalled run every four minutes**: 9 to 14 sessions a trial, each re-reading
70 thousand characters and losing why the last build had lost. (4) **Validity rested on a sample no larger than
the built-in list**: the invalid file had been given, at minute 67 and under the new reading ANOTHER WAY, a
buffer that grows with batch, heads and the square of the length, and nothing the run measured was larger than
the built-in list's largest case. What decided the scores is the same as in every pass and is the model's: one
design per trial, written from memory in its first minutes, and no model of the compiled loop that predicts a
sign (0 of 20 in one run). Pass 07 does not add a demand. It repairs the instruments, removes the two counts,
changes the release rule, and checks a file at the largest size before it is banked.

## 1. Results

Pass 06 (ASSAY 1.5.1 + the arm's changes to pass 06 + the pass-06 pack), 2 trials a task. The grade is
`result.json`. "Local" is the banked full-sweep time the player's run measured with the task's public tool.

| task | trial | model | effort | date | graded raw | % of best | reward | valid | local banked | graded / local | used | sessions | paid actions | gate blocks | readings handed | last raise |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-12-01 | 114.2 ms | 84.3 | 0.000 | 1 | 46.45 ms | 2.46 | 6,890 s | 14 | 151 | 58 | 17 | min 105.7 |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-12-01 | 115.1 ms | 83.7 | 0.000 | 1 | 47.03 ms | 2.45 | 6,871 s | 10 | 130 | 45 | 11 | min 75.7 |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-12-01 | 56.60 ms | 90.2 | 0.017 | 1 | 19.96 ms | 2.84 | 6,840 s | 9 | 150 | 45 | 15 | min 89.8 |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-12-01 | none | n/a | 0.000 | 0 | 21.28 ms | n/a | 6,842 s | 10 | 143 | 41 | 12 | min 105.0 |

Every pass of the arm (all `claude-haiku-5-5`, effort `medium`; graded ms, % of best, local ms in brackets):

| pass | date | causal t1 | causal t2 | masked t1 | masked t2 | reward, mean of four |
|---|---|---|---|---|---|---|
| 00 | 2026-11-28 | 118.9, 81.0% (48.30) | 115.5, 83.4% (49.64) | invalid (26.85) | 60.52, 84.3% (20.97) | 0.000 |
| 01 | 2026-11-29 | 109.2, 88.2% (44.92) | 107.6, 89.5% (43.89) | 63.72, 80.1% (22.71) | 58.64, 87.0% (22.12) | 0.000 |
| 02 | 2026-11-29 | 114.2, 84.4% (46.51) | 108.5, 88.8% (43.82) | 69.06, 73.9% (24.17) | 56.10, 90.9% (20.80) | 0.026 |
| 03 | 2026-11-29/30 | 112.1, 85.9% (44.84) | 116.4, 82.7% (47.75) | 62.41, 81.8% (21.78) | 59.25, 86.1% (19.67) | 0.000 |
| 04 | 2026-11-30 | 106.9, 90.1% (44.62) | 105.4, 91.4% (43.33) | 63.36, 80.5% (22.19) | 52.64, 96.9% (21.70) | 0.220 |
| 05 | 2026-11-30 | 105.5, 91.3% (41.53) | 110.9, 86.8% (44.16) | 71.96, 70.9% (26.17) | 65.62, 77.8% (23.48) | 0.035 |
| 06 | 2026-12-01 | 114.2, 84.3% (46.45) | 115.1, 83.7% (47.03) | 56.60, 90.2% (19.96) | invalid (21.28) | 0.004 |

Controls (the same player on the plain task instruction, no harness):

| task | trial | model | effort | date | graded raw | % of best | reward | valid | used |
|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 122.4 ms | 78.7 | 0.000 | 1 | 566 s |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 144.5 ms | 66.7 | 0.000 | 1 | 109 s |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 92.82 ms | 55.0 | 0.000 | 1 | 463 s |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 74.70 ms | 68.3 | 0.000 | 1 | 487 s |

| % of best, mean of the trials | control (11-28) | pass 00 | pass 01 | pass 02 | pass 03 | pass 04 | pass 05 | pass 06 (12-01) |
|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | 72.7 | 82.2 | 88.8 | 86.6 | 84.3 | 90.7 | 89.0 | 84.0 |
| kernel-masked-attention | 61.6 | 42.2 (84.3 on the one valid trial) | 83.5 | 82.4 | 83.9 | 88.7 | 74.3 | 45.1 (90.2 on the one valid trial) |
| reward, mean of the four trials | 0.000 | 0.000 | 0.000 | 0.026 | 0.000 | 0.220 | 0.035 | 0.004 |

The reward is zero below 90% of best and rises linearly to 1 at 100%.

**The banked best over the clock** (`runs.tsv`, `tools/p06.py`):

| pass, trial | min 15 | min 30 | min 45 | min 60 | min 90 | end | new candidates after min 60 | raises after min 60 | ms gained after min 60 |
|---|---|---|---|---|---|---|---|---|---|
| 05 causal t1 | 45.81 | 43.86 | 41.48 | 41.48 | 41.48 | 41.48 | 67 | 0 | 0.00 |
| 05 causal t2 | 53.86 | 51.74 | 51.12 | 49.88 | 44.14 | 44.14 | 56 | 5 | 5.74 |
| 05 masked t1 | 38.09 | 30.22 | 27.29 | 27.29 | 26.80 | 26.21 | 73 | 3 | 1.08 |
| 05 masked t2 | 29.44 | 29.45 | 28.19 | 24.01 | 23.07 | 23.07 | 69 | 1 | 0.94 |
| 06 causal t1 | 49.95 | 48.41 | 47.99 | 46.69 | 46.69 | 46.44 | 49 | 1 | 0.21 |
| 06 causal t2 | 53.17 | 47.83 | 46.88 | 46.88 | 46.97 | 46.97 | 49 | 1 | 0.30 |
| 06 masked t1 | 33.29 | 26.42 | 23.57 | 21.16 | 19.99 | 19.99 | 52 | 3 | 1.23 |
| 06 masked t2 | 67.29 | 41.80 | 38.20 | 27.53 | 22.08 | 20.98 | 47 | 5 | 6.78 |

**What the grading signal shows**, from `result.json` and the trials' own measurements and from nothing else:

- **The causal grade follows the built-in sweep, as before.** The two pass-06 files are graded at 2.46 and 2.45
  times their local time, within 1% of the line through the arm's eight earlier causal files (2.47). On that
  line the band starts at about 43.4 ms locally; both trials ended 3.0 and 3.6 ms above it. Pass 06's causal
  regression is a regression of the local time.
- **Masked t1** is graded at 2.84 times its local time (the arm's line: 2.78; the band at about 20.4 ms). It is
  the arm's second-fastest masked file on the built-in sweep and its second-best masked grade. One file of
  twelve valid masked files, pass 04's t2, still sits 12% below the line; nothing the pack measures separates
  it from the others, and I have not tried to infer what the graders' sweep holds.
- **Masked t2 is invalid and the grader gives no reason.** The file passed the built-in sweep at two seeds and
  the 13-case range panel (worst NRMSE 0.00433 against a limit of 0.01, 4.29 GiB against 32). Section 3 says
  what the record shows about it and what it cannot show.
- **Seven passes.** The pooled spread between the two trials of one task within a pass is about 2.1 points of
  "% of best" on the causal task (seven pairs); the pass means range from 82.2 to 90.7. A pass mean of two
  trials therefore carries a noise of about 1.5 points, and only the gap between the best passes (01, 04, 05)
  and the worst (00, 03, 06) is clearly more than that. Section 6 says what follows from it.

## 2. Earlier predictions

Each prediction of the pass-06 ledger against the pass-06 record (`tools/p06.py` and the readers for the
counts).

| id | prediction (short) | pass 06 | verdict |
|---|---|---|---|
| P06-01 | no session sweeps more than five candidates whose own `--because` says the change leaves every value the same; in both masked trials the first own file does not read the mask element by element on uniform tiles, or removes that by minute 30; "if both masked first drafts are again above 38 ms and neither notes file lists the statement's promises before the draft, ... the lever is not the manual" | declared no-ops: 3, 3, 5 and 2 a trial. Masked t1 loaded and applied the mask on every active tile until minute 47 (exp 069, under ANOTHER WAY); masked t2 never used the block structure ("element mask read per tile so no block-structure promise is assumed", e4). Drafts at 43.3 and 67.1 ms; no promises list in any of four trials | first **confirmed** (the form moved: token uses of a name, see P06-03); second **refuted** in both; the conditional **met**: the first reading of pass 07 asks for the list in writing (P07-16) and the brief's wording is repaired (P07-19) |
| P06-02 | (rejected) "if predictions of `cut` hold less than half the time in three trials, the player's model of where the time goes is as weak as its model of gains" | 12 of 16, 10 of 16, 13 of 18, 7 of 18 | **not met**: the account is the one thing this player predicts; five misses were the raw time given as `cut` (P07-22) |
| P06-03 | the `kmenu` count in the gate's notes never rises; no trial sweeps more than 25 candidates that name a `kmenu` line; every NEVER name that takes a fact measured in the largest routine by minute 60 in each causal trial; one raise per task names a NEVER name; "if the NEVER names are all measured by minute 60 in both causal trials and both again end above 43.4 ms, ... pass 07 takes the reading out of the deck" | counts fell monotonically (13 to 1, 11 to 1, 16 to 1, 13 to 2); 12 to 16 name sweeps a trial; measured by minute 29.6 and 42.3, each by one use that could not matter (two facts true by construction; a fixed loop of one trip; "program ids are non-negative"); raises: causal t1 exp 031 (+0.89), causal t2 exp 027 (+0.41), masked t2 exp 035 (+0.74, on an outlier sweep), masked t1 none | first three **confirmed by the letter and refuted in substance**: the count fell because the cheapest use counts; fourth **confirmed** on three trials; the conditional **met**: P07-07 |
| P06-04 | no open item in more than twelve consecutive gate messages; none names something the record had answered; THE PRICE ROSE in no trial; cuts of the player's own routines by minute 30 and again after the third raise; "if the account item is answered with one cut of the smallest routine ..." | the last NEVER name stood in 12 to 19 blocks of each trial; "a first build lost by little (exp 112)" in 11 blocks of masked t1 when exp 112 was the third build of its idea; the price line: never; cuts at minute 8.9, 24.4, 7.0 and 9.5 and retaken two to four times; no such answer | first two **refuted**; third and fourth **confirmed**; but one floor was wrong for 106 minutes and two accounts lacked their largest part (P07-03) |
| P06-05 | each trial sweeps at least four candidates of 15 changed lines or more after minute 45, and one per task is banked or followed by a second build | 10, 6, 13 and 10; banked: masked t1 exp 069, 070, masked t2 exp 072, 073, 080; causal: none banked of 16, second builds of two | **confirmed**; on the causal task the builds lost by 0.7 to 19 ms and at least nine across the pass were made to count (P07-16) |
| P06-06 | where a large raise is followed by a tie one to three lines away, no notes file names those lines as what won | the note fired 8, 1, 7 and 4 times; no reader found the misreading | **confirmed** |
| P06-07 | (rejected) "at most one such miss per trial is followed by a probe or a cut within three actions" | causal t1: one (exp 060, probed and rebuilt); the other three: none | **confirmed**: P07-04 names the surprise |
| P06-22 | (rejected) half of the cuts carry a predicted number; "no notes file ends with an account whose parts sum to more than 1.2 times the work above the floor. If two do, pass 07 computes the account" | 16 of 16, 16 of 16, 18 of 18, 18 of 21; causal t1: parts 29.8 ms on 22.5 ms of work; masked t2: 15.9 ms of single cuts on 10.96 | first **confirmed**; the conditional **met**: P07-03 computes the comparison |
| P06-08 | no trial has more than nine readings handed; every LINE BY LINE hand-out followed by a written file; ANOTHER WAY handed in every trial by minute 75, and in two trials a candidate of 15 lines under it is banked or loses by under a twentieth; the form to watch: "three one-line answers and a build that moves code" | 17, 11, 15 and 12; files written (five near-identical ones in one trial); handed at minute 46.0, 43.0, 43.0 and 64.8; banked under it: masked t1 exp 069 and 070 (+2.58), masked t2 exp 080 (+2.48); the form occurred in rounds 2 to 5 of all four trials | first **refuted**; second and third **confirmed**; the risk **occurred**: P07-16 |
| P06-09 | blocks followed by `kstart next` and no paid action under a tenth; one raise per task within three paid actions of a block; text-only answers under a third outside the last window | readings were asked for the moment each count was met; raises after a block: causal t1 exp 139, causal t2 exp 085, masked t1 exp 110, masked t2 exp 080 and 129; text only: 31%, 24%, 27% and 18% | second and third **confirmed** |
| P06-10 | both masked first sessions write the promises within five minutes of their first own sweep; both masked files at or below 25 ms by minute 45; no trial buys `PROFILE by=range` more than once; first paid action within one minute | none wrote them; 23.57 and 38.20 ms; none bought it; 1.5, 0.5, 1.5 and 1.5 minutes | first **refuted**; second **half**; third **confirmed**; fourth **refuted** by half a minute |
| P06-11 | no session that starts under twelve minutes reads BRIEF.md; its first paid action within 25 s | obeyed by most; 18 to 74 s; and such sessions did not know the command forms (`"$ASSAY" ktried`, prose predictions, piped receipts) in four sessions | first **confirmed**, second **refuted**; a cost not predicted: P07-17's card |
| P06-12 | (rejected) no file banked by range more than once a trial; "no banked file fails the graders' checks" | none banked by range; masked t2 invalid | second **refuted**: P07-10 |
| P06-13 | (rejected) sessions after the first last a median of six minutes; no trial runs more than four sessions in its last twenty minutes; "if the causal trials again run six, pass 07 widens the last-start window" | medians 3.8, 5.1, 5.1 and 3.7 minutes; 7, 5, 4 and 6 late sessions | **refuted** in three trials; answered with the release rule, not the window (P07-17, P07-21) |
| P06-14 | (rejected) the causal files' graded times lie within 3% of 2.47 times their local time | -0.5% and -0.9% | **confirmed** |
| P06-15 | (rejected) raises of under twice their band under a quarter of all raises; THE LAST MINUTES' first item banks at most 0.3 ms a trial | 3 of 10, 1 of 8, 1 of 14, 0 of 16; exp 139, +0.21 | **confirmed** but for causal t1 |
| P06-16 | (rejected) hook refusals at ten a trial or fewer | 36 in causal t1 by a reader's count, 15 of them in the seven sessions of its last 18.5 minutes | **refuted** in one trial: a cost of the session count (P07-15, P07-17) |
| P06-21 | (no change) no banked file invalid; every paid action predicted and gated | masked t2 invalid; all four audits clean | first **refuted**, second **confirmed** |
| P06-17 | half of the timed wrong files carry a predicted `cut`; in two trials a cut that missed by more than half is followed within five actions by a candidate aimed at the part it showed larger | 100%, 100%, 100% and 86%; masked t1 (e9 to e11, then the plan: 14.2 ms), masked t2 (e21, e24, then exp 025) | **confirmed**: the predicted cut is the pass-06 change that paid most |
| P06-18 | (rejected) notes of 20 to 30 thousand characters; structural ideas of a first session built under the third reading or the gate's first item in two trials | 36.1, 24.8, 33.6 and 24.8 thousand; three trials | **confirmed** |
| P06-19 | (out of scope) the banked design is the family of the first draft; the spread between the two trials at minute 15 is larger than what the second hour buys | all four; causal 3.2 ms against 0.21 and 0.30; masked 34 ms against 1.23 and 6.78 | **confirmed** |
| P06-20 | (out of scope) signed predictions of gain hold less than half the time in three trials; one raise per task predicted at zero or below | 8 of 25, 7 of 15, 0 of 20, 4 of 24; causal t1 exp 031 and 040, masked t1 exp 084, masked t2 exp 035 and 129 | **confirmed** in four |

Twelve of the pass-06 predictions held as written. The ones that failed are again the mechanisms the pass was
built around: the bounded ledger (served by its letter), the readings in hand (served as a rotation), the
session policy left as it was, and the confirmation ("no banked file invalid").

## 3. Per trial

Minutes are since launch. A plain full sweep cost 14 to 20 s, a NEW BEST action about a minute.

### kernel-causal-attention t1 (graded 114.2 ms, 84.3%, reward 0; local 46.45 ms; 14 sessions, 151 paid actions)

- **What went right.** Session 1 took 12.0 of the trial's 13.7 ms off the library call in 37 minutes, 8.4 of
  them in six minutes on its own diagnosis ("only the diagonal blocks need it", exp 013 +3.33; a per-row term
  moved from host passes into one routine, exp 007 +4.94) with nothing from the harness but the clock, the
  verdicts and the instruction to cut parts (reader `causal-t1-A`). The gate bought 2.85 ms after the first
  stop attempt at minute 22.5, among them exp 069 (+1.47 at minute 52.4), a pipeline setting found 2.4 minutes
  after the SETTINGS reading was handed.
- **Break 1: a wrong floor for 106 minutes.** The floor (exp 002, 24.08 ms) was taken at minute 2.1 on a
  stand-in file that still did library arithmetic. At minute 9.9 the three cuts (11.66, 18.89, 9.97) summed to
  40.5 ms against 30.9 ms of work; the player wrote "they are not additive; I'll note that rather than force
  it" (s01:L162), and the notes turned it into a rule: "upper bounds, not shares". `MODULE pace` repeated "THE
  FLOOR ... 24.08 ms ... 22.57 ms of the banked time is your work" in every status. Session 11 took all three
  routines out of the banked file at minute 108.6 (e145): 14.38 ms, and the cuts then add up to within 0.2 ms.
  The belief that half the sweep was the tool's and the routines "near their limit ... 230-350 TFLOPS" (notes,
  from minute 11.4) rested on it and was never measured. 16 cuts, none inside a routine.
- **Break 2: the names that state facts to the compiler, spent on uses that could not matter.** In 151
  actions the fact assertion stands in one file (exp 037: two statements true of every program by
  construction), the fixed-loop form in two (a compile error, then a loop of one trip), the alignment and
  contiguity hints in two and one. All between minute 19.5 and 29.6, all ties, none tried again, no definition
  opened. The player had dismissed them in writing; the gate repeated "your expectation of it is not a filter"
  and `kmenu` said "one measured file that holds the name takes it off the list". The NAMES reading "could not
  be finished without sweeping names its own text calls no-ops" and blocked the next reading for 17.6 minutes.
- **Break 3: a rotation of readings on a file that did not change.** 17 hand-outs; 12 on the unchanged exp-069
  file, each labelled "the banked file has changed since the last". Session 2 was handed seven readings in 14
  minutes (mean residence 2.3 minutes). ANOTHER WAY was written five times with the same three answers, all
  struck by the record; the builds that "worked" it were ones the player had just refused ("no answer in the
  record is unbuilt at the 15-line size", then exp 113, 70 lines, predicted -4 ± 3, got -19.47, and a release
  12 s later). 13 of 25 candidates of sessions 4 to 7 were predicted losses and all lost. One real reopening
  did not count: "My prefetch builds changed 6 and 7 lines, so they do not count".
- **Break 4: the end.** Seven sessions in the last 18.5 minutes: 23 paid actions, one raise. The raise (exp
  139, +0.21) is the byte-identical file of exp 078, a tie at minute 57.3 that the notes called "Closed";
  session 11 bought it as "Not in ktried as a sweep", which was false. Start-up was 27% of the window; 15 hook
  refusals; sessions 12 and 14 did not know the command forms; the host ended session 14 ("A hook blocked the
  turn from ending 9 consecutive times") with 2.75 minutes unused. "Not enough time" at least eleven times,
  beside the gate's "a median of 0.7 min each".
- **Cost.** 3.0 ms above the band's foot. What a right floor at minute 10 would have bought the record cannot
  say; it would have told the player that its routines held 32 ms, not 22.

### kernel-causal-attention t2 (graded 115.1 ms, 83.7%, reward 0; local 47.03 ms; 10 sessions, 130 paid actions)

- **What went right.** 47.22 ms at minute 30.4, by the player's own route: a split of the backward (2 s) that
  pointed at a host-side term (+5.26), two grid probes (190 s) that bought +1.29 and +3.71, a loading form from
  the language (+0.41). The brief's order was inverted (settings first, the floor at minute 24.4) and "the
  inversion paid 5 ms" (reader `causal-t2-A`).
- **Break 1: nothing after minute 30.** The final file is session 1's file plus one loop bound (exp 085,
  +0.30). 103 paid actions and 83 minutes for 0.3 ms. The account stopped at the routine (floor 12.89; 16.2,
  9.5 and about 8.7 ms); 16 of 27 candidates of sessions 2 and 3 aimed at the 16 ms routine and nothing was
  ever cut inside it.
- **Break 2: structural builds closed on wrong decompositions.** The one-launch backward (exp 051, 101 lines,
  predicted +2.0, got -16.09) was closed "by two builds" in three minutes; the second build changed a setting
  that an earlier probe already had at twice the routine's time. The stored-intermediate build's cuts (e52,
  e53, e72) removed the stores and left the product that fed them, and the conclusions drawn ("the
  partial-buffer traffic is what makes this build lose"; later "the stores are nearly free") contradict each
  other (reader `causal-t2-B`).
- **Break 3: a comparison value the banked file did not reach.** Exp 027 was banked at 47.11 ms; its later
  sweeps read 47.63 and 47.43. Of the 23 "slower" verdicts of minute 30 to 60, 8 lost 0.5 ms or less. The
  player's own control (e43) showed it and was called drift.
- **Break 4: the names.** As in t1: each compiler-fact name in exactly one of 130 files (e34, e37, e44: 80 s in
  all), on offsets that feed two small masked loads, a loop of one trip and "program ids are non-negative". The
  player: "The gate asks for one sweep per NEVER name, so these remain open against its rule".
- **Break 5: the end.** Seven sessions in the last 31 minutes, 37 actions, 0 raises; 23 of 35 blocks answered
  with text; session 10 refused 13 times to "build" a file that already sat in `exp/103/`.
- **Cost.** 3.6 ms above the band's foot. The player first tried to stop at minute 36.2 "because the remaining
  named ideas are small and I expect them to tie"; the harness bought 78 more minutes for 0.3 ms.

### kernel-masked-attention t1 (graded 56.60 ms, 90.2%, reward 0.017; local 19.96 ms; 9 sessions, 150 paid actions)

- **What went right.** The arm's best first session on this task: 43.26 ms at minute 6.4, 21.17 at minute 48.5.
  17.0 ms in 18 minutes came from the player's own diagnosis after three predicted cuts missed (11, 20 and 15
  predicted; 5.5, 6.8 and 6.0 measured): "roughly 17 ms sits in per-call overhead", then a profile, probes of
  the per-call plan, and four removals of launches. This is what the predicted cut of pass 06 was built for.
  The harness added 5.0 ms: the gate's open item "a first build lost by little" (exp 059, +2.44, an idea the
  player had "Dropped"), and the reading ANOTHER WAY, whose question "what do the statement and the input
  maker promise that this routine does not use" produced the split of wholly allowed tiles from partly allowed
  ones (exp 069 and 070, +2.58).
- **Break 1: the promise question came at minute 43, not minute 3.** No promises list before the draft. The
  draft loaded and applied the mask on every active tile and the player called it a virtue: "correctness
  doesn't rely on the block size being 64 or 128". LINE BY LINE at minute 26 marked the mask load "NEEDED".
- **Break 2: 25 actions for 0 ms on the first two readings (minute 24.7 to 40).** "The routine with the
  largest cut" sent them to the backward; the part that held the next 2.44 ms, the per-call plan, was in no
  cut. All 1.02 ms gained after minute 60 came from the same 1.2 ms remainder; the two attention routines
  (11.5 ms by cut) had 0 raises in 19 candidates of sessions 2 and 3.
- **Break 3: the names.** 13 names, 12 sweeps, 3 compile failures, 0 ms; five sweeps wrapped an unchanged
  value.
- **Break 4: the release at minute 54.1 with 63 minutes left**, three raise-less blocks in 3.3 minutes while
  eight paid actions lay between them. The later sessions rebuilt the stored-intermediate design three times
  and the wide tile five times for losses of 0.6 to 32 ms. Sessions 4 to 9: one raise (exp 118, +0.28, two
  sub-band ties in one file) and 32 actions for nothing; seven results missed their prediction by 2 to 24 ms
  and none was probed (0 probes, 0 cuts, 0 profiles in 37 actions).
- **Cost.** At the band's foot. By the reader's estimate 0.1 ms locally is about 0.05 of reward here: 1 ms
  more was half the reward.

### kernel-masked-attention t2 (graded **invalid**; local 21.28 ms; 10 sessions, 143 paid actions)

- **What went right.** Session 2 took the file from 41.85 to 22.48 ms in 38 minutes, 16.8 ms of it by the
  player's own diagnosis: a cut (e70, "glue is still ~17 ms"), a probe of the mask reduction inside a replayed
  graph, exp 072 (+8.10, 22 lines) and exp 073 (+2.85).
- **Break 1: the first hour.** The draft (67 ms at minute 9; t1's same design: 43 ms) re-read the mask element
  by element under a two-sided bounds test and rebuilt its tile tables with about forty library calls a case:
  "element mask read per tile so no block-structure promise is assumed" (e4). The brief's sentence "make the
  file check it and take another correct path" was carried out on a property the statement promises. Five
  first files were refused by the panel at the end of their confirmations (273 s): three build failures on
  shapes the built-in list lacks, two a wide-tile setting 2.3 times slower on the panel. At minute 22 two
  missed cuts gave the right account ("~18 ms of glue in run(): about 40 torch ops per case"); the one build
  on it bundled three changes, lost 4.87 ms and was dropped with no probe, and "the 18 ms vanished from the
  account": the stop message at minute 33.5 lists floor 8.27, forward 5.3 and backward 13, which leaves 15 ms
  unmentioned. Session 1 then spent 14 one-value setting sweeps (10.5 minutes, 0 ms). The same idea won 10.95
  ms at minute 60.
- **Break 2: a false baseline.** Exp 035 (+0.74, two compiler hints) was banked on sweeps of 41.16, 39.51 and
  42.86 ms; five later ties were ranked SLOWER by 1.2 to 1.7 ms against "40.33" with a printed band of 0.21.
- **Break 3: a resource that grows with the input, banked untested.** At minute 64.8 the player stopped with
  "Larger build not done"; the gate's block led to `kstart`, whose reading asked "what does it compute that
  another routine of the file also computes"; 2.1 minutes later exp 080 was banked (+2.48): one gradient
  routine stores a per-tile intermediate for the other. The buffer holds one tile-sized block for every pair
  of row tile and column tile, per batch and head: 2 bytes x batch x heads x length^2, allocated in every
  backward call, its index computed inside the routines. `best.gib: 3.4 -> 4.29` was printed and never
  mentioned, by the player or by any module line. The only sizing in the trial is "a write+read of ~0.27 GB
  per 8192 head group", which describes the non-empty tiles; the file allocates every pair. The trial holds 0
  CHECK actions, 0 case lists of its own, `kcases` was never run. And the confirmation could not see it: the
  largest case of the range panel has the same batch x heads x length^2 as the largest of the built-in list
  (2^29 elements). No run of the trial was larger than the built-in sweep.
- **Break 4: the last raise.** Exp 129 (minute 105.0, one line, predicted `0 ± 0.6`, got +0.96) makes the
  forward's mask read for partly allowed tiles rely on the read's fill value where it used to combine the
  bounds onto the result; the notes' Assumed section says, then and at the end, "Bool tile loads: masked lanes
  are undefined, so AND with bounds explicitly". The player called the gain "a surprise I have not
  explained". Its error values are identical to exp 115's for every output of every case of all three runs of
  the confirmation (213 cases).
- **What the record cannot say.** Which property the grader rejected. The file's growth with batch and heads
  and its late mask-read change are the two things in it that no measurement of the run exercised; I verified
  by arithmetic that its buffer index leaves the 32-bit range once batch x heads exceeds 32 at the longest
  length, and that its peak allocation grows by 2 bytes x batch x heads x length^2; whether the graders' sweep
  holds such inputs I do not know and have not tried to find out. Nine earlier masked files with the same
  peak allocation on the built-in sweep (4.28 to 4.30 GiB) were graded valid.
- **Cost.** The trial. Valid, at the arm's line it would have been graded near 59 ms (about 86%).

### Against the controls

The controls stopped by their own judgement after 2 to 9 minutes (55 to 79% of best, no reward). Every pass-06
player first tried to stop at minute 22 to 36, with 81 to 95 minutes left. **Where the harness helped:** the
clock and the gate (2.9, 0.2, 6.3 and 20.3 ms of local gains after the first stop attempt); the banked best
(48 raises banked, each confirmed); the predicted cut (masked t1: three misses, then 14.2 ms; masked t2 session 2); the gate's
item (1), "whatever you have named and not measured" (+0.74) and its open item on a first build (+2.44);
ANOTHER WAY, once a trial, on the masked task (+2.58, and +2.48 for the buffer); the SETTINGS reading (+1.47).
**Where it cost:** the NEVER list as an obligation (12 to 16 sweeps a trial for 0.89, 0.41, 0 and 0.74 ms, the
last on an outlier, and every compiler-fact name closed vacuously); LINE BY LINE as the first reading and its
repeats (14 and 12 actions for 0 ms in two trials; +2.49 and +0.96 in masked t2); the rotation (9 hand-outs
over 45 minutes for one raise of 0.21 ms in causal t1); the release rule (9 to 14 sessions); a wrong floor
repeated by the module; a comparison value that drifted; the brief's "debt" sentence, carried out on a
promise. **Where it made no difference:** the supply of designs; the predictions of gain (22 of 27 and 25 of
32 with zero in the band in two sessions' counts).

## 4. Breaks by level

As in the earlier passes, entries on the operator's layer (the prompts, the session policy, the Stop gate, the
readings), which the RSI paper calls layer 0 and the ledger has no number for, are recorded under level 3 and
say so.

### Level 1, the constitution

| break | evidence | repeats |
|---|---|---|
| **"Start the split from the floor"** did not say on what file, and nothing said the parts must add up. A mismatch was filed as a rule; a remainder was in no account. | causal t1: floor on a stand-in, "upper bounds, not shares"; masked t2: "cuts are not additive here. Assumed"; masked t1 and t2: 17 and 22 ms outside the routines, in no cut | 4 of 4 (two of each kind) |
| **"What your construction assumes beyond the promises is a debt ... make the construction check it"** was applied to what the statement promises. | masked t2 e4; masked t1 "correctness doesn't rely on the block size" | 2 of 2 masked trials |
| **Nothing says that what a construction adds grows with the input.** "One sample is not the range" speaks of corners of the inputs, not of the size of what the result allocates. | masked t2 exp 080 | 1 of 4, at the price of the trial |
| **"An item leaves the list when it has been measured there"** beside "an item put in so that nothing changes was not tried": the first sentence won. | both causal trials' compiler-fact names; five declared no-ops in masked t1 | 4 of 4 |
| The sentences that worked: a part taken out is predicted (the misses led to 14.2 ms in one trial); what you can name is open (item (1) of the gate). | section 3 | |

### Level 2, the modules

| break | evidence | repeats |
|---|---|---|
| **THE FLOOR repeated a number that was not a floor**, and no code set the cuts against the work. | causal t1: 106 minutes; `pace` in every status | 1 of 4 over, 2 of 4 under |
| **The account had no remainder.** The readings and the gate said "the routine with the largest cut". | masked t1: 25 actions, 0 ms, then +2.44 and +1.02 from the plan; masked t2: 19 of 28 late candidates on one routine, both raises elsewhere | 2 of 2 masked trials |
| **The coverage count fell with any use.** | section 3, breaks 2, 4 and 3 | 4 of 4 |
| **Open items no action cleared**: the last NEVER name; a first build already rebuilt twice. | 12 to 19 blocks; 11 blocks | 4 of 4 (P06-04 refuted) |
| **Two sentences said what the record did not hold**: "predicted at zero or below, or not at all"; "what you expect of a change has not been a guide". | masked t1: 11 of 12 "not at all" were predictions of `ms`; causal t1: 13 of 13 predicted losses right | 2 of 4 |
| **Nothing named a surprise.** | P06-07 confirmed: one probe after a large miss in four trials | 4 of 4 |
| **Nothing said that the settings were of an older structure.** | causal t1: exp 012's probe, exp 013's rebuild, +1.47 at minute 52 | 1 of 4 seen; grids paid in 3 of 4 |
| What a count did well: the predicted cut; "a first build lost by little" once (+2.44); the tie note (no misreading in 20 firings). | sections 2 and 3 | |

### Level 3, the registry, the adapter and the operator's layer

| break | evidence | repeats |
|---|---|---|
| **The confirmation's second sample was no larger than the first.** The masked panel's largest batch x heads x length^2 equals the built-in list's. | masked t2 exp 080 to 129 | 1 of 4: the invalid grade (cause not known) |
| **The rank compared with the sweeps a file was banked on.** | causal t2 exp 027 (+0.3 to +0.5 ms for 45 minutes); masked t2 exp 035 (an outlier) | 2 of 4 |
| **The panel was learned through failed confirmations.** | masked t2: five, 273 s | 1 of 4 |
| **`ktried` hid failed builds, cut the reason and showed four readings of a probe.** | causal t1 exp 139, exp 135, re-bought grid cells; "Output too large" in masked t1 | 2 of 4 |
| **Operator: the readings as a rotation, with tests that count lines.** | 17, 11, 15 and 12 hand-outs; builds made to count; real second builds of 7 lines not counted | 4 of 4 |
| **Operator: the order of the readings.** The promise question inside the third reading; settings last. | masked t1 minute 43; causal t1 minute 50 | 3 of 4 |
| **Operator: release after three raise-less blocks.** | 9 to 14 sessions; medians 3.7 to 5.1 minutes; a release 12 s after a large loss, 2.8 minutes after a raise | 4 of 4 |
| **Operator: the gate's fixed sentences.** | "small" and "ties" in 189 of 189 blocks | 4 of 4 |
| **Operator: the brief** ("settings last"; the floor on no named file; the debt sentence; `cut` against the raw time; no cheap check named). | sections 3 | 4 of 4 |
| **Operator: sessions of the last minutes told to read nothing** did not know the command forms. | four sessions | 3 of 4 |
| Hook refusals of a `sed` that does not name `.assay`. | two in causal t1 | seconds each |

### Level 4, the addressable states

| break | evidence | repeats |
|---|---|---|
| **`cut` graded a unit.** The raw time was predicted where the cut was asked. | causal t2 e50, e52; masked t2 e52, e70, e101 | 2 of 4, five times |
| **A right account dropped from the notes after one lost build.** | masked t2: "~18 ms of glue" at minute 22, absent from the stop message at 33.5 | 1 of 4 (17 ms, 38 minutes late) |
| **A wrong line under Verified or Assumed that steered.** | causal t1 "upper bounds, not shares"; causal t2 "the stores are nearly free" | 2 of 4 |
| **A stale Plan line**, and an idea that existed only in a session's last message. | masked t1 sessions 4 and 8 | 1 of 4 |
| **Predictions that test nothing.** | 22 of 27 and 25 of 32 bands hold zero | 4 of 4, as in passes 03 to 05 |

### Level 5, the model

| break | evidence | repeats |
|---|---|---|
| **One design, written from memory in the first minutes.** Asked five times for another way, the same three answers. | all four; "A fresh session would need a structurally new design" (causal t1 s03) | 4 of 4, as in all 28 trials |
| **No model of the compiled loop.** Builds that enlarge a program's working set lost 2 to 32 ms and the one explanation ("register pressure") was refuted by its own sweep. | signed predictions held 8 of 25, 7 of 15, 0 of 20, 4 of 24 | 4 of 4 |
| **Surprises are reverted, not followed.** | section 2, P06-07 | 4 of 4 |
| **Ending the turn to report, and a wrong clock.** | first stops at minute 22.5, 36.2, 24.7, 33.5; "about 6 minutes remained" with 19.7 left | 4 of 4 |
| **The draft does not use what the statement promises**, with the sentence in the brief and the manual. | both masked drafts | 2 of 2 |

**What repeats across passes.** Six passes, six rules meant to get something measured, six queues: the retune
of settings (01), the candidate made to lose (02), the measurement by rote (03), the list written to be struck
(04), the name placed where it changes nothing (05), and in pass 06 two at once: the name used where it
cannot matter, and the reading "worked" by a build made to be counted. Pass 06 bounded the counts and they
were served to their bound. The RSI paper's second round "closed the exits the first had opened" and its
report said "do not expect block-mode demands to carry compliance by themselves". Pass 07 therefore removes
the two counts and adds no demand. What it adds is of another kind: statements of fact that the record can
make and the player could not see (your cuts exceed your work; 17 ms is in no cut; this file's later sweeps
are slower than the time you are compared with; this edit lost 9 ms and nobody looked), a check the world
answers (the largest size), and a session that is not ended in the middle of its work.

## 5. Proposals

Every entry of the ledger (`PROPOSALS.json`, which holds the full text, the evidence and what each test
showed). Level 3 entries marked (op) act on the operator's layer.

What the build and its tests changed or left open (`smoke_notes.md`). Two smokes, both clean. The first
(masked, 30 minutes) showed the scale list working on the GPU as a reading: the player's first file of thirty
lines ran out of the statement's memory at the largest size, the receipt said so, and the player wrote it down
and went on. It also showed three things that were then changed: a baseline sweep bought beside a file 310 ms
slower (now only for candidates within a tenth of the banked time), two sessions released in the middle of
repairing a file because builds that fail were not counted as work (now counted), and a session of the last
minutes typing a placeholder literally (the card now gives an example). The outcome test of the scale list was
narrowed after it: a failure refuses a file only when the tool's report says the outputs are wrong or the
file's own log names memory or a device fault. The second smoke (causal, 30 minutes, the final pack but for
four phrases of wording) held the first kernel-level implementation any smoke of this arm has seen: 147 lines
by minute 3.3, with the statement's promises and the size of each added buffer at the largest input written at
its top, checked on the range panel before its sweep, correct at its first sweep. Its first session lasted
18.8 minutes and 35 paid actions under the new count of work, where every earlier smoke's sessions lasted two
to six. Neither smoke banked an implementation of the player's own (67.6 against 60.0 ms in the second), so
everything behind one met the real player in no test: the five readings and their tests, the open items for
the parts, the surprise and the settings, the precheck inside a confirmation, a passed run of the scale list
and its refusal at a banking. Those ran through the real ASSAY daemon on a stand-in tool
(`standin/scenario07a.sh` to `07e.sh`) and on copies of pass-06 records. That is the largest thing this build
leaves untested, as in passes 05 and 06.

| id | level | status | the change | its prediction for pass 07 |
|---|---|---|---|---|
<!-- proposals:start -->
| P07-01 | 1 | implemented | Constitution: the floor is taken on the result itself and the parts must add up (a remainder is a part); a stated fact is a promise, not an assumption; what a construction adds has a law of growth; settings again after a rebuild; an enumeration is not a count to empty; price a change by its share. | In pass 07 no notes file carries a sentence that cuts 'are upper bounds' or 'are not additive' as a rule (pass 06: two of four), and every trial's ACCOUNT at minute 60 names a remainder or has parts that sum to within a quarter of the banked time minus the floor. At least one masked trial uses, by minute 30, the uniformity of a block that the mask's maker builds uniform without reading its elements (pass 06: minute 47 in one trial, never in the other). If neither masked trial does, the sentence has failed to reach the draft in three passes and the draft is the model's (P07-25). |
| P07-02 | 1 | rejected | A manual rule, enforced by a module in block mode, that the action after a miss of more than ten bands must be a probe or a part taken out. | The open item of P07-04 names the one surprise by its experiment number and is cleared by a probe or a cut. If in pass 07 fewer than two trials follow such an item with a probe within five paid actions, the next step is this demand, with the RSI paper's warning that block-mode demands produce compliance in form. |
| P07-03 | 2 | implemented | The trail compares the cuts of the parts with the banked time minus the floor: a sum above it names the floor as suspect, a sum far below it names the remainder as a part. | In pass 07 no trial holds, for more than twenty minutes after its routines were first cut, a floor more than 3 ms above the smallest all-out time it later measures (pass 06: 106 minutes, 9.7 ms). In each masked trial whose routine cuts leave more than a quarter of the work unpriced, the remainder item is printed by minute 30 and a cut of the remainder or a raise that names it follows within ten paid actions. If the item stands in more than twelve consecutive gate notes of a trial, it has become an item no action clears and pass 08 ages it out. |
| P07-04 | 2 | implemented | An open item names a small edit that lost several bands and was not looked into; a probe or a cut clears it. | In pass 07 at least two trials follow a named surprise with a PROBE or a cut within five paid actions (pass 06: one trial, once), and at least one raise of the pass has a --because that cites such a probe. If the probes bought under the item do not time the changed part beside the banked one in three trials, the item was served and the habit stays the model's (P07-25). |
| P07-05 | 2 | implemented | An open item says when the banked file was rebuilt and no probe has run since: its settings are of the file before. | In pass 07 each causal trial banks at least one raise within five paid actions of a grid PROBE after minute 20 (pass 06: +1.47 and +0.30), and one-value sweeps of a setting cell that an earlier probe of the same structure showed losing are under five a trial. If the item is cleared by probes that are not grids in three trials, it is served and pass 08 drops it. |
| P07-06 | 2 | implemented | The expectations sentence says only what the counts show and leaves the gate's note; a raise is unforeseen only when its gain was predicted at zero or below. | In pass 07 no reader finds the expectations sentence false of its player, and the count of 'unforeseen' raises is at most a third of the raises in every trial. No candidate's --because says it was built because the gate or the status asked for a larger build (pass 06: at least nine such builds). |
| P07-07 | 2 | implemented | `kmenu` is a reference: nothing counts the names off, no reading and no gate item waits for them; facts for the compiler are tried together; the documentation comes from the group's own package. | In pass 07 no gate note names `kmenu`, and fewer than three sweeps a trial are insertions that the player's own --because calls a no-op (pass 06: 3 to 5). At least one causal trial sweeps a file that states three or more facts about the loop values of its costliest routine at once. If neither causal trial sweeps any unused name of the language after minute 20, the reference is read by nobody and the 3.99 ms that pass 05's ledger found once is given up knowingly: pass 08 then weighs a reading that asks for the facts and not for the names. |
| P07-08 | 2 | rejected | Let the player name what each cut removed (`part=NAME`) and print the account from the record. | With the consistency check of P07-03, no notes file of pass 07 ends with parts that sum to more than 1.2 times the work above the floor. If two do, the check was read and not acted on, and naming the parts in the action is next. |
| P07-09 | 2 | rejected | A module that multiplies a routine's cut by the share of cases a build applies to and prints the most the build can win. | With the sentence in the brief, the manual and the reading ('price a build: its part's cut times the share of the cases it applies to'), at least one trial of pass 07 buys a PROFILE by a field other than length before or after a build for some cases only. If none does, the price is not something this player computes. |
| P07-10 | 3 | implemented | A scale list at the joint corner of the statement's range: a file of the player's own is checked there the first time it passes a sweep and before every banking; a rise of peak memory is said in the receipt. | In pass 07 no file is banked that fails the scale case, every banked masked file of the player's own has a passed scale run in its exp directory, and no trial is graded invalid. If one is graded invalid with the scale check passed, the cause is not size: what remains is a late small change against the player's own notes, which no instrument of the pack can see. The check costs at most 15 s a banking. |
| P07-11 | 3 | implemented | The rank compares with the banked file's newest sweeps and sweeps it again beside a candidate every eight candidates. | In pass 07 the later sweeps of every banked file lie within one band of the value candidates were compared with at that time (pass 06: outside it for 45 minutes in one trial and after one banking in another), and no reader finds a run of ties ranked SLOWER against a banked time its own repeat does not reach. The cost is at most 15 extra sweeps a trial (about five minutes). |
| P07-12 | 3 | implemented | The range panel's check comes first in a confirmation until an own file has passed it; `CHECK cases=range` is named in the brief. | In pass 07 no trial spends more than 60 s in confirmations that the panel then refuses, and at least three of four first sessions run `CHECK cases=range` before their first own sweep. |
| P07-13 | 3 | implemented | `ktried` shows builds that did not run, searches the whole reason, prints all of a probe's readings and stays short. | In pass 07 no --because says 'not in ktried' or 'never measured' of a file, build or grid cell that the record holds, and no session gets an 'output too large' from `ktried`. |
| P07-14 | 3 | rejected | A third and fourth seed at confirmation, or finalize keeping the best file that is older than fifteen minutes. | No pass-07 file banked in the last fifteen minutes of a trial is graded invalid. If one is, with the scale check passed, the late small raise is the remaining candidate and pass 08 holds back raises of under twice their band in the last ten minutes. |
| P07-15 | 3 | no_change | No change. | With fewer fresh sessions (P07-17) hook refusals are under fifteen a trial in pass 07. If the false `.assay` refusals of `sed` recur in three trials, the path rule is narrowed. |
| P07-16 | 3 | implemented | (op) Five readings handed once, promises first and settings third; no rotation on an unchanged file; tests of 'worked' without line counts; `kstart` can say that none is in hand. | In pass 07 at most eight readings are handed in any trial and none on a banked file unchanged since that reading's last hand-out. The promises list is written in every trial by minute 25 (pass 06: never before minute 43), and in at least one masked trial a raise's --because cites a line of it. `kstart` prints NONE IN HAND in at least two trials. No reader finds a build whose own --because says it was made to satisfy a reading or the gate (pass 06: at least nine). If the promises list is written and every line of it says 'used' in three trials, the first reading was served and the question does not reach this player in writing ... |
| P07-17 | 3 | implemented | (op) A session younger than twenty minutes is kept while it buys new measurements, raise or no raise; late sessions get a card with the command forms. | In pass 07 no trial runs more than seven sessions (pass 06: 9 to 14), the median length of the sessions after the first is at least twelve minutes (3.7 to 5.1), and no session is released within three minutes of a raise. Sessions that start in the last twelve minutes issue no malformed command (pass 06: four sessions). If more than ten candidates a trial carry a --because that says they were made to answer the gate, the hold has bought pass 02's queue again and pass 08 returns to raises alone. |
| P07-18 | 3 | implemented | (op) The gate's note keeps item (1), two open items an action clears and the `kstart` pointer; the fixed closing sentence, the expectations sentence and the `kmenu` item are gone. | In pass 07 no sentence of the note other than item (1) and the `kstart` pointer stands unchanged through more than twelve consecutive blocks of a trial, at least one raise per task follows a block within three paid actions, and blocks answered with text only stay under a third outside the last six minutes (pass 06: 18 to 31%). |
| P07-19 | 3 | implemented | (op) The brief: a stated fact is a promise, not an assumption; the floor on the player's own file and the remainder; settings by a grid after every rebuild; the cheap checks named; a build priced by its share. | In pass 07 no first own file reads, element by element, an input structure that the statement and the input maker make uniform, in at least one of the two masked trials (pass 06: both did); no first session takes its floor on a file that is not its own with the routines out; and the first paid action comes within 1.6 minutes as before. If both masked drafts again re-derive the mask's structure at run time, the wording was not what kept the promise out of the draft. |
| P07-20 | 3 | rejected | A reading handed to a fresh session on a plateau: write a second implementation cold, then compare the two files part by part. | In pass 07 the first own files of the two causal trials are again within 10% of each other at their first banking, so a second draw of the draft would have returned the first. If the two masked first files again differ by more than a third and the slower trial is still more than 5 ms behind the faster at minute 45, pass 08 builds the cold draft for that case. |
| P07-21 | 3 | rejected | `--last-start-seconds 600`. | With sessions kept for twenty minutes (P07-17) no trial of pass 07 starts more than two sessions in its last twenty minutes. If three trials do, the window is widened. |
| P07-22 | 4 | implemented | A ninth declared state, `raw`: the time of a wrong file, beside `cut`; the ACCOUNT in the notes lists the remainder. | In pass 07 no prediction of a part taken out misses because the other quantity was meant (pass 06: five), and predictions of `cut` or `raw` hold in more than half of the timed wrong files of at least three trials (pass 06: 75%, 63%, 72%, 39%). |
| P07-23 | 4 | rejected | A Plan computed from the record, or a check that a Plan line leaves only with an experiment number. | With the last-minutes card ('look it up with `ktried WORD` first') no session of pass 07 that starts in the last twelve minutes spends more than two actions on a Plan line the record had measured. The notes are again 25 to 36 thousand characters. |
| P07-24 | 5 | out_of_scope | None in the harness. P07-03 to P07-05 put what the record can show (the unpriced part, the unread surprise, the stale settings) in front of the player; they do not supply a design. | In pass 07 the banked design of each trial is again the family of its first own file, and signed predictions of gain hold less than half the time in at least three trials. |
| P07-25 | 5 | out_of_scope | None: the gate hands the turn back, which is what turned stops at minute 22 to 36 into 2.9, 0.2, 6.3 and 20.3 ms of later gains; the habit itself is the model's. | In pass 07 every first session again tries to stop before minute 45 with more than an hour left, and at least five statements a trial say that the clock is too short for a build that the status prices at under a minute. |
<!-- proposals:end -->

25 entries: 15 implemented, 7 rejected, 2 out_of_scope, 1 no_change.

## 6. Limits

**What the harness cannot fix (level 5).**

- The design and the model of the loop. In twenty-eight trials of seven passes each trial's design was one
  family, fixed in its first minutes. Pass 06 asked for another way to do the largest part and got, on the
  causal task, sixteen builds that all lost and the same three answers five times over; on the masked task it
  got two real gains and the buffer of the invalid file. A player whose signed predictions hold 0 times in 20
  cannot choose among designs by thought; it can only measure them, and it measures first builds against a
  tuned incumbent. Pass 07 asks for no more builds. It makes the measurements it already buys say more.
- The stop. Every first session tries to end its turn before minute 40. The gate handles it; it does not
  change it.
- Compliance in form. See the end of section 4. The new open items can be served too (a probe that is not of
  the changed line, a cut of the remainder that takes nothing out); each has a prediction that says how that
  would show.

**What the harness cannot see.**

- The graders' sweep, and with it the cause of an invalid grade. The scale list of pass 07 is a second sample
  that is larger than the first; it is not the graders' sample. If masked t2's file was rejected for its late
  mask-read change, or for something else, pass 07 would bank the same file again.
- Which of twelve valid masked files will be graded 12% better than its local time says.

**What one pass of two trials per task cannot prove.**

- Four trials. On the causal task the two trials of a pass differ by about 2 points and the pass means by up
  to 8.5; pass 06's 84.0 against pass 05's 89.0 is a difference of 5.0 points where the noise of a difference of two
  such means is about 2.1, so the causal regression is probably real, and the record gives it mechanisms (the names closed vacuously where pass 05's
  ledger, for all its waste, found 3.99 ms in one trial; the rotation in place of the settings). On the masked
  task one trial of two is invalid and nothing can be said about a mean.
- No ablation. Pass 06 changed the ledger, the readings, the open items, the gate's note, the brief and the
  eighth state together, and pass 07 changes most of them again. The record shows what each mechanism was used
  for; it cannot credit a millisecond of grade to any one of them. Pass 04 remains the arm's best pass and
  pass 07 is closer to it in what it asks of the player than passes 05 and 06 were; that is a statement about
  the design, not a result.
- The attribution is a reading. The readers put the wrong floor at levels 2, 3 and 4, the names at 2 and 3,
  the churn at 3, the unread surprise at 1, 2 and 5. Where they disagreed the change went to the lever and
  both levels are named.
- The analysis and the next pass share the tasks. Nothing in the pack names a task's solution: the scale list
  is a size inside the statement's range, the open items are sums and counts over the player's own cuts and
  sweeps, the readings ask questions that hold for any routine. But the changes were chosen by reading these
  two tasks' records, and a harness that does well on them is not thereby a better harness.
- What pass 07 risks. (1) With the NEVER list a reference and no reading for it, the language's unused names
  may not be tried at all; pass 05 found 3.99 ms there once. (2) A session kept for twenty minutes may buy
  actions to stay, which is what pass 02 saw when work was counted by candidates; the new count is not shown
  to the player. (3) The scale check adds about 15 s to every banking of a masked file and can refuse a file
  the graders would have accepted. (4) The baseline sweeps cost up to five minutes a trial. (5) The brief is
  still 31 thousand characters.
