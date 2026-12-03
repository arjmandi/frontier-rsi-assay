# Analysis of pass 05, `haiku` arm, and the build of pass 06

Player: Claude Code with `claude-haiku-5-5` at effort `medium`. Harness that ran: ASSAY 1.5.1 with the arm's
changes up to pass 05 (branch `rsi-frontier/haiku/pass-05`) and the pass-05 pack `kernel-bench`. Analyst and
builder: Claude Fable. Records read: all four graded trials in full (29 session transcripts, the journals,
receipts, notes, session ledgers, Stop-gate logs, lens ledgers and `exp/NNN` files), by twelve readers, three
per trial, each asked for evidence by transcript line, journal event and experiment number. Their reports are
in `readers/`, the per-session digests they read in `digests/`, the brief they were given in
`READER-BRIEF.md`, and the scripts behind the counts of this file in `tools/` (`p05.py` and `p05b.py` are new;
`p04.py`, `acct.py`, `holdyield.py`, `sessions.py`, `panel.py`, `predforms.py` are earlier passes'). The counts
this analysis leans on I computed myself from `runs.tsv`, the journals, `lenses.json` and
`stop_gate.log.jsonl`; where a number is a reader's classification of the players' `--because` texts it says
so. Two things a reader reported I checked and did not adopt, and say so where they come up (a count of blocks
that `sessions.py` triples; a relation between the causal grade and the range panel that four files show and
eight do not). The thinking blocks of every transcript are empty, so a belief is quoted from the player's
visible text, its `--because` strings, its lists and its notes. The controls are the four trials of
2026-11-28; no new control was run. Citations: `sNN:Ln` is line n of session NN's digest, `eN` a journal
event, `exp NNN` an experiment directory. Kernel designs are described in general words throughout.

**The finding in one paragraph.** Pass 05 is a step back: one trial of four in the band (causal 91.3% and
86.8%, masked 70.9% and 77.8%; mean reward 0.035 against 0.220 in pass 04), and both masked files are the
slowest on the built-in sweep since pass 01. The reasoning did not break in a new place; the harness moved the
break. Pass 04's player left named changes unmeasured by argument ("does not apply"). Pass 05 answered by
making the coverage ledger count every admitted name in every routine and by forbidding the argument, and the
players did exactly what the count asked: 52 to 73 placements a trial, most of them a name inserted so that
nothing changed ("identity by construction, a placement of the name only ... Not a meaningful speed test, only
the name's coverage", masked t1 s06:L68), with the count rising as it was served (24, 39, 57 "placements never
measured" in one trial). That is the fifth pass in a row in which a rule meant to get something measured
became a queue to be emptied. First placements of a name still paid (3 raises in 13, among them 3.99 ms from
two lines in causal t2 and 2.90 ms in masked t1); re-placements paid once in more than thirty. Around the
queue: `kstart next`, which pass 05 made the gate's standing last step, was run 18 to 31 times a trial and
went through the whole rotation of lenses four to six times, so that the one reading that pays when it is done
with a written list (the costliest routine line by line: +3.3, +3.9 and +0.9 ms in three sessions) was spent
in 36 seconds to two minutes in the sessions before those; three open items of the gate's note could be
cleared by no action and stood for 21 to 31 messages; and the range reading by groups, built to explain the
masked grade, was bought twenty times, repaired every slow group it named, and was followed by the arm's
worst masked grades: the grade follows the built-in sweep (about 2.8 times the local time over eleven masked
files), not the panel. What decided the trials sits elsewhere and is the same in every pass: the first draft
(masked t1's read the mask element by element in every routine and never used what the statement promises
about it; pass 04's drafts did), and the size of the candidates (of the four trials' 502 new candidates, 378
changed three lines or fewer and raised the best 20 times; 45 changed fifteen lines or more and raised it 16
times). After the first hour no trial swept a candidate above line level that came from a reading of its own
design, and nothing in the harness asked for one.

## 1. Results

Pass 05 (ASSAY 1.5.1 + the arm's changes to pass 05 + the pass-05 pack), 2 trials a task. The grade is
`result.json`. "Local" is the banked full-sweep time the player's run measured with the task's public tool;
"panel" the banked file's time on the pack's range panel.

| task | trial | model | effort | date | graded raw | % of best | reward | valid | local banked | graded / local | panel | used | sessions | paid actions | gate blocks | lens hand-outs | last raise |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-30 | 105.5 ms | 91.3 | 0.138 | 1 | 41.53 ms | 2.54 | 3.73 ms | 6,979 s | 8 | 176 | 41 | 31 | min 42.4 |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 110.9 ms | 86.8 | 0.000 | 1 | 44.16 ms | 2.51 | 3.89 ms | 6,994 s | 8 | 161 | 26 | 27 | min 84.6 |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-30 | 71.96 ms | 70.9 | 0.000 | 1 | 26.17 ms | 2.75 | 5.15 ms | 6,989 s | 8 | 184 | 32 | 24 | min 113.9 |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 65.62 ms | 77.8 | 0.000 | 1 | 23.48 ms | 2.80 | 4.44 ms | 6,886 s | 5 | 169 | 28 | 20 | min 85.7 |

Every pass of the arm (all `claude-haiku-5-5`, effort `medium`; graded ms, % of best, local ms in brackets):

| pass | date | causal t1 | causal t2 | masked t1 | masked t2 | reward, mean of four |
|---|---|---|---|---|---|---|
| 00 | 2026-11-28 | 118.9, 81.0% (48.30) | 115.5, 83.4% (49.64) | invalid (26.85) | 60.52, 84.3% (20.97) | 0.000 |
| 01 | 2026-11-29 | 109.2, 88.2% (44.92) | 107.6, 89.5% (43.89) | 63.72, 80.1% (22.71) | 58.64, 87.0% (22.12) | 0.000 |
| 02 | 2026-11-29 | 114.2, 84.4% (46.51) | 108.5, 88.8% (43.82) | 69.06, 73.9% (24.17) | 56.10, 90.9% (20.80) | 0.026 |
| 03 | 2026-11-29/30 | 112.1, 85.9% (44.84) | 116.4, 82.7% (47.75) | 62.41, 81.8% (21.78) | 59.25, 86.1% (19.67) | 0.000 |
| 04 | 2026-11-30 | 106.9, 90.1% (44.62) | 105.4, 91.4% (43.33) | 63.36, 80.5% (22.19) | 52.64, 96.9% (21.70) | 0.220 |
| 05 | 2026-11-30 | 105.5, 91.3% (41.53) | 110.9, 86.8% (44.16) | 71.96, 70.9% (26.17) | 65.62, 77.8% (23.48) | 0.035 |

Controls (the same player on the plain task instruction, no harness):

| task | trial | model | effort | date | graded raw | % of best | reward | valid | used |
|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 122.4 ms | 78.7 | 0.000 | 1 | 566 s |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 144.5 ms | 66.7 | 0.000 | 1 | 109 s |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 92.82 ms | 55.0 | 0.000 | 1 | 463 s |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 74.70 ms | 68.3 | 0.000 | 1 | 487 s |

| % of best, mean of the trials | control (11-28) | pass 00 | pass 01 | pass 02 | pass 03 | pass 04 | pass 05 (11-30) |
|---|---|---|---|---|---|---|---|
| kernel-causal-attention | 72.7 | 82.2 | 88.8 | 86.6 | 84.3 | 90.7 | 89.0 |
| kernel-masked-attention | 61.6 | 42.2 (84.3 on the one valid trial) | 83.5 | 82.4 | 83.9 | 88.7 | 74.3 |
| reward, mean of the four trials | 0.000 | 0.000 | 0.000 | 0.026 | 0.000 | 0.220 | 0.035 |

The reward is zero below 90% of best and rises linearly to 1 at 100%.

**The banked best over the clock** (`runs.tsv`; passes 00 and 01 kept no minute column):

| pass, trial | min 15 | min 30 | min 45 | min 60 | min 90 | end | new candidates after min 60 | raises after min 60 | ms gained after min 60 |
|---|---|---|---|---|---|---|---|---|---|
| 04 causal t1 | 48.42 | 45.74 | 45.74 | 45.21 | 44.36 | 44.54 | 34 | 2 | 0.67 |
| 04 causal t2 | 52.44 | 46.87 | 46.37 | 45.81 | 45.81 | 43.32 | 65 | 1 | 2.49 |
| 04 masked t1 | 24.49 | 24.49 | 23.65 | 22.22 | 22.22 | 22.22 | 52 | 0 | 0.00 |
| 04 masked t2 | 36.23 | 26.92 | 25.84 | 23.28 | 21.95 | 21.68 | 81 | 5 | 1.60 |
| 05 causal t1 | 45.81 | 43.86 | 41.48 | 41.48 | 41.48 | 41.48 | 67 | 0 | 0.00 |
| 05 causal t2 | 53.86 | 51.74 | 51.12 | 49.88 | 44.14 | 44.14 | 56 | 5 | 5.74 |
| 05 masked t1 | 38.09 | 30.22 | 27.29 | 27.29 | 26.80 | 26.21 | 73 | 3 | 1.08 |
| 05 masked t2 | 29.44 | 29.45 | 28.19 | 24.01 | 23.07 | 23.07 | 69 | 1 | 0.94 |

Over the sixteen trials of passes 02 to 05 the second hour moved the best by a median of 1.3 ms; in passes 04
and 05 it held 34 to 81 new candidates a trial. It is where the harness has the most clock and the least to
show.

**What the grading signal shows**, from `result.json` and the trials' own measurements and from nothing else:

- **The grade follows the built-in sweep on both tasks.** A line through the origin fits the arm's eight
  causal files that have both numbers at 2.47 times the local time with a residual of 1.9 ms (1.8%), and its
  eleven valid masked files at 2.78 times with a residual of 3.1 ms (one file, pass 04's masked t2, sits 7.7 ms
  below it and is most of that residual). On this fit the band starts at about 43.4 ms locally on the causal
  task and about 20.4 ms on the masked one.
- **The range panel does not predict it.** A reader noticed that the four causal files of passes 04 and 05 have
  nearly one ratio of graded time to panel time (28.1 to 28.5). Over the eight causal files with a panel time
  (the panel is unchanged since pass 02) that ratio runs from 28.1 to 31.6, the panel alone fits with a
  residual of 4.1 ms, and adding it to the sweep improves the fit by nothing (1.94 to 1.85 ms). On the masked
  task the pass-05 files are the arm's fastest on the panel (5.15 and 4.44 ms against 6.32 and 6.13 in pass 04)
  and its slowest in the grade.
- **So pass 05's masked regression is a regression of the local time**, 26.17 and 23.48 ms against 19.67 to
  22.71 ms in the eight files of passes 01 to 04, and section 3 looks for it there. Pass 05's prediction
  P05-10 said what would follow from files with no slow group on the panel and ratios of 2.8 again: "coverage
  of the range is not what the grade weighs ... and pass 06 takes the open item out". Both files ended with no
  slow group (lowest group 2.14 times the plain file) at ratios of 2.75 and 2.80.
- Causal t1 holds the arm's fastest local file (41.53 ms) at the arm's highest causal ratio (2.54): 2.9% above
  the fit, inside its residual. Its last raise was banked "slower on the range panel: 3.73 vs 3.61 ms"; a later
  session timed the two designs beside each other on the panel and found 3.68 against 3.72 with a band of 0.11
  (e154), so the record does not show that the raise cost anything. I have not tried to infer what the graders'
  sweep holds.

## 2. Earlier predictions

Each prediction of the pass-05 ledger against the pass-05 record (`tools/p04.py`, `tools/p05b.py` and the
readers for the counts).

| id | prediction (short) | pass 05 | verdict |
|---|---|---|---|
| P05-01 | no list strikes a name as "does not apply" without a failed build or a sweep in three trials; in both causal trials a ONCE or NEVER name is swept in the largest gradient routine before minute 60; "if names are placed by rote in every routine and all tie in both causal trials, the placement inside a routine is the model's" | strikes by argument: none that the readers found; instead files built to be refused (causal t2 e148, e153 predicted `passed = False`) and names inserted so that nothing changed (25 of 58 placements in causal t1 s02, 31 of 36 in masked t1 s05 to s08, 26 of 42 in masked t2 s03 to s05). Causal t1: yes (min 26 and 34); causal t2: no (the name that gave 3.99 ms was first put into the largest gradient routine at minute 76.7). Rote placements: causal t1 58 in one session for 0 raises; causal t2 one of 3.99 ms | first **confirmed** by the letter and **refuted** in substance: the rule produced a new form of compliance; second **half**; the conditional **half triggered** |
| P05-02 | all routines taken out by minute 45 in three trials; no notes file ends naming as largest a part the cuts do not show; one-value setting candidates after minute 60 under 15 a trial; no "closed" on a second build that is the first again | the floor at minute 1.9, 1.8, 3.3 and 5.6, on the plain file or the first draft; cuts of the player's own routines at minute 76 (causal t1), 42 (causal t2), 6 (masked t1, with the largest part "by subtraction" on a floor 2.2 ms too high until minute 54) and 5 (masked t2). Settings after minute 60: 3 to 7 a trial (readers). None found | first **confirmed** by the letter (the floor, not the account); second **confirmed**; third **confirmed**: the retune of settings is gone, and the placements took its place; fourth **confirmed** |
| P05-03 | (rejected) "if misses beyond three bands are again followed by a one-line assumed cause and no measurement in three of four trials, the habit is the model's" | four of four: twelve misses of 1 to 20 ms in causal t1 s02 with no probe; eight of 2 to 7.6 ms in causal t2 s03 to s08 ("a probe would settle it" at four stops, never bought); six in masked t1 s05 to s08 "Assumed cause, not probed"; six of 5 to 18 ms in masked t2 s01 | **triggered**: level 5 (P06-20) |
| P05-04 | `kmenu` before minute 40 in three trials; in each causal trial half of the ONCE lines followed by a sweep elsewhere within 30 minutes; one raise per task whose `--because` names a line of it; "if a trial sweeps more than 40 placements for no raise, the list has become this pass's retune and pass 06 caps it at the largest routine" | first runs at minute 19.2, 18.0, 32.4 and 32.4; yes; causal t2 e102, e108, masked t2 e82. Placements: 58 in causal t1 after minute 46 for 0 raises; 61 in masked t1 after minute 39 for +0.14 ms; 42 in masked t2 after minute 77 for 0 | first three **confirmed**; the risk **occurred** in three trials: P06-03 caps it |
| P05-05 | no reader finds the expectations sentence false; the share of raises it counts as unforeseen under half | none did; 3 of 10, 3 of 15, 4 of 14 and 3 of 11 | **confirmed** |
| P05-06 | "the floor is unknown" answered within ten actions in three trials; a rise of the price of a sweep named by the player within two sessions | the item was never printed (the brief asks for the floor first, and it was taken in the first six minutes of all four); THE PRICE ROSE fired in three trials on nothing but which routine the newest candidates had edited (sweeps of 17 to 19 s after a host-side edit, 25 to 31 s after an edit of a gradient routine), stood in 15, 25 and 26 gate notes, and no player found a cause | first **moot**; second **refuted**: a false alarm (P06-04) |
| P05-07 | no open item unchanged in more than ten consecutive gate messages; no item naming an experiment already combined, rebuilt or banked; one second build per task banked | one first build named in 31 messages of masked t1 after exp 053 and exp 086 had rebuilt it; another in 21 blocks of causal t2 after its rebuild; three combined ties in 8 notes of causal t1; "slower on the range panel" in 23 notes of causal t1, on a panel that is one group. Second builds banked: causal t1 e59, causal t2 e23, masked t2 e52 | first two **refuted**; third **confirmed** |
| P05-08 | (rejected) one-value setting candidates after minute 60 under 15 a trial | 3 to 7 | **confirmed**; not built |
| P05-09 | (rejected) no notes file gives a part a share without the floor subtracted | none | **confirmed**; not built |
| P05-10 | both masked trials buy `PROFILE by=range` before minute 45; at the end one has no group under 1.5 times the plain file; "if both end with no slow group and both ratios are again 2.8 or more, coverage of the range is not what the grade weighs ... and pass 06 takes the open item out" | minute 32.2 and 21.9; both (2.14 times the lowest); ratios 2.75 and 2.80, and the two worst masked grades since pass 02 | first two **confirmed**; the conditional **met**: P06-04, P06-10 |
| P05-11 | no `--because` names the gate's note as the source of a one-setting sweep; half of the blocks answered with a paid action are followed by `kstart next` or an open item; text-only answers under a third outside the last window; the risk: "a player that answers `kstart next` with a list and no sweep" | none; yes; 36%, 38%, 9% and 6%; the risk in a worse form: `kstart next` 18 to 31 times a trial, 20 to 31 lenses handed out, no list written for most | first two **confirmed**; third **refuted** on the causal task; the risk **occurred**: P06-08 |
| P05-12 | `kstart next` in the first session before minute 40 in three trials, with a raise after it in two; no SETTINGS session sweeps more than three values without a grid; "if first sessions answer the gate with text and are released as before, the lens inside the session bought nothing" | minute 21.7, 9.2, 24.5 and 23.6; raises after it in two (causal t2 +3.29 ms in 2.6 minutes, causal t1 +0.19); grids used; the first sessions were released at minute 46, 41, 39 and 33 | first two **confirmed**; the lens inside the session paid once and was otherwise spent |
| P05-13 | every first session takes its routines out before its tenth candidate in three trials; `kmenu` before the first grid of settings in two; first paid action within one minute | the floor yes, the player's own routines in the two masked trials only; settings came first in all four (a grid probe and five setting sweeps, three setting probes, thirteen one-value sweeps, three sweeps); 0.5 minutes in all four | first **half**; second **refuted**; third **confirmed** |
| P05-14 | no tie carries a panel run without a `cases=range` before it; `NEW BEST by range` once on the masked task | none; masked t2 e26 | **confirmed** |
| P05-15 | (rejected) the last sessions buy sweeps under the hold; runner clock unused under three minutes; "if a raise is banked in the last four minutes, the hold paid for itself" | 71, 56, 61 and 164 s unused; masked t1 e180, +0.14 ms, 3.6 minutes before the runner's end | **confirmed**; the hold paid 0.14 ms once |
| P05-16 | (rejected) sessions after the first last a median of seven minutes and no trial has more than nine; "if the masked trials again run five or more sessions in their last twenty minutes, pass 06 widens the window" | medians 4.6, 3.3, 11.3 and 14.3 minutes; 8, 8, 8 and 5 sessions; the masked trials ran three and two sessions in their last twenty minutes, the causal trials six each | **refuted** on the causal task; the conditional as worded **not met** (P06-13) |
| P05-17 | (rejected) both causal trials end at or below 43.5 ms; "if both hold every ONCE and NEVER name measured in their largest routines and still end between 43.3 and 45 ms, ... the cold session is what pass 06 builds" | 41.53 and 44.16 ms | **half**; the conditional half met: answered with a reading, not a session (P06-08) |
| P05-18 | (rejected) no banked file invalid; raises of under twice their band under a quarter of all raises | none invalid; 1 of 10, 4 of 15, 2 of 14 and 1 of 11 | **confirmed** but for causal t2 (27%) |
| P05-19 | (rejected) no player reports that it could not read the tool's source; hook refusals under ten a trial | none; 10, 8, 8 and 6, three of them false readings of `.assay` in a `sed` | **confirmed** at the limit |
| P05-20 | (rejected) both masked trials buy the range reading before minute 45 | yes | **confirmed** |
| P05-21 | (rejected) no reader finds a slow path that `PROFILE by=range` ran and did not show | none; one reader notes that the panel holds four cases of thirteen at the head dimension that is 84% of the sweep | **confirmed** |
| P05-22 | (no change) the masked ratios again spread over more than 10% and the panel's total again does not order them | 2.75 and 2.80; the panel orders the two files as the grade does | **refuted** twice over, and beside the point: both grades fell |
| P05-23 | three notes files hold an ACCOUNT that starts from the floor with its event; no "does not apply" under Verified without an event | four of four; none | **confirmed** |
| P05-24 | (rejected) the notes are again 20 to 30 thousand characters with a Plan that is a log | 24.0, 23.0, 30.7 and 21.8 thousand; Plans of 33, 7, 59 and 99 lines, most citing an event | **confirmed** |
| P05-25 | (no change) no trial reaches the cap of states; every probe carries a number | none; yes. Not predicted: a part taken out could not be predicted at all (`STATE_UNKNOWN` for `cut_ms`, causal t2 s02:L52) | **confirmed**; P06-17 |
| P05-26 | no candidate of 15 changed lines or more raises the best after minute 70 in three trials | none in four (one such candidate a trial after minute 60) | **confirmed** |
| P05-27 | signed predictions of gain hold less than half the time; one raise per task predicted at zero or below; one name swept in the same routine of both trials of a task that wins in one only | 3 of 7, 5 of 23, 6 of 14 and 7 of 13; causal t2 e108 (`0 ± 0.4`, +3.99), masked t2 e68 (`-0.5 ± 1.0`, +2.63); the compiler hint that gave 3.99 ms in causal t2's largest gradient routine tied in causal t1's (six hint placements, five ties and a loss) | **confirmed** but for masked t2's 54% |

Seventeen of the pass-05 predictions held as written. The four that failed are the four mechanisms pass 05 was
built around: the ledger by routine, the open items that clear themselves, the lens inside the session, and
the price line.

## 3. Per trial

Minutes are since launch. A plain full sweep cost 17 to 31 s, a NEW BEST action about a minute.

### kernel-causal-attention t1 (graded 105.5 ms, 91.3%, reward 0.138; local 41.53 ms; 8 sessions, 176 paid actions)

- **What went right.** The arm's fastest causal file, all of it banked in the first session: 59.99 to 41.48 ms
  by minute 42.4. 14.97 of those 18.5 ms came in the first 18 minutes from the player's own reading of its
  file, with no lens, ledger, gate or cut involved (a per-row reduction moved into a compiled routine, +4.31;
  masks kept only where the statement makes them necessary, +10.04, found by re-reading the file after four
  setting losses of 6 to 10 ms). The harness added about 3.5 ms: two names taken from `kmenu` at sight
  (+0.94), two NEVER names measured only after the gate's first block (+0.86), and a second build of a
  construction that had tied at minute 25, bought on the gate's "first builds" item at the last stop before a
  release (e59, +1.27: "a larger rewrite, and its expected gain is small", written in 0.4 minutes once handed
  back). By size: ten structural builds bought 16.5 ms, 32 one-setting sweeps 0.19 ms (reader `causal-t1-A`).
- **Break 1: the ledger worked as a queue (minute 46 to 90).** Session 2 was handed THE MENU: 76 paid actions in
  44 minutes, 58 of them placements of 19 names in three routines, 0 raises. 25 were insertions that change
  no value ("its value is unused by the branches, so the expected result is a tie; it is measured as the
  placement the lens names", e95); 15 changed the width or sign of one offset; a name the player had skipped
  as having "no natural place" was built in an artificial form after the gate's "only a refusal by the build
  or the check says 'does not apply'" (e138 -1.52, e141 -0.55). The ledger refilled itself: 22 entries at
  minute 46.1, 30 at 61.6 after 28 actions. Two docstrings were opened for 21 names; the one that was read
  did not change the placement (an unrolling mark on a loop the player called "one trip", -8.57 ms).
- **Break 2: the account after the menu.** No routine of the player's own file was taken out before minute 76
  (e122 to e124: the largest gradient routine 11.8 of 23.2 ms above the floor). The account then steered two
  candidates. The structural belief of the first session ("the backward recomputes [its intermediate
  results] in two kernels ... No atomics in the language, so no fused dq") stood under Assumed to the end and
  was never tested by a build.
- **Break 3: surprises unfollowed.** Twelve results of session 2 missed by 1 to 20 ms (three setting values on
  the fused routine: -13.68, -19.82, -8.16) and no probe followed any of them. 0 of 55 gain predictions of
  session 1 had a band that excludes zero.
- **Break 4: the end.** Six sessions in the last 26 minutes, 33 paid actions, 0 raises. Each read the brief
  (37 thousand characters with the statement) and 76 to 137 thousand characters of tool results before its
  first action, worked 2 to 4 minutes on a lens in its third to sixth issue ("one this run has not used yet"),
  and was released. All 62 item slots of their 31 gate notes named things the record had answered: "slower on
  the range panel ... `PROFILE by=range` shows on which group" in 23 notes (the causal panel is one group; it
  was bought four more times and read 1.41 to 1.42 each time), a KEPT line no placement could clear in 22,
  three ties already combined in 8, first builds already rebuilt in 9, and "something in the file makes every
  later experiment that much dearer. Find what" in 25. Session 6 rebutted the note item by item and was right.
  The last session answered 14 blocks in 27 seconds with text.
- **Cost.** 1.3 points above the band's foot. What 74 minutes of other work would have bought the record
  cannot say; the one large idea in the notes was never built.

### kernel-causal-attention t2 (graded 110.9 ms, 86.8%, reward 0; local 44.16 ms; 8 sessions, 161 paid actions)

- **What went right.** `kstart next` at minute 9.2 (LINE BY LINE) bought +3.29 ms in 2.6 minutes. Session 2's
  best minutes (51 to 64) were the player's own: `PROFILE by=range` told it nothing, so it wrote a probe by
  shape, found its own mistake in it in 0.2 minutes, split forward from backward, ran a grid and banked +1.24,
  then +0.50 and +0.40 by the same route. And e108.
- **Break 1: 3.99 ms waited 58 minutes behind "small".** Two one-line facts for the compiler in the largest
  gradient routine, through a name `kmenu` printed under NEVER in all five of its prints of session 1 from
  minute 17.9. The player took both of that name's neighbours in the list and five other names, and wrote in
  the Plan at 27.6: "hints for [two of the smallest parts] (not measured; small)". Session 2 reached THE MENU
  as its sixth lens at minute 67.4, the lens put re-placements before names never tried, and the sweep came at
  76.7 on the gate's line "16 names ... were in no measured file. One placement per sweep, the largest routine
  first", predicted `0 ± 0.4`. With it at minute 30 the trial has 47 more minutes on a file 4 ms faster; at
  the fit of section 1, 51.12 - 3.99 at minute 31 is pass 04's level at that minute.
- **Break 2: the win read backwards.** The brief asks for a win's lines to be swept apart, and the player did
  it (e109: the banked file minus one of the two facts). It swept 44.30 against the new best's 44.41, a tie,
  so the fact left in carries the gain. The prediction had been `gain = 3.5 ± 1.5`, written against the old
  best; the notes say "the start_m assume alone TIE +0.10 (e109); the batch-head assume is the gain"
  (Verified, s02:L556). Every follow-up, in four sessions, carried the dead line to the other routines (e110,
  e111, e112, e121, e155: five ties); the live kind of fact was never placed in the other two routines, which
  the last account puts at 9.45 and 10.50 ms.
- **Break 3: a probe misread, and its lesson filed as a rule.** At minute 13.6 a four-way probe printed its
  numbers in an order the player misattributed, the wrong setting was swept (-4.89 for a predicted +1.5), and
  "the probe on one shape does not carry to the sweep" went under Verified, where it stands in the final
  notes. The setting the probe had favoured was banked 40 and 47 minutes later (+1.23, +0.50).
- **Break 4: the lens deck burned.** Eight `kstart next` in the first 40 minutes, no list written for any, one
  to four candidates each; only the first raised the best. Session 2 therefore started at the fourth lens.
- **Break 5: the end.** Six sessions in 26 minutes, 34 paid actions, 0 raises; 18 of them ledger placements,
  five strict re-buys; five files built to be refused so that "does not apply" would be the world's (e148,
  e153, e154, e156, e157).
- **Cost.** 3.2 points below the band. Breaks 1 and 2 together are the trial: the gain existed from minute 18
  and its follow-up was never bought.

### kernel-masked-attention t1 (graded 71.96 ms, 70.9%, reward 0; local 26.17 ms; 8 sessions, 184 paid actions)

- **What went right.** Cuts used as leads in the first session: about 5.4 ms of its gains trace to a `cut_ms`
  reading (a part computed in one routine stored and reused by another, +3.10; per-call host work removed,
  +4.70 after one cut). A name from the Plan, "small" since minute 18.6, gave +2.90 within two minutes of the
  gate's first block.
- **Break 1: the first draft, never questioned.** Banked at minute 5.7 at 40.81 ms (pass 04's masked drafts:
  30.3 ms, and 41.9 after one fix at minute 7). It reduces the whole mask on the host at every call, walks
  every tile in every routine, and loads and applies the mask element by element on every active tile. The
  player had read how the tool builds the mask at minute 0.2 and wrote "Tile [...] divides both block widths"
  (s01:L78); it never used the fact that a tile aligned with the blocks is uniform. Pass 04's files take one
  sample per aligned tile and read no mask inside a routine (in pass 04 masked t2 that was 2.2 ms from one
  lens item). 55% of this session's gains (7.40 ms) removed per-call host work the draft had introduced. The
  mask reads inside the routines were never taken out as a part, in any session; a build that read the mask on
  every tile lost 14 ms and was filed as "loses to the host map". The design also has no path of its own for
  the inputs the built-in list lacks: it pads them, which fits pass 05's new brief ("a path that hands some
  inputs ... to the plain library call is as slow there as if you had written nothing") and costs nothing
  measurable on the sweep (three ties). No quote links the draft to that sentence; both pass-04 drafts had a
  fallback, and this one is the only draft of four passes that is input-agnostic from its first line.
- **Break 2: 90 candidates, nothing banked from minute 34 to 90.** Sessions 2 to 4: 70 paid actions, 25 of
  them placements (at least 11 identities: "the placement is the menu's requirement, not a prediction of
  gain", e68), 14 lens hand-outs in 42 minutes with LINE BY LINE given 1.7 and 0.9 minutes and no list. The
  account was taken in session 3 (floor 6.63, the largest gradient routine 9.48 of about 20 ms of work) and
  then spent on the two smallest parts. One half-precision change gave +0.11 to +0.14 on six sweeps and could
  not be banked against a band of 0.20 to 0.34.
- **Break 3: the same reading, done with a list, paid.** Session 5 took LINE BY LINE on its fourth hand-out
  and wrote a 16-line file: +0.49 and +0.45, the trial's only real raises after minute 34. The item that gave
  +0.45 had been marked "needed" by session 2 at minute 50.6, in its head.
- **Break 4: the last third.** 36 of 61 actions after minute 82 were placements, 31 of them same-value
  rewrites; 24 followed a gate block. The note's `kmenu` count went 24, 57, 36. One first build stood in the
  note from minute 32 to 116.
- **Cost.** 19 points below the band, almost all of it in break 1: at 2.78 times the local time the band
  needs about 20.4 ms, and no candidate after minute 6 changed how the mask is used.

### kernel-masked-attention t2 (graded 65.62 ms, 77.8%, reward 0; local 23.48 ms; 5 sessions, 169 paid actions)

- **What went right.** The floor and three cuts within 90 seconds of the first banking led to +8.03 ms at
  minute 10 (predicted `9 ± 5`: one of the few signed predictions that held). Session 2: +5.71 ms in 33
  minutes from an account with event ids that adds up (28.30 against 28.26): a result computed in both
  gradient routines stored by one and read by the other (+1.25, the player's own diagnosis from the account),
  the largest loop rewritten in the other orientation (+2.63, from LINE BY LINE on the routine the cut named
  largest, predicted `-0.5 ± 1.0`), and two follow-ups (+1.29, +0.54).
- **Break 1: all of that was available in session 1.** "Backward: fuse [the two gradient routines] into one
  pass ... to drop the second recompute" stood in the Plan at minute 6.7 and was deleted at 18.8 with no
  experiment number. LINE BY LINE was handed at 23.6 and got 2.1 minutes, no list and one item; "The design is
  at a local optimum for these tile sizes" (Plan, 23.5); first stop at 28.2 with 89 minutes left. The same
  lens, written down, found 3.9 ms 29 minutes later. Minutes 16.3 to 33.2: 22 paid actions, 0 ms on the sweep.
- **Break 2: the range.** `PROFILE by=range` at minute 21.2 named one group (three panel cases at head
  dimensions the built-in list lacks, 1.17 times the plain file); one edit repaired it and was banked by range
  at -0.05 ms on the sweep. Then session 2 was handed THE PATHS on a reading that already said "no group is
  left at the plain file's speed": 15 actions and 8.9 minutes on the range, six more head dimensions moved
  onto the player's own routines, 0 ms on the sweep, at most 0.17 ms on the panel, 54 more lines and every
  load in two forms. The gate then named "a file with no slow group ... (exp 090)" in six blocks; it was the
  banked file's own predecessor, and it was bought three times.
- **Break 3: after minute 66.** 87 paid actions for one raise of +0.28 (the third sweep of a near-band tie,
  bought on the player's own judgement). 42 placements in 22 minutes, 26 of them synonyms, integer-type
  changes or added work ("a cost placement, not a candidate: the value is unchanged", -2.61); one name refused
  by the build three times for the same reason. Nothing was named for the 13 longest cases (68% of the sweep)
  or for the floor (37%). The trial was ended by the host ("A hook blocked the turn from ending 9 consecutive
  times") with 2.8 minutes of the runner's clock unused.
- **Cost.** 12 points below the band. Compaction of the active tiles, which pass 04's best masked file has,
  is never named in this trial.

### Against the controls

The controls stopped by their own judgement after 2 to 9 minutes (55 to 79% of best, no reward). **Where the
harness helped:** the clock and the banked best (55 bankings, 0 invalid, 0 unconfirmed); parts taken out as
leads (about 5 ms in each masked first session); LINE BY LINE when it was written down; the gate's first item,
"whatever you have named and not measured" (masked t1 +2.90, causal t1 +0.86, causal t2 +0.53) and its
first-builds item once (causal t1 +1.27); the NEVER line of the ledger (causal t2 +3.99; first placements of a
name raised the best 3 times in 13 in that session). **Where it cost:** the ledger by routine (about 73, 52,
69 and 62 placements a trial, a quarter to a third of all paid actions, for about 2 raises in each causal
trial after the first placements and +0.14 and +0.54 ms in the masked ones); the lens rotation (20 to 31
hand-outs); the range reading (20 `PROFILE by=range` in four trials; in masked t2 about 12 minutes and 54
lines of code for nothing the grade weighed); open items no action could clear; the price line; six sessions
in the last 26 minutes of both causal trials, each reading the brief again. **Where it made no difference:**
the supply of constructions, as in every pass; the predictions (77 to 93% of those on new candidates after
minute 40 hold zero in their band, and are graded as held); the notes' Plan.

## 4. Breaks by level

As in the earlier passes, entries on the operator's layer (the prompts, the session policy, the Stop gate, the
lens hand-out), which the RSI paper calls layer 0 and the ledger has no number for, are recorded under level 3
and say so.

### Level 1, the constitution

| break | evidence | repeats |
|---|---|---|
| **"Go through what the world offers place by place ... 'Does not apply' is the world's to say"** was followed to the letter. An enumeration with no bound and no notion of a real trial is a queue: names inserted so that nothing changed, files built to be refused. | causal t1 e95, e138; masked t1 e68, s06:L68; masked t2 e156; causal t2 e148, e153 | 4 of 4 |
| **"That path is then a second debt, of cost"** (and the brief's sentence after it) taught that a design owes speed to inputs no measurement holds. Nothing in the manual says the other half: what the statement promises is to be used. | masked t1's input-agnostic draft, with the mask read element by element (40.8 ms); masked t2's six further head dimensions; no draft of pass 05 exploits the mask's block structure from its first line | 2 of 2 masked trials |
| **"The next experiment is of another kind: a different design"** stands in the manual and names no way to get one. | after minute 60: one candidate of 15 lines or more a trial; "no change I can name" (causal t1 s02); "Nothing was named for the 13 longest cases ... or for the floor" (masked t2) | 4 of 4, as in every pass |
| The pass-04 and pass-05 sentences that worked: what you can name is open whatever you expect (the Plan items that paid after a block); start the split from the floor (four of four in six minutes); a second build differs (three banked). | section 2 | 4 of 4 |

### Level 2, the modules

| break | evidence | repeats |
|---|---|---|
| **The coverage ledger's count rose as it was served.** By routine, every placement opens the same name elsewhere; number types and aliases counted as names. | "placements never measured" 24, 39, 57 (masked t1), 8, 28, 54 (masked t2), 22 to 30 entries (causal t1); 26 numeric type names among causal t1's 60 placements | 4 of 4 |
| **Re-placements came before names never tried**, in the ledger's order and the lens's. | causal t2: e99 to e101 before e108; first placements raised 3 times in 13, re-placements once in more than 30 (reader `causal-t2-B`) | 2 of 2 causal trials |
| **Open items that no action clears.** | first builds in 31 and 21 messages; ties already combined in 8; the range panel "slower" in 23 notes on a one-group panel; a KEPT line whose name sits in a wrapper the ledger does not read, 22 notes | 4 of 4 (P05-07 refuted) |
| **The price line fired on nothing.** | three trials, 15 to 26 notes each | 3 of 4 |
| **Nothing says when the cuts are old, or that none of the player's own file exist.** | causal t1: first own cuts at minute 76; masked t1: a floor 2.2 ms too high and the largest part "by subtraction" for 51 minutes; causal t2: an account of the file of minute 31, never remade after 7 ms of gains | 3 of 4 |
| **Nothing reads a split of a win against the new best.** | causal t2 e109 (section 3) | 1 of 4, at the price of the pass's largest lead |
| **Nothing counts the size of the candidates.** 378 of 502 changed three lines or fewer and raised the best 20 times; 45 changed fifteen or more and raised it 16 times. | `tools/p05.py`, `runs.tsv` | 4 of 4 |
| What a count did well: the NEVER line (3.99 ms), the first-builds line once (1.27 ms), the floor in the status. | sections 2 and 3 | |

### Level 3, the registry, the adapter and the operator's layer

| break | evidence | repeats |
|---|---|---|
| **Operator: `kstart next` hands the next lens on request, and the gate's note ends with it.** A reading became the answer to a block. | 31, 27, 24 and 20 hand-outs; LINE BY LINE in 36 s (masked t1), 2.1 min (masked t2), no list in either; every later hand-out said "one this run has not used yet"; four to six full rotations | 4 of 4 |
| **Operator: every lens makes a list of few-line candidates.** | the candidate sizes above; "No candidate above line level after minute 62" (reader `masked-t1-C`) | 4 of 4 |
| **Operator: the brief's order of work put the rote step before the account** and called it the one that "has paid more than any reasoning". | causal t1 s02: the menu from minute 46, the cuts at 76 | 4 of 4 |
| **The brief's "second debt, of speed"** and the open item for `PROFILE by=range`. | masked t2 s02: 8.9 minutes on a clean reading; 20 readings in four trials; on the causal task the reading can only print one group and was bought 11 times | 4 of 4 |
| **Operator: the release after three blocks, late.** Six sessions in 26 minutes on the causal task, each reading the brief; the only session that understood the design was released at minute 46 (causal t1). | readers `causal-t1-C`, `causal-t2-C` | 2 of 4; "session length did not hold the best at 41.53; the candidate pool did" (reader `causal-t1-C`, with session 2 as the control: one 44-minute context, 76 actions, 0 raises) |
| Operator: THE LAST MINUTES lens names a `kmenu` ONCE placement as its first item and tells the player not to sweep a file the record holds, which is what banked the one late raise of masked t2 (the third sweep of a near-band tie). | masked t1 s07, s08; masked t2 e115 | 2 of 4 |
| A part taken out cannot be predicted: `cut_ms` is no declared state. | causal t2 s02:L52 `STATE_UNKNOWN` | 4 of 4 by construction |
| The band moved between 0.08 and 0.34 ms inside one trial, and a gain of 0.13 repeated on six sweeps of different files stayed a tie. | masked t1 e103 to e119 | 1 of 4; at most 0.14 ms |
| Hook refusals of a `sed` that does not name `.assay`. | 3 in causal t2, 1 in masked t1 | seconds each |

### Level 4, the addressable states

| break | evidence | repeats |
|---|---|---|
| **A structural idea left the Plan unmeasured**, or stood under Assumed for the whole run. | masked t2: "fuse ... to drop the second recompute", in the Plan at 6.7, deleted at 18.8, worth 1.25 ms at minute 42.6; causal t1: "No atomics in the language, so no fused dq", Assumed from session 1 to the end, never built | 2 of 4 |
| **A wrong line under Verified, inherited.** | causal t2: "the batch-head assume is the gain" (it is the other one); "the probe on one shape does not carry to the sweep" (the probe was misread) | 1 of 4, twice |
| **The account is a state the player never predicted.** Where the time goes was written from subtraction and belief, and no cut carried a number in advance. | masked t1: "~17 ms by subtraction" against 9.48 measured; causal t2: cuts that sum to 37.4 ms against 26.2 of work, never redone | 3 of 4 |
| **Predictions that test nothing.** | 93%, 77%, 88% and 89% of the predictions on new candidates after minute 40 hold zero in their band | 4 of 4, as in passes 03 and 04 |
| The Plan is a log (33, 7, 59 and 99 lines); stale lines seeded two re-buys. | causal t1 s03, masked t1 s06 | 2 of 4 |

As in every pass, this layer is where the break sits and seldom where the lever is. The one lever this pass
finds here is small and concrete: make the account a declared reading, so that it is predicted and graded
like everything else the player believes.

### Level 5, the model

| break | evidence | repeats |
|---|---|---|
| **The first draft.** One design family per trial, fixed in its first five minutes; the difference between a draft at 30 ms and one at 41 ms was not recovered by 110 minutes of work. | masked t1; all 24 trials of six passes | 4 of 4 |
| **No second structural idea.** | one candidate of 15 lines or more a trial after minute 60, none a raise (P05-26 confirmed) | 4 of 4 |
| **Surprises are reverted, not followed.** A one-line edit that loses 8 to 20 ms shows a line the routine's speed hangs on; none was probed. | causal t1 e70, e128, e129; causal t2 e20, e42, e46, e47; masked t1 e79, e94 | 4 of 4 (P05-03's conditional: the habit is the model's) |
| **A result read against the wrong baseline.** | causal t2 e109 | 1 of 4 |
| **It judges a name without reading it**, and says it read. | docstrings opened for 2 of 21, 0 of 20, 1 of 25 and 1 of 42 placed names; "(read: ...)" in `--because` texts with no read in the record | 4 of 4 |
| "Too large for the time left" at 20, 12.8, 9.8 and 5.9 minutes, for builds that took seconds once handed back. | causal t1 s06, s07; causal t2 s03; masked t2 s03 | 3 of 4 |
| Ending the turn to report. | first stops at minute 30.8, 27.8, 32.4 and 28.2, with 85 to 90 minutes left | 4 of 4 |

The first two rows are the limit, and they are the score. What the harness can do about them is indirect:
ask for the statement's promises before the draft, and ask a fresh reader for another way to do the largest
part once the account is fresh. Whether this player can answer is what pass 06 measures.

**What repeats across passes.** Five passes, five rules meant to get something measured, five queues: the
retune of settings (pass 01), the candidate made to lose (02), the measurement by rote (03), the list written
to be struck (04), the name placed where it changes nothing (05). Each time the analysis moved a judgement
from the player to a count, and each time the player served the count. The RSI paper met the same thing
("block-mode demands ... produced compliance in form, not in content") and ended by closing exits rather than
adding demands. Pass 06 follows it: every count it keeps is bounded and falls when served, and the only new
demand is for one thing a count can see and a queue cannot fake cheaply, a build of fifteen lines.

## 5. Proposals

Every entry of the ledger (`PROPOSALS.json`, which holds the full text, the evidence and what each test
showed). Level 3 entries marked (op) act on the operator's layer.

What the build and its tests changed or left open (`smoke_notes.md`). The tie note first came out as one
sentence that the receipt cut at 58 characters; it is two short notes now. `kmenu`'s documentation first
described a name by a namesake from another package and by a method instead of the function; it now reads a
group from the one imported package that defines most of it and prefers a documented module-level
definition. The one smoke (masked, 30 minutes) was clean and banked nothing of the player's own, as no smoke
of this arm under that clock has: the eighth state, the brief and the last-minutes prompt met the real
player there; the held readings, the new reading, the NEVER list and the new open items ran on a stand-in tool
through the real ASSAY daemon and on copies of pass-05 records, and meet the real player for the first time in
pass 06. That is the largest thing this build leaves untested, and it is the centre of the pass.

| id | level | status | the change | its prediction for pass 06 |
|---|---|---|---|---|
<!-- proposals:start -->
| P06-01 | 1 | implemented | Constitution: the statement's promises are to be used and what goes beyond them is a debt (the 'debt of cost' is gone); an enumeration is bounded, one real trial each where the total is largest, and an item put in so that nothing changes was not tried; a different design starts from the account and three questions about the largest part. | In pass 06 no session sweeps more than five candidates whose own `--because` says the change leaves every value the same (pass 05: 25, 31 and 26 in three sessions). In both masked trials the first banked implementation of the player's own does not read the mask element by element on tiles that the statement's block structure makes uniform, or the first session removes that by minute 30 (pass 05: never in one trial). If both masked first drafts are again above 38 ms and neither notes file lists the statement's promises before the draft, the sentence did not reach the draft and the lever is not the manual. |
| P06-02 | 1 | rejected | A manual rule, or a refusal in the pack, that a prediction of gain on a changed file must exclude zero. | If pass 06's predictions of `cut` (P06-17), which have no zero to hide in, hold within their band less than half the time in three trials, the player's model of where the time goes is as weak as its model of what a change gains, and a number demanded for `gain` would only be a guess with a sign. |
| P06-03 | 2 | implemented | The coverage ledger's count is bounded: the names no measured file held, number types left out; it only falls. `kmenu` prints each such name with the first lines of its own documentation; ONCE and KEPT are a reading, not a list. | In pass 06 the `kmenu` count in the gate's notes never rises within a trial, and no trial sweeps more than 25 candidates whose `--because` names a `kmenu` line (pass 05: about 73, 52, 69 and 62). In each causal trial every name under NEVER that takes a condition or a fact about a value has been measured in the routine with the largest cut by minute 60 (pass 05: minute 76.7 in one trial, in the wrong routines in the other). At least one raise per task again has a `--because` that names a NEVER name. If the NEVER names are all measured by minute 60 in both causal trials and both again end above 43.4 ms locally, the language's names have no more to give this player and pass 07 takes the reading out of the deck. |
| P06-04 | 2 | implemented | Open items that an action clears: the age of the cuts is new; first builds expire after twenty candidates; the price line needs a doubling over eight sweeps and leaves the gate's note; the range items and 'slower on the panel' are gone. | In pass 06 no open item is printed in more than twelve consecutive gate messages of one trial, and no reader finds an item that names something the record had already answered (pass 05: four kinds, 8 to 31 messages each). THE PRICE ROSE is printed in no trial unless a sweep's median time doubled. Every trial holds cuts of the player's own routines by minute 30 and again after its third raise following them (pass 05: minute 76 in one trial; never remade in another). If the account item is answered with one cut of the smallest routine to clear it, in two trials, the item is the next thing served for its own sake and pass 07 asks for the largest. |
| P06-05 | 2 | implemented | The status says when a row of ten small candidates has stopped raising the best, and what kind of candidate comes next. | In pass 06 each trial sweeps at least four candidates of 15 changed lines or more after minute 45 (pass 05: 1 to 3), and at least one of them per task is banked or is followed by a second build of itself. If the line is printed in more than twenty statuses of a trial and that trial still sweeps fewer than three such candidates after minute 45, the sentence is one more advisory read as noise, as the RSI paper found of `wall_spend`. |
| P06-06 | 2 | implemented | A tie a few lines from the new best, just after a large raise, says in its receipt which lines did not win. | In pass 06, wherever a raise of four bands or more is followed within eight candidates by a file one to three lines from the new best that ties, no notes file names those lines as what won. One trial of four showed the break, so the note may fire in none; if it fires and the notes still name the tied lines as the gain, the misreading is the model's (level 5) and no receipt will mend it. |
| P06-07 | 2 | rejected | A module in block mode that demands a probe of the changed part, or a named cause with an event, after a candidate of three lines or fewer misses its prediction by more than ten bands. | With one more sentence in the brief ('a one-line edit that loses several milliseconds has shown you a line the routine's speed hangs on') at most one such miss per trial is followed by a probe or a cut within three actions in pass 06, as in pass 05; the count is what P06-20 records as the model's. |
| P06-22 | 2 | rejected | Let the player name what a cut removed (`part=NAME` on the action) and compute the account in code. | With `cut` a declared state (P06-17) at least half of the cuts of pass 06 carry a predicted number, and no notes file ends with an account whose parts sum to more than 1.2 times the work above the floor. If two do, pass 07 computes the account. |
| P06-08 | 3 | implemented | (op) A reading stays in hand until the record shows it was worked; `kstart next` says what is missing. Five readings; the third is new: another way to do the largest part, built as fifteen lines or more. The paths and every-call readings are gone. | In pass 06 no trial has more than nine readings handed out (pass 05: 20 to 31), and every LINE BY LINE hand-out is followed by a file of six lines or more in work/ before the next reading is handed. ANOTHER WAY TO DO THE LARGEST PART is handed in every trial by minute 75, and in at least two trials a candidate of 15 changed lines or more swept under it is banked or loses by under a twentieth of the banked time. The form of compliance to watch: a file of three one-line 'answers' and a build of fifteen lines that moves code without changing what is computed; if the large candidates under this reading tie within the band in three trials, the reading was served and not answered, and the supply of designs is the model's (P06-19). |
| P06-09 | 3 | implemented | (op) The gate's note ends with the reading in hand, not with 'the next lens'; no price line; its open items are ones an action clears. | In pass 06 the share of gate blocks that are followed, before the next stop, by a `kstart next` and no paid action is under a tenth (pass 05: three in a row in one first session). At least one raise per task again follows a block within three paid actions, from the note's first item or from the NEVER line. Blocks answered with text only stay under a third outside the last window in every trial (pass 05: 36%, 38%, 9% and 6%). |
| P06-10 | 3 | implemented | (op) The brief: what the statement promises is yours to use, asked before the draft; the account before the rote step; a larger build when small changes stop paying; the range reading, the 'debt of speed' and 'rote work' are out. | In pass 06 both masked first sessions write down what the statement and the input maker promise about the mask before or within five minutes of their first own sweep, and both masked files are at or below 25 ms locally by minute 45 (pass 05: 27.3 and 28.2; pass 04: 23.7 and 25.8). No trial buys `PROFILE by=range` more than once. First paid action within one minute, as before. If both masked trials end above 23 ms locally again, the brief's sentence did not change the draft, and what is left to try on the first design is a second draft by a fresh session (P06-13). |
| P06-11 | 3 | implemented | (op) A session that starts in the last twelve minutes reads nothing but `kstart`. | In pass 06 no session that starts with under twelve minutes on the clock reads BRIEF.md, and such a session's first paid action comes within 25 s of its start (pass 05: 19 to 34 s after a full read). |
| P06-12 | 3 | rejected | Take the range reading by groups, the banking by range and the panel's veto out of the world script. | No pass-06 file is banked by range more than once a trial, and no banked file fails the graders' checks (valid = 1 in all four): the panel's check at banking is what the code is kept for. |
| P06-13 | 3 | rejected | Another session policy: no release (the session is held to the clock), a wider window in which no fresh session starts, or a cold-start session that writes a second design without reading the first. | With a reading in hand that a fresh session inherits (P06-08) the sessions after the first last a median of at least six minutes in every trial of pass 06 and no trial runs more than four sessions in its last twenty minutes. If the causal trials again run six, pass 07 widens the last-start window to ten minutes; and if both masked trials end above 23 ms locally with ANOTHER WAY handed and served, pass 07 builds the cold session with a lane of its own. |
| P06-14 | 3 | rejected | Rank by the sweep and the panel together, or refuse a raise that is slower on the panel beyond its band. | The pass-06 causal files' graded times lie within 3% of 2.47 times their local time, as the eight before them do. If a file banked slower on the panel by more than 3% is graded more than 4% above that line, pass 07 looks at the rule again. |
| P06-15 | 3 | rejected | A steadier estimate of the spread, or a rule that sweeps a near-band tie three times. | Raises of under twice their band are under a quarter of all raises in every trial of pass 06 (pass 05: 1 of 10, 4 of 15, 2 of 14, 1 of 11), and THE LAST MINUTES' first item (a second sweep of a tie above zero) banks at most 0.3 ms a trial. |
| P06-16 | 3 | rejected | Narrow the hook's path rule. | Hook refusals stay at ten a trial or fewer in pass 06 and cost seconds each. |
| P06-21 | 3 | no_change | No change. | No banked file of pass 06 is graded invalid, and every paid action is predicted and gated (the audit). |
| P06-17 | 4 | implemented | The player declares an eighth reading, the cut, and predicts every part it takes out: the account becomes a graded belief. | In pass 06 at least half of the timed wrong files of each trial carry a prediction of `cut` with a number, and in at least two trials a cut that missed its band by more than half is followed within five actions by a candidate aimed at the part the cut showed larger. If `cut` is predicted and the next candidates go where they went before, the account is read and not used, as in causal t1 of pass 05. |
| P06-18 | 4 | rejected | A notes contract in code: a Plan kept by the harness, or a check that a Plan line leaves only with an experiment number. | The notes of pass 06 are again 20 to 30 thousand characters with a Plan that is a log in most trials; the structural ideas named in a first session are built under the third reading or under the gate's first item in at least two trials, whatever the Plan holds. |
| P06-19 | 5 | out_of_scope | None in the harness beyond the two questions of P06-08 and P06-10: the supply of constructions is the model's. | In pass 06 the banked design of each trial is again the family of its first draft, and the spread between the two trials of a task at minute 15 (pass 05: 53.9 against 45.8 ms causal, 38.1 against 29.4 masked) is again larger than anything the second hour buys. |
| P06-20 | 5 | out_of_scope | None: `kmenu` now prints the documentation so that not reading it takes an effort, and the receipt reads one split for the player (P06-03, P06-06); the habit itself is the model's. | In pass 06 the player's signed predictions of gain again hold less than half the time in three trials, and at least one raise per task is again a candidate whose gain it predicted at zero or below. |
<!-- proposals:end -->

22 entries: 10 implemented, 9 rejected, 2 out_of_scope, 1 no_change.

## 6. Limits

**What the harness cannot fix (level 5).**

- The first draft and the second idea. In twenty-four trials of six passes each trial's design was one family,
  fixed in its first minutes, and no pass has moved that. Pass 06 puts two questions where they can act: what
  the statement promises, before the draft; and three ways for the largest part to do less work, once the
  account is fresh. Both are questions. If the answers are again one-line edits, the reading has become the
  sixth queue, and its own test (a build of fifteen lines) will show that it was served with a build made to
  be counted.
- The model of the compiled loop. The player cannot say beforehand what a change gains (signed predictions
  held 3 of 7, 5 of 23, 6 of 14 and 7 of 13 times), does not follow a surprise, and read its one decisive
  split backwards. Pass 06 writes the reading of such a split into the receipt; it cannot make the player
  build on it.
- Compliance in form. See the end of section 4.

**What the harness cannot see.**

- The graders' sweep. The grade is 2.47 and 2.78 times the local time with residuals of 2 and 5 percent, and
  one masked file in eleven sits 12 percent below its line. No instrument of the pack separates that file
  from the others, and pass 06 has stopped trying: the range reading that was built for it is out of the
  brief, the open items and the lenses.

**What one pass of two trials per task cannot prove.**

- Four trials. Between pass 04 and pass 05 the mean reward went from 0.220 to 0.035 with one trial in the band
  instead of three. The causal trials of the two passes are a point apart in the mean (90.7 and 89.0%); the
  masked ones 14 points. The masked difference is in the first drafts (30.3 and 41.9 ms against 40.8 and
  39.1 ms banked in the first six minutes), and a first draft is one draw of the model: two draws a pass
  cannot say whether pass 05's brief made the drafts slower or the draw did. The record gives a mechanism for
  one of the two (masked t1) and no quote for it.
- No ablation. Pass 05 changed the manual, the ledger, the lenses, the gate's note, the range reading and the
  brief together, and pass 06 changes most of them back or again. The record shows what each mechanism was
  used for; it cannot credit a millisecond of grade to any one of them.
- The attribution is a reading. The readers put the ledger's treadmill at levels 1, 2 and 3, the lens churn at
  3 and 5, the unfollowed surprise at 1, 2 and 5. Where they disagreed the change went to the lever and both
  levels are named.
- The analysis and the next pass share the tasks. Nothing in the pack names a task, a routine or a name of a
  solution: the ledger reads the task's own language file and the installed package's own docstrings at run
  time, and the new reading asks three questions that hold for any routine of any program. But the changes
  were chosen by reading these two tasks' records, and a harness that does well on them is not thereby a
  better harness.
- What pass 06 risks. (1) A reading that stays in hand because the player will not write its list: a fresh
  session then inherits it, and after twelve candidates or twenty minutes it is passed over; the cost is
  bounded, but a trial may end with two readings unseen. (2) The build of fifteen lines made to be counted.
  (3) With the range reading gone, a file that is slow on inputs the built-in list lacks is seen only by the
  panel's total at banking; pass 04 and pass 05 give no sign that the grade weighs it, and one outlier says it
  might. (4) The brief is still 30 thousand characters.
