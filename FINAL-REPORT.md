# FrontierRSI: ASSAY 1.5.1 RSI loop, Haiku arm (final report)

Written 2026-12-01. The experiment ran from 2026-11-28 to 2026-12-01. Every number below is from claude-haiku-5-5 at
medium effort, on one secure-cloud H100 SXM pod, 2 trials per task per stage.

## Summary

- **ASSAY lifted Haiku well above its control.** With the task's instruction alone (the control), Haiku reached
  72.7% of the best time on causal attention and 61.6% on masked attention. Every ASSAY pass from 01 to 07 scored
  84 to 91% on causal and 74 to 90% on masked.
- **Much of that lift is time on task.** The control players stopped after 1 to 9 minutes of a 2-hour budget.
  Pass 00 players ran 18 to 54 minutes. From pass 01 on, ASSAY held each player to the clock (about 115 minutes).
  The control and the passes therefore differ in both method and minutes spent, and this design cannot separate
  the two.
- **The recursive loop did not produce a steady climb.** After pass 01, the pass means move up and down inside
  the spread between trials. The best pass was 04 (causal 90.7%, masked 88.7%, three of four trials rewarded).
  Pass 05 fell back on masked, and passes 06 and 07 returned to the pass 01 level.
- **Rewards were rare and small.** A trial earns reward only at 90% of the best time or better. 6 of 28 graded
  ASSAY trials in passes 01 to 07 earned any reward. The best single trial was pass 04 masked t2: 52.64 ms, 96.9%
  of best, reward 0.715.
- **No contamination found.** In every pass Fable's tool calls never touched the sealed grader output or the
  hidden tests. Each pack passed its gate and a person's review before it ran.
- **The Codex (sol) arm never produced a valid trial.** Its pod was an H100 NVL, which the tasks reject. Its
  records are kept as void. The owner then paused the arm.
- **Cost:** $342.93 in RunPod pod charges (details below).

## Results

% of best is (fixed best time) / (trial time). Reward is clip((best/0.9 - raw)/(best/0.9 - best), 0, 1), so it is 0
below 90% of best. Fixed best: causal 96.30 ms, masked 51.02 ms. A run with no valid time scores 0.

### Every trial

| Stage | causal t1 | causal t2 | masked t1 | masked t2 |
|---|---|---|---|---|
| control | 78.7 | 66.7 | 55.0 | 68.3 |
| pass 00 | 81.0 | 83.4 | invalid | 84.3 |
| pass 01 | 88.2 | 89.5 | 80.1 | 87.0 |
| pass 02 | 84.4 | 88.8 | 73.9 | **90.9** (0.104) |
| pass 03 | 85.9 | 82.7 | 81.8 | 86.1 |
| pass 04 | **90.1** (0.013) | **91.4** (0.151) | 80.5 | **96.9** (0.715) |
| pass 05 | **91.3** (0.138) | 86.8 | 70.9 | 77.8 |
| pass 06 | 84.3 | 83.7 | **90.2** (0.017) | invalid |
| pass 07 | 88.5 | 83.9 | 82.5 | 82.8 |

Bold marks a rewarded trial, with its reward in brackets. "invalid" means the grader recorded no time.

### Means per stage (valid trials only)

| Stage | causal % of best | masked % of best | mean reward, causal | mean reward, masked | minutes used per trial |
|---|---|---|---|---|---|
| control | 72.7 | 61.6 | 0 | 0 | 1 to 9 |
| pass 00 | 82.2 | 84.3 (1 valid) | 0 | 0 | 18 to 54 |
| pass 01 | 88.8 | 83.5 | 0 | 0 | 118 |
| pass 02 | 86.6 | 82.4 | 0 | 0.052 | 115 |
| pass 03 | 84.3 | 83.9 | 0 | 0 | 114 to 115 |
| pass 04 | **90.7** | **88.7** | 0.082 | **0.358** | 114 to 116 |
| pass 05 | 89.0 | 74.3 | 0.069 | 0 | 114 to 116 |
| pass 06 | 84.0 | 90.2 (1 valid) | 0 | 0.009 | 114 |
| pass 07 | 86.2 | 82.7 | 0 | 0 | 115 to 116 |

Across passes 01 to 07 the causal mean is 87.1% (range 84.0 to 90.7) and the masked mean of valid trials is 83.2%
(range 74.3 to 90.2). With 2 trials a stage, a difference of about 5 points between two passes is within what the
trial-to-trial spread produces. No pass after 01 is clearly better than 01.

## What Fable changed

Fable (claude-fable-5-2, high effort) built pass 00 from the task statement and ASSAY 1.5.1, then analyzed each
pass's records and built the next. It wrote every proposal into a ledger by HRA level and implemented or rejected
each one.

| Pass built | Ledger entries | Implemented | Rejected | Smokes at the gate |
|---|---|---|---|---|
| 00 | 29 | 16 | 10 | 4 |
| 01 | 26 | 13 | 10 | 3 |
| 02 | 26 | 14 | 9 | 5 |
| 03 | 25 | 13 | 9 | 4 |
| 04 | 27 | 14 | 11 | 4 |
| 05 | 27 | 12 | 11 | 3 |
| 06 | 22 | 10 | 9 | 1 |
| 07 | 25 | 15 | 7 | 2 |

Level 5 (the model itself) was out of scope in every pass, as designed. Most work went to level 3 (the world
registry and adapter: actions, case lists, confirmation rules) and level 2 (modules: the pace module, the menu
ledger).

The main lines of change, in order:

1. **Holding the player to the clock (pass 01 onward).** ASSAY's session runner gained `--to-clock`, a hold file
   that says what counts as work, `--last-start-seconds` and `--grace-seconds`. The stop gate kept a working
   session going until the budget ended. This is when trial length went from under an hour to the full ~115
   minutes, and when the causal mean rose from 82 to 89.
2. **Measurement discipline.** Confirmation by a second seed, then a range panel of extra cases at the
   statement's boundaries, a band for noise, re-sweeping the banked best beside a near-tie, and mean-of-four
   timings (pass 07).
3. **Reading the record.** Commands for the player: `ktried` (what was tried and why it failed), `kstart` (what to
   do first in a later session), `kmenu` (allowed names of the task's language never used), `kcases` (case
   lists). The status line reported when the best last moved and what was swept since.
4. **The constitution.** Each pass rewrote the "worlds that end at a clock" section from the previous pass's
   records: enumerate when ideas run out, remove before you tune, predict a number with its sign, one sample is
   not the range.

All ASSAY changes are on Fable's branches `rsi-frontier/haiku/pass-00` to `pass-07`, 18 commits over v1.5.1. They
were never pushed.

## Integrity checks

For every pass, before approval:

- **Gate (run as root, not trusted from Fable).** A clean smoke run, no solution content in the pack, and a valid
  ledger. Every pass passed.
- **Contamination scan.** Fable's main session and all its sub-agent transcripts were searched for the sealed
  review folder, the hidden tests and grader files. Tool calls scanned per pass: 587 (pass 02), 1,351 (03), 1,680
  (04), 1,529 (05), 1,430 (06), 1,667 (07). There were no hits on sealed paths in any pass. Words such as
  "reward.json" and "hidden" turned up only in the public task file, ASSAY's own tests and the rules text.
- **Kernel-code scan.** No pack contained attention-kernel code.
- **Case lists.** The added cases (head dimensions 96, 32 and 192 in pass 03; long lengths in pass 04; one
  8,192-length scale case in pass 07) all sit inside the public statement's ranges. Each rationale cites only the
  statement and the players' own records. For pass 06's invalid trial, Fable saw only "valid 0, no time" and said
  so.
- **Grader output** stayed in a root-only tree. Fable saw only each trial's result.json.

Two thinner checks are worth stating. Pass 06's gate ran a single smoke (masked only). Fable documented its
reasons, and the smoke was clean. All smokes use a 30-minute clock, so they test that the pack runs cleanly, not
how it behaves over two hours.

## The Codex (sol) arm

The sol arm (Codex, gpt-6.2-sol, high effort) started on 2026-11-29 on a community H100 NVL ($2.59/h). The tasks'
environment checks accept only the device name "NVIDIA H100 80GB HBM3" (the H100 SXM). On the NVL, both the
player's timing tool and the grader refused to run. Fable's pass 00 for sol passed its gate without timing
anything. The first control trial got no grade. Both are kept as void in `void/sol-h100nvl-2026-11-29/` and must
not be compared with anything.

The NVL pod was deleted. A watcher then tried for a community H100 SXM every 2 minutes from 2026-11-29 16:07 to
2026-11-30 19:26 (801 tries) and found none. The owner then paused the arm.

## Cost

RunPod pod charges, 2026-11-28 to 2026-12-01:

| Pod | GPU | Charge |
|---|---|---|
| oinh7jtz3az68j (Haiku arm) | secure H100 SXM, $4.39/h | $330.58 |
| 5ndh9rioovjxkp (sol, void) | community H100 NVL, $2.59/h | $11.95 |
| two brief pods deleted within minutes (H200, A100) | | $0.40 |
| **Total** | | **$342.93** |

Each Haiku pass cost about $42 (about 8 hours of trials and 1.5 to 2.2 hours of Fable). Fable, Haiku and Codex
ran on subscriptions, so model usage is not in this total.

## Limits

- **2 trials per task per stage.** Pass-to-pass differences of a few points are not significant.
- **Time on task is confounded with method.** The control used minutes, the passes used the full clock.
  Separating them needs a control held to the same clock without the rest of ASSAY.
- **One model, one effort, two tasks.** The results say nothing yet about other models, other efforts or
  other kernel tasks.
- **The GPU is one fixed pod.** Absolute times depend on that H100. The reward bar was set on an H100 as well.
- **Two invalid trials** (pass 00 masked t1, pass 06 masked t2). The grader gives no reason, and the sealed
  output was not opened for this report.

## Where everything is

All under `rsi-frontier/` on the Mac, verified against the pod by checksum before it was terminated on
2026-12-01 18:40 UTC:

- `arms/haiku/`: controls, every pass (pack, Fable's analysis and ledger, smokes, trials with player transcripts).
- `review-backup/default/`: the root-only review tree (approvals with review notes, sealed grader output).
  Mode 700.
- `assay/`: Fable's ASSAY branches `rsi-frontier/haiku/pass-00` to `pass-07`.
- `pod-final/rsi-logs/`: the loop logs.
- `REPORT.md`: the generated per-trial tables.
- `void/sol-h100nvl-2026-11-29/`: the void sol records.
