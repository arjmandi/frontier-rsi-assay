# Smoke tests of pass 01 (working notes; the summary is in ../pack/PACK.md)

## Smoke 1: kernel-masked-attention, 15 min asked, 13.4 min run (00:18:43 to 00:32:08 UTC), pack before commit 1163ac4

Record: ../smoke/kernel-masked-attention-20261129-001842. smoke.json: flags [], model claude-haiku-5-5, effort medium,
25 paid actions, 25 predicted, 22 held, 0 ungated. Journal audit CLEAN. finalize done 95 s before the deadline, the banked
best at the graded path (final.json submission_sha == best.sha).

What worked:
- Confirmation: e2 (dense baseline) 526.91 and 526.92 ms at the two seeds, panel passed, banked "confirmed", 40.7 s for the
  action; e4 (library call) 136.55 and 136.45, banked at 136.5, 30.2 s. price.sweep_s 12.2, price.bank_s 28.8.
- PROFILE: e5 by=length, bought right after the first status that listed it ("The status line asks for a PROFILE split
  first, so I'll buy that before editing the kernel again"): the 13 longest cases are 80% of the sweep. e9 by=head_dim: 90%.
- PROBE: 17 probes (e8, e10 to e25), every one with RESULT readings and a held prediction; five probe states declared.
  No Python interpreter was started from the shell (0 such commands in activity.jsonl), so the deny pattern never fired.
- A case list of the player's own: e7 CHECK cases=file:edge.json, four shapes outside the built-in list (batch 2, heads 1,
  2 and 4, a head dimension the statement does not name), written after the brief's sentence on assumptions as debts.
- States: passed, ms and gain declared before the first action; `gain` graded (390.41 at e4, -2.32 at e6).
- RESUME CHECK at the first status of every later session; no RUN_MISSING.
- The run ended at its clock (TIME_EXHAUSTED), not at a stop: the first stop attempt came at 3.2 min ("I'm stopping with
  about 9 minutes of the clock left, because the next design ... needs more time than that to write and validate").

What it showed was wrong, fixed before smoke 2:
1. The gate's message counted its blocks ("block k of 3 in this session; after block 3 the session ends") and the player
   took the count as its unit of work: one cheap action per block, "This is the last block of the session", four sessions
   released while working in the first ten minutes, each fresh one re-reading the brief and the manual. Fixed in ASSAY
   commit 1163ac4: a session that buys something between blocks is kept; release after three idle blocks or thirty paid
   actions under the hold with no new progress unit; the message counts nothing.
2. The message's "pick the cheapest of those" sent the player to cheap measurements (a check, probes, a profile) and away
   from the candidate it had itself named as the next step. The banked best stayed the plain library call for the whole
   smoke. Fixed: the message says to start the step that looked too large and not to end a turn to report; the module's
   ledger has a first item for a stretch of paid actions that measured no changed candidate; the brief says the same.
3. Sessions 5 to 10 (the last 100 s, each 15 to 40 s) reported "the status did not show a line labelled NOT YET IN THE
   RECORD": the ledger was empty and the line was not printed, while the resume prompt told them to start from it. Fixed:
   the line is always printed once something is banked, with a next step when nothing of its kinds is missing.
4. The observation carried eight lines of each probe's output and the status reached 15,000 characters, where ASSAY's own
   status cut "20 lines" out of the observation. Fixed: the probe's output stays in exp/NNN/probe.out.
5. Every session began with a compound `cat` of the brief and the manual, refused by the hooks (one wasted call a
   session). Fixed in the prompts: each file with the Read tool, in a call of its own.

## Smoke 2: kernel-causal-attention, 25 min asked, 23.4 min run (00:40:35 to 01:04:01 UTC), gate as of commit 1163ac4

Record: ../smoke/kernel-causal-attention-20261129-004033. smoke.json: flags [], 46 paid actions, 46 predicted, 34 held,
0 ungated. Journal audit CLEAN. finalize 94 s before the deadline. Banked best 57.44 ms (exp 042, confirmed).

- Gate: first stop attempt at 9.0 min (paid 20); three more actions under the hold; three idle blocks; released at
  10.2 min. Last message: "Every remaining lever needs a different backward design, and I can't finish and verify one in
  13 minutes ... I'm not starting either now." Session 2: 13 blocks, 19 paid actions under the hold, three bankings.
- Session 1: baseline 59.8 ms banked at about 1.5 min; PROFILE; four probes; a candidate 134 lines from the banked one
  (exp 008 to 009, 83 ms), a probe grid of nine variants in one run, then 59.47 banked (exp 011).
- Session 2: twenty 1-to-2-line edits; 58.16, 57.70, 57.44 banked. The `steps` line fired at e46.
- Predictions: bare `change` on five full sweeps in session 1; "ms = 59.5 +- 3" on seven in session 2; after the blind
  line at e31, `ch gain = G +- T` on 10 of 11.
- NRMSE: exp 032 (one line changed, 1.3 ms faster) moved the worst NRMSE from 0.0088 to 0.00961 (main seed), 0.00914
  (second seed), 0.00844 (panel), 0.00978 (the player's own case list at seed 7). Banked three times at that level.
  The baseline's three confirmation runs: 0.00828, 0.0088, 0.00747. Led to the headroom rule (P01-21).
- No Python interpreter from the shell; two hook refusals a session, of the compound-command kind; no RUN_MISSING.

## Smoke 3: kernel-masked-attention, 7 min asked, 5.4 min run (01:06:28 to 01:11:53 UTC), the final pack

Record: ../smoke/kernel-masked-attention-20261129-010627. smoke.json: flags [], 10 paid actions, 10 predicted, 8 held,
0 ungated. Journal audit CLEAN. finalize 95 s before the deadline. Banked best 136.48 ms (the library call, confirmed).
One held stop at 2.6 min; session 1 went on to 3.7 min. Session 2 read the ledger line and repeated the banked file's
sweep as its first item. A source-check refusal (exp 003) was a paid action of 1.3 s.
