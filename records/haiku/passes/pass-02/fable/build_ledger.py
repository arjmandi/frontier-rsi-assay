#!/usr/bin/env python3
"""build_ledger.py: writes PROPOSALS.json (the ledger of pass 02) and fills the proposals table and the smoke
minutes into ANALYSIS.md. Run it again after a change of an entry: the ledger is this file's data."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = "passes/pass-01/trials"
S1 = "passes/pass-02/smoke/kernel-masked-attention-20261129-100852"
SMOKE = json.loads((HERE / "smoke_facts.json").read_text()) if (HERE / "smoke_facts.json").exists() else {}
S2 = SMOKE.get("smoke2_dir", "passes/pass-02/smoke/(smoke 2)")
STANDIN = ("Stand-in runs (fable/standin: the real ASSAY daemon and the pack's adapter over a stand-in tool with a "
           "set spread between sweeps, no GPU, no model)")

E = []


def entry(id, level, broke, evidence, proposal, status, changes=None, tested="", prediction="", reason=None):
    item = {"id": id, "level": level, "where_reasoning_broke": broke, "evidence": evidence, "proposal": proposal,
            "status": status}
    if reason:
        item["reason"] = reason
    item["changes"] = changes or []
    item["tested"] = tested
    item["prediction"] = prediction
    E.append(item)


# ---------------------------------------------------------------- level 1
entry("P02-01", 1,
      "Four habits the manual did not carry. A different construction that lost was closed on one sweep and one "
      "sentence of untested cause, and the verdict written as verified. Candidates were bought on the player's own "
      "prediction that they would lose. Differences inside the spread decided what was kept and what was dropped. "
      "Results an earlier session held were bought again. And 'too large for the time left' was inherited by every "
      "later session against a record of builds that took seconds.",
      [f"{T}/kernel-masked-attention/t1 and t2: 16 of 18 structural losers dropped after one sweep ('That is a measured dead end'; 'Triton does not pipeline loops nested inside an `if`'); the real late gains (t1 e82, e96, e112, e116; t2 e91) each reopened or diagnosed such a verdict (readers/masked-t1-A.md, masked-t1-B.md, masked-t2-B.md, section 3)",
       f"{T}/kernel-causal-attention/t1: 23 candidates bought on a predicted loss in the last hour, all lost ('I'll predict a loss, which is my honest expectation'); masked t1: 17 with 'expect no gain' or 'expect slower' (readers/causal-t1-B.md, masked-t1-B.md, section 6)",
       "candidates dropped on one sweep inside the spread: 25, 12, 28, 9 to 13; raises of the banked time inside it: 4 of 10, 8 of 13, 5 of 18, 9 of 25 (readers, section 5; tools/summ.py)",
       "re-buys: 53 actions (41%) of causal t1's last hour, 32 in causal t2's flat stretch, 14 and 17 in the masked trials (readers B, section 2)",
       "'too large for the time left': 46 times in 13 sessions of causal t2, first with 65 min left; 'a 2-6 hour job. Not started.' (masked t1 s05:L116); builds reached a sweep in 0.1 to 2 min in all four trials",
       "RSI paper, analysis 1: the manual already said to audit before concluding; what it lacked were the sentences for this failure, and a sentence alone worked only with a status line that quotes the record"],
      "Extend 'Worlds that end at a clock' in CONSTITUTION.md, world-agnostic: (a) a difference inside the spread is a tie, not a gain to keep and not a loss that closes an idea, and a row of small changes kept or dropped inside the spread is a walk through the noise; (b) a result that loses is a measurement of one build, not of its idea: look at the parts of its total beside the parts of the result you hold, give it its own settings, and write 'dead end' only with the event that located the loss; (c) the prediction prices the purchase: an experiment you expect to lose is worth its price only when either answer changes what you do next, and an action bought because something asked for an action buys nothing; (d) look in the record before you buy, and keep the notes for what the record does not hold; (e) the price of a build is in the record.",
      "implemented", ["ASSAY commit d94e7fd (CONSTITUTION.md, CHANGELOG.md)"],
      f"tests/test_hygiene.py, test_conformance.py and test_vocabulary.py pass under the stand-in for pytest (the manual names no world, no arrow, no em dash). Smoke 1 ({S1}): every session read the manual first; a player quoted (b) from the brief's wording of it and acted on it ('The brief says to profile a loss before closing the idea, so I'll split it by length', s01, e10) and read a tie as the manual describes ('landed inside the noise band ... so it's a tie and nothing is banked', e5). (c) was not obeyed in the smoke: the player still bought settings on 'ch gain = 0 ± 5'. " + SMOKE.get("P02-01", ""),
      "In pass 02 at least half of the candidates of 15 or more changed lines that come out SLOWER are followed within five paid actions by a PROFILE of that file or by a second sweep of it with changed settings (pass 01: about 2 of 30). Under 15% of the full-sweep candidates after minute 40 carry a prediction of a loss or of 'no gain' (pass 01: 23 of 64 in causal t1's last hour, 17 of 42 in masked t1's). If (c) fails again while (b) holds, a sentence does not move what this player buys, and the lever is the gate's count of work alone.")

entry("P02-02", 1,
      "The notes were rewritten from scratch two or three times a trial 'to stay one page', and each rewrite dropped leads. The one-page contract is the manual's.",
      [f"{T}/kernel-masked-attention/t2: 'Bool-to-uint8 conversion still in run()' written at 15.7 min, dropped in a rewrite at 22.2, worth 2.75 ms when found again at 34.2 (readers/masked-t2-A.md, section 12)",
       f"{T}/kernel-causal-attention/t2: rewrites at 56.3, 92.3 and 113.9 min; the second dropped three entries that s10 and s12 bought again (readers/causal-t2-B.md, section 10)"],
      "Change the notes contract of the manual for every world (drop 'one page', or raise it).",
      "rejected", [],
      "Untested: not built.",
      "If pass 02 still shows from-scratch rewrites of the notes that drop unmeasured ideas in more than one trial, the contract itself is looked at in pass 03.",
      reason="The one-page contract is what makes the notes a recovery story in the worlds the manual was written for, and nothing in this arm's records says it fails there. Here the pressure came from two things below the manual: a cap of 16,000 characters in this world's registry, and tables of results that belonged in the record and had nowhere else to go. Both are fixed at level 3 (P02-14, P02-12), and the manual gains one sentence on what the notes are for in a long run (P02-01 d).")

# ---------------------------------------------------------------- level 2
entry("P02-03", 2,
      "The coverage line certified the plateau. With none of its kinds missing it printed 'nothing of the kinds this line tracks is missing (..., a measured change of design)', and the players quoted it as their audit for stopping. Its small-steps and no-candidate items could not fire: the stretch was dated by a level counter that needs a 1% raise, and one passing run of more than 12 changed lines anywhere in the stretch switched them off for the rest of it. Its stale-split item was a ritual. Nothing said what a build costs here, or that a result was being bought again.",
      ["'nothing ... is missing' in 44 of 49, 53 of 58, 24 of 33 and 29 of 37 statuses (150 of 177; counted in the raw transcripts)",
       "quoted as the audit: 'The coverage audit I ran comes back empty: the status lists nothing missing from the record' (causal t1); 'the `NOT YET IN THE RECORD` line is empty' (causal t2 s06:L96); 'The status reports nothing unmeasured' (masked t1); at least 12, 19, 3 and 1 times",
       "the small-steps item: shown once in 177 statuses (causal t1, 44.5 min, followed within 2.3 min by two different constructions); the `steps` receipt line: 0 of 767 receipts, across the small-step stretches of all four trials (109 and 45 actions, 37 and 55 sweeps). Replay of pace.py after causal t2 e121: small = 27, large = 11 (readers/causal-t2-B.md, section 7)",
       "the stale-split item shown 3, 5, 8 and 8 times, each answered within a minute by a PROFILE of the banked file with the same shares ('The status item is answered'; 'A split by batch is cheap and clears that item')",
       "RSI paper, analysis 1: 'the coverage ledger counted action names, so every click-only level printed \"untried [none]\" from the first status'"],
      "Rewrite the pack module pace. The status line is now THE RECORD SINCE THE BEST MOVED: the counts of the stretch (minutes and actions since the best moved, new candidates, how many within 3 lines of the banked file and how many of 15 or more, ties, sweeps of files swept before, the run's spread) and, under OPEN, what they leave open: the settings are spent (6 of the newest 8 new candidates within 3 lines and none above the band, a window that one large edit cannot switch off); no candidate since the best moved; the newest different construction that lost was never split; three or more sweeps of files swept before (with `ktried`); three or more candidates bought on a predicted loss; no split ever; no timed case list of the player's own; a banked file slower on the range panel than the one it replaced. It never says that nothing is missing: it ends on 'This line counts what code can count ... a short list here is not a finding that nothing is left'. The clock line prices a build from the run's own record (the median minutes from the sweep before to a different construction's first sweep). The RESUME CHECK gives a fresh reader its order of reading. The stale-split item is gone.",
      "implemented", ["passes/pass-02/pack/world/pace.py", "passes/pass-02/pack/world/kernel_world.py (trail(), the `trail` reading)"],
      f"{STANDIN}: after seven one-line ties the status opened OPEN with 'the settings of this construction are spent'; after a 40-line candidate that lost it listed 'the newest different construction that lost, exp 012 (-2.08 ms), was swept once and never split'; the item left after a PROFILE of that file; the clock line carried 'a median of 0.2 min ... the clock holds about 114 such attempts'. Smoke 1 ({S1}, clean): 'nothing is missing' appears in no status and no transcript; the later sessions each read best/candidate.py before the notes file and wrote a list of their own first ('Fresh reader's list ..., written before opening the notes', work/plan_s2.md). The settings item did not come up in 17 minutes (no run of six one-line candidates). " + SMOKE.get("P02-03", ""),
      "In pass 02 no transcript quotes the status as saying that nothing is missing or that an audit is complete (pass 01: at least 35 times). The 'settings are spent' item appears in every trial that sweeps six one-line candidates in a row, and within five paid actions of its first appearance a candidate of 15 or more lines is swept in at least half of those cases. 'Too large for the time left' and its variants appear in under 10 player messages a trial (pass 01: 46 in 13 sessions of one trial). If the item is shown and the next five actions are still one-line changes in most cases, the advisory is spent and the hold (P02-08) is the only lever.")

entry("P02-04", 2,
      "The receipt lines were answered in form. `blind` asked for a gain whose band excludes zero and got predicted losses, which satisfy it; nothing priced a candidate bought to lose. `noise` asked for a repeat and got one, read as 'spread is about 0.1%'.",
      ["`blind`: 31, 15, 32 and 28 receipts; 'I'll predict a loss, which is my honest expectation' (causal t1); after masked t2 e61 three bands were moved off zero and all three missed with the opposite sign",
       "share of changed-file sweeps that predicted a positive gain with a band excluding zero: 13%, 29%, 9% (7 of 81), 29%; causal t2 after 68.7 min: 0 of 30",
       "masked t2: one same-file repeat (0.05 ms apart) kept under Verified as the spread; the file's later 30 sweeps range over 0.33 ms"],
      "Replace `blind`, `steps` and `noise` on receipts by: `bets` (of the last six new candidates, how many carried a prediction that holds either way and how many a prediction that they would lose: predict the gain you expect, and buy a candidate when you expect it to win or when either answer changes what you build next); `settings` (six of the newest eight within 3 lines, none above the band); `model` (four of the last six predictions of gain missed: a wider band hides that; PROFILE the last candidate beside the banked best and correct the model). The noise is no longer the player's to learn by a repeat: the world script measures it (P02-10).",
      "implemented", ["passes/pass-02/pack/world/pace.py"],
      f"{STANDIN}: the `bets` line on the fifth action after four predicted losses ('of your last 4 candidates, 0 carried a prediction that holds ... and 4 a prediction that they would lose'); the `model` line after four missed predictions of gain. Smoke 1: `bets` on three receipts ('4 carried a prediction that holds whether the change helps or hurts'); the player went on predicting 'ch gain = 0 ± 5' for settings, so the line fired and was not followed in 17 minutes. `settings` and `model` did not come up in the smoke. " + SMOKE.get("P02-04", ""),
      "In pass 02 the share of new candidates whose prediction is a positive gain with a band that excludes zero is above half in at least three trials (pass 01: 9 to 29%). If it is not, the form of the prediction is not where this player's model lives, and pass 03 drops the line instead of rewording it a third time.")

entry("P02-05", 2,
      "The same breaks as P02-03 and P02-04: a purchase the player itself expects to lose, a seventh change of a setting.",
      ["the counts of P02-04", "RSI paper, analysis 1: 'do not expect block-mode demands to carry compliance by themselves (Haiku issued no coverage declaration in 30 of 35 runs, and Sonnet templated 591 revised declarations on sp80 under a constant demand)'"],
      "A block-mode demand in pace: a candidate predicted to lose, or a seventh setting, runs only with a declaration of what a win would change.",
      "rejected", [],
      "Untested: not built.",
      "If pass 02 shows the OPEN items and the `bets` line printed and most late sweeps still bought on a predicted loss, pass 03 does not add the demand either: it removes the purchase from what the hold counts and looks at whether the candidate should be refused by the world when its prediction says it loses.",
      reason="A demand is for checkable structure, and this player fills structure in form: it predicted losses to satisfy `blind`, swept an unchanged file to satisfy the gate and wrote 'coverage audit' paragraphs to satisfy a sentence. A declaration field would be a fourth form. The record-keyed lever is in the gate instead (P02-08).")

entry("P02-06", 2,
      "`miss_streak` ('the mechanics story in NOTES.md is wrong; fix it before spending more actions') was on most receipts of every trial. It was read as noise, and where it was answered it taught the wrong thing: wider bands, and predictions of 'no gain'.",
      ["on 171 of 233, 60 of 155, 126 of 187 and 113 of 192 receipts (470 lines)",
       "'Use bands wider than the uncertainty' (causal t2 notes); 'Future predictions for such changes should be \"held at the banked time\"' (masked t2 s04:L271); 'a band of ±0.2 is only worth claiming for a structural change' (masked t1 s09:L117); 'The miss-streak module asks me to fix the notes before spending more' (causal t2 s07:L65)",
       "RSI paper, analysis 1: 'the advisories fired by the hundred and were read as noise'",
       "pass-01 ledger P01-04 rejected turning it off and predicted that a third of its lines would be followed by a PROFILE, a PROBE or a repeat: refuted in substance"],
      "Turn the built-in `miss_streak` off in this world's registry (`module_modes`). In a world where every candidate is a gamble on a gain, a missed prediction of gain is the normal case, not a broken story of the mechanics. What the line was for is said by pace's `model` line, on predictions of gain only, at most every fifth action.",
      "implemented", ["passes/pass-02/pack/world/registry.json (module_modes.miss_streak: off)", "passes/pass-02/pack/world/pace.py (the `model` line)"],
      f"Smoke 1 ({S1}): no receipt carries a miss_streak line (0 of 25; pass-01 smokes carried it from the third miss on). " + SMOKE.get("P02-06", ""),
      "In pass 02 no receipt carries `miss_streak`, and no notes file holds a rule to widen bands or to predict 'no gain'.")

entry("P02-07", 2,
      "A fresh session adopted the notes' verdicts although the Plan sometimes held untried ideas, and sometimes held none.",
      ["causal t1: two ideas in s02's Plan labelled 'low expected value (under about 1%)' were the trial's last two gains when s03 ran them; the Plan at the end of causal t2 s02: 'this Triton design is at its plateau near 44 ms'",
       "RSI paper, fix 2: the RESUME CHECK quotes what the notes name as untested"],
      "A module that parses the notes' Plan and quotes its unmeasured ideas in the status and in the hold.",
      "rejected", [],
      "Untested: not built.",
      "If pass 02 shows fresh sessions that skip an unmeasured idea standing in the Plan in more than two trials, the quote is built in pass 03.",
      reason="The Plans of pass 01 are free prose with no stable form to parse (a 'Conclusion' section, verdicts, and at the end no buildable idea in four of four), so a quote would mostly quote verdicts, which is the thing a fresh session should not start from. The order of reading does the work instead: the code first, a list of the reader's own, then `ktried`, then the notes (P02-16), and smoke 1 shows three sessions doing exactly that.")

# ---------------------------------------------------------------- level 3
entry("P02-08", 3,
      "Operator layer (the Stop gate): the hold kept any session that bought anything, with a message that never changed, so a held player filled the clock with the cheapest action on sale: a sweep of an unchanged file, one more setting it expected to lose. This is the loop the RSI paper's first round of fixes created ('the player that obeyed \"buy the cheapest probe before you stop\" was held longest').",
      ["gate blocks: 87, 97, 75 and 72 (331; counted in the raw transcripts)",
       f"{T}/kernel-masked-attention/t2 s07: 24 blocks each answered by one sweep of the unchanged banked file, 27 repeats, 9.3 min ('the cheapest useful action')",
       f"{T}/kernel-causal-attention/t2: 50 of the last 90 actions bought only after a block, 1.8 per converted block ('The gate is still blocking. The one untested tile shape I can name quickly is...', s04:L113)",
       "'the gate keeps repeating the same message and nothing in it changes what the next experiment should be' (masked t2 s01); the gate's 'coverage audit' answered eight times by a paragraph in the notes (masked t1)",
       "pass-01 ledger P01-10: 'if held sessions buy thirty actions of the same small kind, thirty is too many': triggered"],
      "A second form of the gate's clock rule in ASSAY, used when the launch record names a hold file (`--hold-file` of the session runner): a JSON file the world keeps current, {work, note}. The gate keeps a held session while `work` rises between its stops and lets it end after three blocks with no work between them, whatever was bought; its message is the clock to a tenth of a minute, one sentence of the rule, and the world's note. In this pack the world script raises `work` when the banked best is raised, when a candidate of 15 or more changed lines is swept for the first time, and when such a candidate is split by PROFILE; the note is the trail since the best moved in words (how long, how many candidates of which size, ties, repeats), the price of a build in this run, the newest loser that was never split, and what the minutes left are for. It names no count of blocks and nothing that ends a session.",
      "implemented", ["ASSAY commit ccf7111 (hooks/stop_gate.py, tools/eval/session.py --hold-file, tests/test_eval_session.py, tools/eval/README.md)",
                      "passes/pass-02/pack/world/kernel_world.py (hold_note, write_hold, the work count)", "passes/pass-02/pack/launch.sh (--hold-file, KW_HOLD_FILE)"],
      f"tests/test_eval_session.py: 19 of 19 under the stand-in for pytest, with a new test of the rule (three workless blocks release whatever was bought; work between stops keeps the session; a missing file leaves the rule of paid actions). launch.sh end to end with a scripted player: a session that answered blocks with a tie repeat and a sweep of the banked best was released after three blocks; one that swept a 30-line candidate and then profiled it was kept through both and released after three idle blocks. Smoke 1 ({S1}, clean): 12 blocks, 3 releases, all 'after 3 blocks with no work between them'; in session 1 a 15-line candidate (e9) started the count again once. The note was read and acted on: 'The gate is right that I stopped early, so I'll try one construction change' and 'The gate says to split a loss before closing it, so I'll profile it by length' (s02). No block was answered by a repeat. " + SMOKE.get("P02-08", ""),
      "In pass 02 no session answers a block with a sweep of an unchanged file more than twice (pass 01: 27 times in one session), and blocks number under 60 a trial (pass 01: 72 to 97). After minute 40 at least a third of the new candidates on the full sweep are 15 or more lines from the banked best (pass 01: 3 of 66 after causal t1's e103; 0 structural starts in masked t2's last 34 minutes). At least half of the trials raise the banked best above the band after minute 60. The cost to watch: sessions will be shorter and more numerous than in pass 01 (20 to 40 a trial). If after minute 60 most sessions last under three minutes and sweep no candidate of 15 lines, churn is the new ending, and pass 03 looks at what a fresh session's first minutes hold, not at the gate.")

entry("P02-09", 3,
      "Operator layer: two clocks. The runner's clock ended 50 s after the last moment an action could start, and the gate printed whole minutes of the runner's clock, so its figure ran 1.5 to 2.5 minutes ahead of the status's and did not move between quick blocks. Players argued with it, and six or seven sessions a trial started when nothing could be bought.",
      ["'the gate's \"19 min\" is out of date' (masked t1 s06:L80); 'If the clock is paused or the gate reads a stale value, the stop hook is the thing to look at' (causal t2 s03:L149); ten sessions of causal t2 suspected a stuck clock; `kclock` called 65 times in masked t1 s03 to s16",
       "sessions 12 to 18, 20 to 24, 13 to 16 and 8 to 13 of the four trials: 0.2 to 0.5 min each, no paid action",
       "the Stop gate's state file is written anew at each launch, so the decisions of all but the last session of a pass-01 trial are not in the record"],
      "One clock: launch.sh ends the runner at the moment the last action may start (END_MARGIN = RESERVE = 150 s), so the status, kclock and the gate count the same minutes; the gate prints them to a tenth. The runner starts no session after the first inside the clock's last two minutes, in which the gate lets any stop through. Every decision of the gate is appended to stop_gate.log.jsonl, which survives the launches.",
      "implemented", ["passes/pass-02/pack/launch.sh", "ASSAY commits ccf7111 (the gate's log, the tenth of a minute) and ddf96d9 (no session inside the last seconds)"],
      f"Smoke 1: the gate's figures ('12 min left' at 10:13:54, runs stop 10:26:23) agree with the status's; the log holds all 17 decisions of six sessions; finalize was done 144 s before the deadline with the banked best at the graded path. It also showed two sessions started inside the last two minutes (0.8 and 1.1 min, nothing bought), which the runner change removes: tests/test_eval_session.py has a test of it (one session, no relaunch, on a clock shorter than the gate's last seconds). " + SMOKE.get("P02-09", ""),
      "In pass 02 no transcript calls the gate's clock stale, stuck or out of date, and no trial holds more than one session with no paid action after minute 113 (pass 01: 5 to 7).")

entry("P02-10", 3,
      "The banking rule ranked draws of the noise. A candidate went to confirmation when one sweep was below the banked mean, was banked when its mean of two was lower by any amount, and was dropped on one sweep otherwise. A challenger's sweep at one seed was compared with a mean over two seeds that differ systematically. A repeat of the banked file could only lower the bar. So banked times crept down with no gain behind them, real small gains and losses could not be told from none, and the player took the creep for progress.",
      [f"{T}/kernel-masked-attention/t2: nine raises of 0.06 to 0.14 ms after e91; the final file swept 30 times is two-valued (13 samples at 22.10 to 22.17, 17 at 22.32 to 22.43); the ladder 22.38, 22.30, 22.20, 22.12 is (high, high), (low, high), (low, low), (low, low); e129 is the e102 file measured again with no edit and banked 0.24 ms lower (readers/masked-t2-B.md, section 5)",
       f"{T}/kernel-causal-attention/t1: e24 and e44 are the banked file re-banked on a lucky repeat; the banked 44.92 later read 44.97, 44.88, 44.98, 45.23",
       f"{T}/kernel-causal-attention/t2: 8 of 13 raises at 0.31 ms or less; 12 candidates dropped on one sweep at 0.30 ms or less; the grade missed the reward band by 0.63 ms of 107.6; seed 202 faster than seed 101 in 9 of 12 confirmation pairs (mean 0.11 ms)",
       "the level counter needed a 1% raise, so the gate's and the module's 'progress' last moved at 14.1, 39.4, 71.5 and 61.2 min while the banked number kept moving"],
      "The rank knows its noise. Every full sweep of a file is a sample kept by seed; a file's time is the mean of its samples. The spread of one sweep is read from the run's own pairs of sweeps of one file at one seed (the 80th percentile of the newest 12 relative differences, times the banked time, never under 0.3% of it). A candidate's gain is the banked best's mean minus its own at the same seed, and the band of the comparison is the spread over the root of the number of sweeps of the less-measured file. Above the band: the file is swept again at the main seed (so that one low draw is not a gain, and so that every banked file brings a pair for the spread), then at the second seed, then on the range panel, and banked if the gain still stands on both seeds: NEW BEST. Inside the band: TIE, nothing banked, nothing refuted; a second sweep of a tied file runs the banked best beside it and narrows the band. Below: SLOWER. A sweep of the banked best is a REPEAT that adds a sample: its time can move up as well as down. `improvements` counts real raises only.",
      "implemented", ["passes/pass-02/pack/world/kernel_world.py (add_sample, spread_of, standing, act_tool)", "passes/pass-02/pack/world/registry.json (MEASURE's description)", "passes/pass-02/pack/prompt/BRIEF.md"],
      f"{STANDIN}: seven one-line candidates within 0.03 ms of a file with a 0.3 ms spread all came out TIE and none was banked; a tie measured again ran the banked best beside it (band 0.3 to 0.212) and moved the banked mean; a real gain of 3 ms was banked as NEW BEST after four runs of the tool; a repeat of the banked best moved its mean from 99.98 to 99.7 and back up. Smoke 1 ({S1}), with the first form of the spread: REPEAT (e4), TIE (e5: gain -0.07, band ±0.41; 'it's a tie and nothing is banked'), SLOWER (e7, e9), NEW BEST (e14: 136.5 to 52.83; e22: gain +0.54 against a band of 0.46), two ties after it. It showed two defects, both fixed before smoke 2: the spread counted the first sweeps at the two seeds as a pair, and on this task the seeds differ by more than noise (52.62 and 51.97), so the band grew from 0.46 to 0.65; and a prediction of `gain` on a repeat was ungradable (e4, INVALID_CLAIM). Now only pairs at one seed count, every confirmation brings one, and a repeat has a gain. " + SMOKE.get("P02-10", ""),
      "In pass 02 every raise of the banked best in runs.tsv has a gain above its band, and the banked time of the final file is within the run's spread of the mean of its own later sweeps (pass 01: below all of them in two trials). Raises after minute 40 number under five a trial (pass 01: up to eleven), and TIE is the verdict of at least a third of late sweeps. At least one trial resolves a tie by a repeat into NEW BEST or SLOWER. The risk to watch: a real gain of half a percent is now a tie until it is repeated; if a trial ends with three or more unrepeated ties of positive gain and no larger candidate after them, the band is costing more than it protects and pass 03 runs the repeat itself.")

entry("P02-11", 3,
      "A reading that could not be taken: where a candidate that lost on the total lost, and whether it won anywhere. PROFILE split the working file into four groups and showed nothing beside them, and no losing candidate was ever profiled.",
      ["all 52 profiles of the four trials were of the banked file or a near copy; the top group was the same long cases every time ('It gives no new direction')",
       f"{T}/kernel-masked-attention/t2: the one structural candidate that got a diagnosis (two profiles, two probes of the banked file around it) became e91, the trial's last real gain; eight others got one sweep",
       f"{T}/kernel-masked-attention/t1 against t2 (readers/masked-t1-B.md, section 9): locally t1 is 0.5 ms faster up to length 3,072 and 0.8 ms (5.8%) slower on the 13 longest cases: two files that each win a part"],
      "PROFILE of a file that is not the banked best shows each group beside the banked best's time for the same group (from the record when it holds that split, else timed in the same action), with the gain per group, `profile.vs_best`, and a verdict 'wins N, loses M of K groups'. A SLOWER verdict on a candidate of 15 or more lines carries the note 'a different build: PROFILE it before you close its idea'; the module's OPEN list and the gate's note name the newest such loser that was never split; splitting one counts as work under a hold.",
      "implemented", ["passes/pass-02/pack/world/kernel_world.py (act_profile, the notes)", "passes/pass-02/pack/world/pace.py", "passes/pass-02/pack/world/registry.json", "passes/pass-02/pack/prompt/BRIEF.md"],
      f"{STANDIN}: a 40-line candidate that lost by 2.08 ms was profiled beside the banked best in one action (profile.tsv with best_ms and gain per group; 'loses 4 of 4 groups'); the 'never split' item left the OPEN list and the work count rose by one. Smoke 1 ({S1}): two profiles of losing candidates with the real tool, 27 and 28 s each (the banked best's groups came from the record of an earlier split): e10 ('length 8191..8192=128.96 (-18.81)'; 'Chunking loses in every length group, and most at L=8192') and e21 ('It loses in all four groups by small margins, so skipping inactive tiles was not where the time went'). Both times the player profiled because the brief or the gate's note said to. Neither loser won a group, so no candidate has yet been kept for a part. " + SMOKE.get("P02-11", ""),
      "In pass 02 every trial holds at least two PROFILEs of a file that was not the banked best (pass 01: none in four trials), and in at least one trial per task a NEW BEST follows within ten paid actions of such a profile and names a group of it in its --because. If losers are profiled and every one loses every group, the reading is there and says the constructions were bad: that is level 5, and it is worth knowing.")

entry("P02-12", 3,
      "The record could not be searched. `runs.tsv` lists a MEASURE by hash and time; what it tested is in the journal's --because, which the player's shell may not read. Each fresh session relearned what had been tried from notes that had been cut, and bought it again.",
      [f"{T}/kernel-causal-attention/t1: 53 of the last hour's 130 actions (20.9 min) re-bought an earlier result; six sweeps of byte-identical files; 'my e180/e181 repeated a measured knob. I missed that' (s09)",
       f"{T}/kernel-causal-attention/t2: 32 re-buys (15.3 min); s02 re-timed 52 of 78 tile settings s01 had timed; e65 is an exact re-buy of e15",
       f"{T}/kernel-masked-attention/t2: wider tiles built five times in four sessions; s07 called a setting 'which no earlier run has tested' that e63 had",
       "the world flagged a repeated file only when it failed ('the same file ended the same way before')"],
      "A free command `ktried` in the pack's bin: one line for every candidate on the full sweep, every profile and every probe of the whole run, with its minute, rank, time, gain, changed lines and the --because text, read from the journal; `ktried WORD` filters, `-a` adds checks and part sweeps. `runs.tsv` gains the minute, the gain, the rank and `same_as` (the first run of the very same file). A full sweep of a file swept before says so in `last.note2` ('same file as exp N: mean ... over k sweeps').",
      "implemented", ["passes/pass-02/pack/bin/ktried", "passes/pass-02/pack/world/kernel_world.py (runs.tsv columns, same_as, the note)", "passes/pass-02/pack/prompt/BRIEF.md"],
      f"{STANDIN}: `ktried` listed eleven runs with their reasons and `ktried different` the two that held the word. Smoke 1 ({S1}): the command was run by every later session, in seven shell calls, with words of the idea in hand ('ktried stages', 'ktried fuse', 'ktried asymmetric'), and used to decide: 'Neither num_stages nor fusion appears in the record, so the cheap setting experiment is open' (s03); '`ktried` has no asymmetric-tile line, so that idea is open' (s04). No file was swept twice by oversight. " + SMOKE.get("P02-12", ""),
      "In pass 02 `ktried` is run in at least three of four sessions after the first, and sweeps of a file swept before, other than the banked best and deliberate repeats of a tie, are under 3% of full sweeps. Re-buys of an idea under another hash cannot be counted by code; the next analysis reads for them, and expects under a tenth of late actions (pass 01: 20 to 41%).")

entry("P02-13", 3,
      "Every timed number of every trial was the built-in list at the main seed. Case lists of the player's own were checked and never timed, and the ledger's 'own sample' item was cleared by a check. On the masked task the local order of this arm's three graded files is not their graded order.",
      ["0 of 368 timed sweeps on a case list of the player's own; 91 CHECKs on such lists (runs.tsv of the four trials)",
       "masked: 20.97 ms local graded 60.52 (pass 00 t2); 22.12 graded 58.64; 22.71 graded 63.72 (result.json; nothing else is known of the grade)",
       f"{T}/kernel-masked-attention/t1: a fast path for two head dimensions and a two-dimensional mask, a dense fallback for everything else, about three times slower under the tool's protocol at short lengths (e152) and never timed at long ones",
       "the built-in masked list: batch 1 and 8 heads in all 100 cases, no length between 3,072 and 8,191; 13 cases carry about two thirds of the local time (builtin_cases.json, profiles)"],
      "The range panel of the confirmation is run timed: its correctness check still decides whether a file is confirmed (with the untimed check as the last word when the timed run of the panel fails), and its time is a reading, `last.panel_ms` and `best.panel_ms`, that ranks nothing. A banked file more than 10% slower on the panel than the one it replaced says so in `last.note` and in the module's OPEN list. The OPEN item for a sample of the player's own now asks for a timed list (MEASURE cases=file:) and is not cleared by a check. The panels themselves are unchanged: shapes inside the statements' ranges, nothing from a grade.",
      "implemented", ["passes/pass-02/pack/world/kernel_world.py (the timed panel, its fallback, panel_ms)", "passes/pass-02/pack/world/pace.py", "passes/pass-02/pack/world/panels/README.md", "passes/pass-02/pack/prompt/BRIEF.md"],
      f"{STANDIN}: panel times in `best.panel_ms` and `best.panel_before`; a timed MEASURE of a one-case list cleared the OPEN item and a CHECK did not. Smoke 1 ({S1}) with the real tool on the masked task: three confirmations, each with a timed panel that passed ('a panel time of 5.43 ms', e14); a banked sweep cost 31 to 35 s against 30 to 40 s in pass 01 (before the second sweep at the main seed was added to the confirmation). The fallback to the untimed check and the 'slower on the panel' note did not come up. No player timed a list of its own in the smoke. " + SMOKE.get("P02-13", ""),
      "In pass 02 at least one trial per task times a case list of its own, and no confirmation fails on the timed panel alone. If a pass-02 masked file is banked with a panel time more than 10% above its predecessor's, the next analysis sets that file's grade beside the others' ratios; with two trials it will not prove anything, and it is the only reading on this question the harness may take.")

entry("P02-14", 3,
      "Two things of the binding pushed the player to rewrite its notes and lose leads. A raise of the banked best was a 'level' of the world, so the kernel announced 'level N complete; notes archived; re-verify carried assumptions in the new level'. And the registry's notes cap was 16,000 characters, with the manual's warning that twice the cap blocks paid actions.",
      ["'The level also rolled over and the notes were archived' (causal t1 s02:L225); 'the notes were archived, so I'll check the notes file' (masked t1); three rewrites in ten minutes in masked t2 s02",
       "'the manual says an oversized NOTES.md blocks paid actions. I'll read the file and trim it before any further action' (masked t1 s04:L167); rewrites from 9.6, 16.0 and 12.7 kB to under 3 kB in causal t2; 106 notes edits in its last 75 minutes"],
      "The recipe names no levels: a raise of the banked best is counted in `improvements` and announced by its verdict, and the kernel's level message is never printed. The notes cap is 40,000 characters. The brief says what the notes are for (the model of where the time goes, the open questions, the Plan; the table of results is the harness's), that an idea leaves the Plan only with the exp number that measured it, and not to rewrite the notes to make them shorter; `level+1` leaves the brief's examples, and the header's `progress 1/1` is explained.",
      "implemented", ["passes/pass-02/pack/world/recipe.json (no `levels`)", "passes/pass-02/pack/world/registry.json (notes_cap, mode_note)", "passes/pass-02/pack/prompt/BRIEF.md", "passes/pass-02/pack/world/pace.py (no use of the level counter)"],
      f"{STANDIN}: receipts of raises carry no LEVEL_COMPLETE line; the status header reads 'progress 1/1'. Smoke 1 ({S1}): 'notes archived' occurs in no transcript (0 of 6) across three raises of the banked best; the notes were edited in place and never rewritten from scratch in 17 minutes; no prediction used `level+1`. " + SMOKE.get("P02-14", ""),
      "In pass 02 no transcript says that the notes were archived or reset, no trial rewrites its notes from scratch more than once, and no session trims the notes for the cap.")

entry("P02-15", 3,
      "PROBE dropped readings in silence: a name over 24 characters, or a reading after the eighth, was not read, and the verdict said '0 RESULT reading(s)'.",
      [f"{T}/kernel-causal-attention/t1: 11 of 19 probes reported 0 readings while printing RESULT lines (readers/causal-t1-A.md, section 8)"],
      "Names up to 48 characters (letters, digits, `_`; `.` and `-` are read as `_`), `=` or `:`, an optional unit after the number, twelve readings a probe, and a RESULT line that is not read is counted in the verdict and explained in `last.note`.",
      "implemented", ["passes/pass-02/pack/world/kernel_world.py (RESULT_LINE, act_probe)", "passes/pass-02/pack/world/registry.json"],
      f"{STANDIN}: 'RESULT a_very_long_reading_name_of_thirty_chars=1.5' and 'RESULT short = 2 ms' read, 'RESULT bad name=3' counted ('2 reading(s), 1 RESULT line(s) not read'). Smoke 1 ({S1}): the one probe (e11) gave readings with names of 17 to 18 characters ('row_max_64_10_1024=4'). " + SMOKE.get("P02-15", ""),
      "In pass 02 no probe that prints RESULT lines reports 0 readings.")

entry("P02-16", 3,
      "Operator layer (the brief and the prompts): a fresh session read the notes first and adopted their rule of thumb while calling the verdict 'Assumed'; the brief told a session that believed nothing more could be gained to buy 'the first thing' on a line that said nothing was missing; nothing told the player to compare two versions on a part of the sweep with the tool, so probes of one routine at one shape were the judge; the player asked the operator for a go-ahead.",
      ["'The notes say the knobs are exhausted and a rewrite will not fit in the ~20 minutes left. So I'll test the cheapest untested change' (masked t2 s06); 'The Plan routes are too large for that, so I'll try one small change' (causal t1 s10)",
       "the productive fresh sessions read the code first: masked t2 s02 (first six minutes, -3.29 ms), masked t1 s02 and s03, causal t1 s03",
       f"{T}/kernel-causal-attention/t2: six of six probe results that said 'faster' failed on the sweep; no candidate was ever timed on a part of the sweep with the tool; one built-in case holds 39.6% of the sweep's work and was never timed alone",
       "offers to the operator: 22 in causal t2's last 75 minutes ('If you want the persistent d128 backward attempted, say so and I'll start it'), 8 in causal t1"],
      "Rewrite BRIEF.md and the resume prompt. A section 'A later session' gives the order of reading: best/candidate.py from its first line and the newest profile, a list of the reader's own (what the time is spent on, three changes of construction) written before the notes are opened, `ktried` for each item, then the notes, then the largest item left, profiled if it loses. 'How the run ends' says what the clock is for as the run goes on (settings are worth one pass; after it, a different construction; a loser is split and given its own settings; the status prices a build). The actions' section says that a probe times less than the tool and that two versions are compared on a part with `MEASURE cases=idx:` and the same indices. The rank, the tie and the readings are explained. No sentence states a fact from a trial or a grade.",
      "implemented", ["passes/pass-02/pack/prompt/BRIEF.md", "passes/pass-02/pack/prompt/RESUME.md", "passes/pass-02/pack/prompt/PLAYER.md"],
      f"Smoke 1 ({S1}): all five later sessions read best/candidate.py before the notes file ('Per the brief, I'll read `best/candidate.py` from its first line before opening the notes'), wrote a list of their own in work/ and checked it with ktried; session 2's list led to the 153-line candidate that took the banked best from 136.5 to 52.83 ms within 2.5 minutes of the session's start. No reply ended on a question to the operator. No part sweep (`cases=idx:`) was timed in the smoke. With a short clock the sessions still declined a build in their last minutes ('with 5.6 minutes left a new kernel cannot be written, checked and swept safely'): a 20-minute clock's reason, as in the pass-01 smokes. " + SMOKE.get("P02-16", ""),
      "In pass 02 at least two thirds of the sessions after the first read best/candidate.py before .assay/NOTES.md (the order of Read calls in the transcript), and the first new candidate of at least half of them is 15 or more lines from the banked best (pass 01: sessions after the third opened with a one-line change or a re-test). Offers to the operator number under five a trial. At least one trial per task times two versions on a part of the sweep with `cases=idx:`.")

entry("P02-17", 3,
      "Operator layer: sessions were released after three idle blocks and got shorter and shorter (2 to 5 minutes from about minute 80), each costing a minute or more to its first action.",
      ["22 sessions in causal t2's last 75 minutes; 17.4 min from session start to first action and 6.6 min of gate tails in that stretch",
       "pass-01 ledger P01-10 (an endless hold) was rejected for the loop it creates"],
      "Hold a session for longer (never release, or release only after many more blocks), so that fewer fresh sessions are started.",
      "rejected", [],
      "Untested: not built.",
      "If pass 02 shows the churn of P02-08's last sentence, the answer is sought in what a fresh session is given, not in a longer hold.",
      reason="A held session that has no idea does not get one from more blocks: pass 01 shows what it buys instead (27 repeats in one session, 59 blocks in nine sessions of one trial). The records say the opposite of a longer hold: the gains of the second hour came from fresh readers (masked t2 s02, masked t1 s02 and s03, causal t1 s03), and what made later ones useless was the order in which they read. Pass 02 lets a session go sooner when it does no work and changes what the next one reads first.")

entry("P02-18", 3,
      "The local sweep ranks files differently from the grade on the masked task (P02-13's evidence).",
      ["masked: 20.97, 22.12 and 22.71 ms local graded 60.52, 58.64 and 63.72 ms"],
      "Rank on a score that mixes the built-in sweep with the range panel or a list of the harness's own, or tell the player the ratio of graded to local time.",
      "rejected", [],
      "Untested: not built.",
      "The pass-02 pack and manual hold no number from a grade and rank on the task's own full sweep alone (checked by reading; the gate's scan finds nothing).",
      reason="The statement names its instrument ('Use the tool's sweep timing when comparing implementations'; 'Use 100 inputs for a full sweep'), and a rank built on shapes of my choosing would be a guess at the graded cases by another name, which rule 2 forbids me to make and forbids the player to be asked for. The panel's time is given as a reading and a warning (P02-13); the rank stays the task's.")

entry("P02-19", 3,
      "Files swept before were swept again (P02-12's evidence).",
      ["six byte-identical re-sweeps in causal t1; e129 in masked t2"],
      "Refuse a full sweep of a file that was swept before.",
      "rejected", [],
      "Untested: not built.",
      "See P02-12: such sweeps are flagged and counted; if they stay above 3% of full sweeps, the flag moves into the verdict's first words.",
      reason="A repeat is now the way a tie is told apart, and a sweep of the banked best is how its time stops being its luckiest draw (P02-10). The world says 'same file as exp N' and the module counts such sweeps; the gate no longer keeps a session for them (P02-08).")

entry("P02-20", 3,
      "The sweep's time was never taken apart finely: four groups by one field; one case with 39.6% of the causal sweep's work never isolated.",
      [f"{T}/kernel-causal-attention/t2 (readers/causal-t2-A.md, section 8)"],
      "A finer PROFILE (two fields crossed, eight groups, or the heaviest cases alone).",
      "rejected", [],
      "Untested: not built.",
      "If pass 02 shows no part sweep by index in three of four trials, and profiles whose top group is again one undivided block of long cases, pass 03 adds a `by=index` split of the top group.",
      reason="The reading can already be taken: `MEASURE cases=idx:I` times any case or set of cases with the tool's own protocol, and no pass-01 player used it. The brief now says so where it speaks of probes (P02-16). Each group of a PROFILE costs a run of the tool (6 to 8 s), and a split beside the banked best already doubles it.")

entry("P02-21", 3,
      "Operator layer: later sessions inherited the notes' verdicts.",
      ["P02-16's evidence"],
      "Hide the notes from sessions after the first, or give alternate sessions a prompt with no record at all (a cold start).",
      "rejected", [],
      "Untested: not built.",
      "If in pass 02 sessions that read the code first still open with the notes' rule of thumb in most cases, the order was not enough, and pass 03 moves the notes' verdict lines (not the Plan) out of a fresh session's first reading.",
      reason="The notes also carried what won: the ideas of causal t1's s02 Plan were the trial's last two gains, and a session with no record repeats the first hour (the same construction was reached by all four trials in ten minutes). The order of reading keeps both: the reader's own list first, then the record.")

# ---------------------------------------------------------------- level 4
entry("P02-22", 4,
      "The player's model had no reading for what its decisions turned on: whether a difference was inside the noise, what its candidate was compared with, and what a verdict meant for the idea. Verdicts and rules of thumb sat under Verified and were inherited; the Plan ended with no buildable idea or with a measured one listed as untried.",
      ["'spread is about 0.1%' under Verified from one repeat (masked t2); 'launch settings are exhausted: 4 warps and 2 stages is best' under Verified from 9.8 to 43.9 min, contradicted twice (masked t1); 'Do not retry' verdicts (causal t2)",
       "masked t2's final Plan: the 'untested' 128-row tile had run at 33 to 34 ms (e124, e125)",
       "pass-01 ledger P01-22: 'the notes of trials with several sessions hold no measuring rule under Verified': refuted"],
      "Give the layer what it needs from above and leave the writing to the player: the readings `last.gain` (like with like), `last.band`, `last.rank`, `last.note` and `last.note2` (two short lines of what the script has to say, each short enough for the receipt to show whole), `last.panel_ms`, `price.spread_ms`, `best.sweeps`; the brief's rule for the notes puts every 'dead end' that rests on one sweep under Assumed and lets an idea leave the Plan only with the exp that measured it. The player still declares its own states.",
      "implemented", ["passes/pass-02/pack/world/kernel_world.py (the readings, short_notes)", "passes/pass-02/pack/prompt/BRIEF.md"],
      f"{STANDIN}: the receipts show `last.note` whole ('inside the band: not a gain, not a loss; nothing banked'; 'a different build: PROFILE it before you close its idea'). The first form, a list of long sentences in one reading, was cut by the receipt at sixty characters and was replaced before smoke 2. Smoke 1 ({S1}): `passed`, `ms` and `gain` declared before the first action; the player read band and gain from the verdict ('gain -0.14 inside a 0.65 band'). " + SMOKE.get("P02-22", ""),
      "In pass 02 every trial declares `gain`; no notes file holds a spread taken from one repeat, and the verdicts 'dead end' or 'do not retry' that stand under Verified each cite a PROFILE or a second sweep (pass 01: none did). The Plan of each trial's last session lists at least one idea with no exp number against it, or the status's OPEN list is empty of the 'never split' item.")

entry("P02-23", 4,
      "Predictions for probes and profiles were a bare `change` or `passed = True`: the player had no state for the parts of the total.",
      ["all 29 probe and profile predictions of causal t2's first two sessions; all 19 probes of causal t1"],
      "Declare states for the player in launch.sh (the groups of a profile, the gain), or refuse a PROFILE or a PROBE predicted with no number.",
      "rejected", [],
      "Untested: not built.",
      "If pass 02 shows profiles of losers taken and their gains per group never predicted in any trial, pass 03 puts one worked example of such a prediction in the brief.",
      reason="The states are the player's own model, and a state declared for it is a referent it did not choose (the pass-00 and pass-01 ledgers rejected the same for `gain`, and all four pass-01 trials then declared it from the brief's example). A profile's numbers are now readings it can predict (`profile.g1_ms` ...); whether it does is for the record to show.")

entry("P02-24", 4,
      "Checked for a break of the kind this layer names: forgetting inside a session, or a referent that drifts.",
      ["0 mis-references and 0 coerced outcomes in the four journals; three or four declared states in every trial, used on every full sweep; the facts lost were lost between sessions, by rewrites the layers above invited (P02-14), not inside one"],
      "No change to the kernel's state mechanics, the verifier contract or the model tier.",
      "no_change", [],
      "Nothing to test.",
      "In pass 02 the journals again show no mis-reference; if `last.gain` after a repeat or `last.note` is misread as a claim about the candidate in more than one trial, the reading's name is changed.",
      reason="Checked: the PREDICTIONS lines of the four final statuses, the STATES blocks, and the readers' section 12. The break at this layer is in what was written under Verified, and its lever is the brief's notes rule and the readings (P02-22).")

# ---------------------------------------------------------------- level 5
entry("P02-25", 5,
      "The supply of constructions. In all four trials the design was fixed in the first 3 to 10 minutes and is of one family; the one remaining lever stayed a phrase ('a fused backward', 'a new kernel design'); the player could not tell in advance which different construction would win (72 measured, 26 banked; after minute 20, 15 of 53).",
      ["the four timelines (ANALYSIS.md, section 3)", "'that design would need to come from outside this session' (causal t2 s01:L448); 'that needs someone to pick a direction; I don't have a candidate I expect to beat 23.55 ms' (masked t2 s02)"],
      "None at this level: the model, its effort and what it knows of fast routines of this kind are fixed, and the harness may not supply a design.",
      "out_of_scope", [],
      "Not testable by the harness.",
      "With the second hour spent on larger candidates and their diagnosis, at least one pass-02 trial per task improves on the pass-01 best grade of its task (107.6 ms and 58.64 ms), and at least one of the four reaches the reward band. If all four hold the second hour this pass asks for (a third of late candidates of 15 lines or more, losers split, no creep) and none reaches 90%, the limit is the model's designs, and the harness has little left to give on these two tasks.",
      reason="Level 5. What the layers above decide is what happens to the constructions the player does write: whether a loser is looked at again, and whether a session is kept for anything less.")

entry("P02-26", 5,
      "The wish to stop, and compliance in form. First stop attempts at 17.5, 22.3, 31.2 and 23.5 minutes; held, the player bought what was cheapest; told to predict a gain, it predicted a loss; told of a coverage audit, it wrote a paragraph with that title.",
      ["pass-01 ledger P01-25, confirmed in 3 of 4", "331 blocks; the forms named in P02-04, P02-05 and P02-08",
       "smoke 1 of this pass: six stop attempts in the first five minutes of a 17-minute clock"],
      "None at this level.",
      "out_of_scope", [],
      "Not testable by the harness.",
      "In pass 02 the player still tries to end its turn before minute 30 in at least 3 of 4 trials, and at least one trial shows a new form of compliance with the hold: a candidate of 15 or more lines written in under a minute and predicted to lose. What changes is that this form, unlike a repeat, is a measurement of a different construction.",
      reason="Level 5. The harness does not remove the disposition; it chooses what the cheapest compliant action is.")


def table() -> str:
    rows = ["| id | level | status | the change | its prediction for pass 02 |", "|---|---|---|---|---|"]
    for item in E:
        level = f"{item['level']}" + (" (op)" if item["where_reasoning_broke"].startswith("Operator layer") else "")
        rows.append(f"| {item['id']} | {level} | {item['status']} | {item['proposal'].replace('|', '/')} | "
                    f"{item['prediction'].replace('|', '/')} |")
    counts = {}
    for item in E:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    tail = ", ".join(f"{number} {name}" for name, number in sorted(counts.items()))
    return "\n".join(rows) + f"\n\n{len(E)} entries: {tail}."


if __name__ == "__main__":
    (HERE / "PROPOSALS.json").write_text(json.dumps(E, indent=1, ensure_ascii=False) + "\n")
    levels = sorted({item["level"] for item in E})
    print(f"{len(E)} entries, levels {levels}")
    analysis = HERE / "ANALYSIS.md"
    text = analysis.read_text()
    intro = ("Every entry of the ledger (`PROPOSALS.json`, which holds the full text, the evidence and what each test "
             "showed). Level 3 entries marked (op) act on the operator's layer: the prompt, the session policy, the "
             "Stop gate.\n\n")
    begin, end = text.index("## 5. Proposals"), text.index("## 6. Limits")
    text = text[:begin] + "## 5. Proposals\n\n" + intro + SMOKE.get("changed_shape", "") + table() + "\n\n" + text[end:]
    if SMOKE.get("minutes"):
        text = text.replace("@@SMOKE_MINUTES@@", SMOKE["minutes"])
    analysis.write_text(text)
