#!/usr/bin/env python3
"""build_ledger.py: writes PROPOSALS.json for pass 03 of the haiku arm and puts its table into ANALYSIS.md.

    /usr/bin/python3 build_ledger.py

The entries are data; `TESTED` holds what the smoke tests and the stand-in runs showed for each id and is
filled in as the tests are run (smoke_notes.md has the working notes)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T2 = "passes/pass-02/trials"
READ = "passes/pass-03/fable/readers"

TESTED = json.loads((HERE / "tested.json").read_text()) if (HERE / "tested.json").is_file() else {}


def entry(id_, level, broke, evidence, proposal, status, changes, prediction, reason=""):
    return {
        "id": id_, "level": level, "where_reasoning_broke": broke, "evidence": evidence, "proposal": proposal,
        "status": status, "reason": reason, "changes": changes,
        "tested": TESTED.get(id_, "untested: see PACK.md, 'Untested'" if status == "implemented"
                              else "not built, so not tested" if status == "rejected"
                              else "nothing to test: no change was made at this entry"), "prediction": prediction,
    }


E = []

# ---------------------------------------------------------------- level 1
E.append(entry(
    "P03-01", 1,
    "The manual's pass-02 sentences were read as duties once a hold asked for candidates: 'look at the parts of a "
    "result that loses before you close its idea' became a split of every loser, and 'an experiment you expect to "
    "lose is worth its price only when either answer changes what you do next' became a clause of the reason. The "
    "manual had no habit for the moment the ideas end, none for a limit accepted without its measurement, and none "
    "for weighing an expectation by one's own record of predictions.",
    [f"{T2}: 80 of 80 losing candidates of 15 changed lines were profiled (tools/acct.py: 20/20, 14/14, 26/26, 20/20)",
     f"{READ}/causal-t1-C.md: 'The brief says a loss gets split before its idea closes' (s04:L93)",
     f"{READ}/causal-t2-A.md: 'Roofline check' under Verified with no event; 'I'd be buying a loss I already expect' at 28.5 min, the idea banked by s03 as e83",
     f"{READ}/masked-t1-A.md: e10's gain credited to one of two bundled changes; 'each launch costs roughly 10 us per case' under Verified, contradicted by e11/e23",
     "tools/acct.py: gain predictions that named a sign and held: 3 of 24, 2 of 13, 7 of 26, 7 of 25"],
    "Rewrite four paragraphs of 'Worlds that end at a clock' in CONSTITUTION.md, world-agnostic: (a) the surest price "
    "of a part is the total measured with that part taken out, and a change of two things that wins leaves a wrong "
    "reason; (b) a loss you predicted needs no inquiry, and one you did not predict is located by a measurement of "
    "the changed part beside the part it replaced; (c) your predictions have a record and it prices your "
    "expectations: while they hold about as often as they miss, 'I expect it to lose' and 'too small to matter' do "
    "not close a named idea whose measurement is cheap; (d) when you have no idea, measure, do not manufacture one; "
    "(e) a limit is a conclusion and needs its bound measured. The sentence on the prediction pricing the purchase "
    "and the duty to split every result that loses are removed.",
    "implemented", ["ASSAY commit 68aa7e2 (CONSTITUTION.md, CHANGELOG.md)"],
    "In pass 03 under a quarter of the losing candidates are followed by a PROFILE of that file (pass 02: 80 of 80 at "
    "15 lines or more), and at least one trial per task holds a MEASURE of a file with a part taken out or a PROBE "
    "that times the parts of the banked file on more than one shape after minute 30. No notes file puts a sentence "
    "about a limit or a ceiling under Verified without an event id in at least three of four trials. If limits are "
    "still filed as verified in most trials, a sentence does not move where this player files a belief, and pass 04 "
    "looks at the notes contract in code."))
E.append(entry(
    "P03-02", 1,
    "Every fresh session asked the banked file the same question and wrote the same list; the readings that paid "
    "asked a different one each. One could put the kinds of reading into the manual as a general habit.",
    [f"{READ}/causal-t1-C.md, causal-t2-C.md, masked-t1-C.md, masked-t2-C.md: the same three ideas in 9 of 9, 11 of 12, 9 of 9 and 8 of 10 later sessions"],
    "Add a section on 'ways of reading a result you hold' (line by line, the tools' menu, the account, the settings, "
    "the reopened verdict, the range) to CONSTITUTION.md.",
    "rejected", [],
    "If pass 03 shows the lenses of P03-09 producing raises in at least half the trials, pass 04 moves their general "
    "core (not the wording that names this world's actions) into the manual.",
    reason="The manual holds how to learn any world and is read by every session; which question a given session "
           "should start from is a session policy, the operator's layer. The lenses name this world's actions and "
           "are untested. They go into the pack (P03-09) until a record shows that they work."))

# ---------------------------------------------------------------- level 2
E.append(entry(
    "P03-03", 2,
    "No module read the yield of the run. The status told the player that the settings were spent and that the next "
    "candidate should change the construction, while runs.tsv showed that after the first twenty minutes the "
    "smaller changes were the ones being banked. And no module said what had never been measured about the file "
    "the run held; its one such item ('the newest different construction that lost was never split') keyed on the "
    "bytes of a file and walked back through stale ones.",
    [f"{T2}/kernel-causal-attention/t1 runs.tsv after minute 22: 0 of 19 candidates of 15 lines or more banked, 4 of 30 below ({READ}/causal-t1-B.md)",
     f"{READ}/masked-t1-A.md: after e22, 29 large candidates gave 2 raises (+1.10 ms), 23 small ones 3 raises (+4.63 ms)",
     f"{READ}/masked-t2-C.md: last hour, 0 of 13 against 3 of 7",
     f"{READ}/causal-t1-C.md: 'exp 071 ... never split' in 11 blocks; {READ}/masked-t1-C.md: exp 060 in 22 blocks; {READ}/masked-t2-B.md: the walk exp 100, 084, 075, 033, 030, 009",
     f"{READ}/masked-t2-A.md: no probe for 37 minutes while the design changed six times"],
    "Rewrite the pack module pace. The status line THE RECORD gives: when the banked best last moved and what was "
    "swept since; what each size of change (at most 3 changed lines, 4 to 14, 15 or more) has paid in this run, as "
    "tried, banked and the minute of the last banking, with 'choose the next experiment from that yield, not from "
    "a rule'; and under NOT YET MEASURED the measurements of the banked file the record does not hold: a tie of "
    "positive gain swept once, no PROBE since the banked file changed, no part ever timed by taking it out, no "
    "timed case list of the player's own, a banked file slower on the range panel than its predecessor. While the "
    "banked file is still a plain one the list is withheld and the line says that an implementation of the "
    "player's own is the next step. The items 'settings are spent', 'never split', 'bought on a predicted loss' and "
    "the price of a build are gone. The world script supplies the counts in `trail` (paid, probes_since, cuts, "
    "tie_left, moved_min) and `best.plain`.",
    "implemented", ["pack/world/pace.py", "pack/world/kernel_world.py (trail, paid_words, unmeasured)"],
    "In pass 03 the status's yield line is quoted or paraphrased by the player in at least two trials when it "
    "chooses what to build, and the share of new candidates under 15 changed lines after minute 40 is above half in "
    "the causal trials (pass 02: 22 of 38 and 22 of 33 were, against the gate's advice). At least half of the NOT "
    "YET MEASURED items shown are bought within ten paid actions; if they are bought and no --because of a later "
    "candidate names what one of them showed, the list is the new ritual and pass 04 shortens it to the tie."))
E.append(entry(
    "P03-04", 2,
    "The receipt line `bets` contradicted the Stop gate ('a candidate bought to lose costs a sweep' against 'a "
    "candidate that loses and is split teaches more') and was printed 7 to 11 times a trial with no reaction; "
    "`model` counted an under-predicted win as a miss and prescribed PROFILE, which cannot tell a cause; `settings` "
    "never fired.",
    [f"{READ}/causal-t2-A.md section 11: the two sentences side by side, and the player's refusal built from the first",
     f"{READ}/causal-t1-A.md: '6 of your last 6 predictions of gain missed' over three NEW BESTs, answered by 'my microbench numbers overstate the gain'",
     "tools/acct.py: positive-gain predictions 42, 27, 46, 42% of new candidates (P02-04's test: refuted)",
     f"{READ}/causal-t2-A.md: the `model` line at e36 produced a written correction and e38 (+0.37)"],
    "Drop `bets` and `settings`. Keep `model`, on signs only: when three of the last six predictions that named a "
    "sign came out with the other sign beyond the band, it says so, asks for a PROBE of each part of the last "
    "candidate beside the same part of the banked best, and adds that until then the expectation is no reason to "
    "skip a cheap measurement.",
    "implemented", ["pack/world/pace.py (trigger, _facts)"],
    "In pass 03 no receipt carries a line that contradicts the gate's note (checked by reading both texts), and the "
    "`model` line appears on under 15 receipts a trial (pass 02: 17 to 23). In at least one trial a PROBE of parts "
    "follows it within three paid actions."))
E.append(entry(
    "P03-05", 2,
    "With no idea left the player wrote a candidate instead of measuring. A module in block mode could refuse a full "
    "sweep of a new candidate until the record holds a probe of the banked file's parts, or demand a declaration of "
    "the mechanism before a candidate predicted to lose.",
    [f"{READ}/causal-t2-A.md: four post-gate builds in under a minute of thought each", "rsi-paper-arcagi3-v3 section 6: 'do not expect block-mode demands to carry compliance by themselves'"],
    "A block-mode demand in pace before a candidate's sweep.", "rejected", [],
    "If pass 03 shows candidates predicted to lose by their author still above a fifth of new candidates after "
    "minute 40 with the hold no longer counting them, the cause is not the hold, and pass 04 looks at what the "
    "player is doing when it writes one, before adding any demand.",
    reason="Three passes showed three forms of compliance with a demand; a fourth demand would get a fourth form (a "
           "probe bought to pass the check). The cause found in the record is the hold that counted candidates, "
           "and that is removed at its own layer (P03-07)."))
E.append(entry(
    "P03-06", 2,
    "The line-count measure of novelty could not tell an idea from a rearrangement (a loop swap counted as work, a "
    "six-line gain did not). A better measure (a structural diff, the player's own stated mechanism) could classify "
    "candidates.",
    [f"{READ}/causal-t2-C.md: exp 149 'novel 26 only because code blocks moved'; s07's three reshapings (novel 8, 13, 4) released",
     f"{READ}/masked-t1-C.md: the 15-line rule missed two real constructions (8 and 9 lines)"],
    "Replace changed lines by a structural measure of novelty and keep counting novel candidates.", "rejected", [],
    "In pass 03 `novel` decides nothing: the pack's code branches on it only to sort a candidate into one of three "
    "sizes for the yield line (checked by reading kernel_world.py and pace.py).",
    reason="No measure computed from the text of a file knows whether its author believes in it. The measure is "
           "kept only as a description (the yield by size), and nothing is granted for it."))

# ---------------------------------------------------------------- level 3, the operator's layer
E.append(entry(
    "P03-07", 3,
    "(Operator's layer.) The Stop gate counted the wrong thing as work. A session was kept while it swept candidates "
    "at least 15 changed lines from every swept file, or split one; the player supplied exactly that: builds written "
    "in 20 to 60 seconds after a block and predicted by their author to lose, each followed by a split. The gate's "
    "text, about 1,900 characters and nearly the same every block, argued against an objection first sessions never "
    "made, listed 'a probe' and 'one more change of a setting' among what the minutes were not for, carried minutes "
    "computed at the last paid action, and ended on a recipe for the 30-second rewrite.",
    [f"tools/holdyield.py on {T2}: minutes under a hold 49, 61, 44, 53; raises bought under a later session's hold: one (causal t2 e83, +0.50) in about 150 minutes",
     f"{T2}/*/app-runs/assay-trial/sessions/stop_gate.log.jsonl: 246 blocks, 49 releases",
     f"{READ}/causal-t2-A.md: 'The gate wants another candidate, so I'll write one ... I expect it to lose'; {READ}/masked-t2-B.md: 'I'm confident it loses by a wide margin' (-25.2 ms)",
     f"{READ}/masked-t2-B.md: probes 14 in the 36 paid actions before a session's first block, 0 in the 30 after; {READ}/masked-t2-A.md: 'I held off because the gate treats settings tweaks as low value'",
     f"{READ}/causal-t2-C.md: '7.1 min are enough' printed with 3.4 min left",
     f"{READ}/masked-t2-A.md: six raises under the first hold, four of them on a prediction of '0 +- T'; {READ}/masked-t1-A.md: +2.86 ms from an idea priced as 'may not be worth a sweep'"],
    "The world's count of work rises only when the banked best is raised: not for a candidate of any size, not for a "
    "split. A session is kept while it raises the best between its stops and ends after three blocks with no raise. "
    "The note of a hold is rebuilt from the record at every action, is shorter, carries no stale clock, and takes "
    "one of three forms that the record chooses. (1) While the banked file is still a plain one (no raise after "
    "the first banking, or under thirty lines of code): 'write the design you have in mind into work/candidate.py "
    "now and MEASURE it; a measurement, a split or a probe of the plain file is not an answer to this message'. "
    "(2) Once an implementation of the player's own is banked: when the best was banked and what was swept since, "
    "what each size of change has paid, the price of a sweep beside the player's own record of gain predictions "
    "('held K of N'), that an estimate of a build not fitting the minutes left errs long, and 'the idea you set "
    "aside as too small, too risky or too large is the one to build now'. (3) Only when three or more new "
    "candidates since the best moved have all failed, in addition: 'if you can name no further idea, do not "
    "invent one to have one; buy the measurement that would give you one', with the first two measurements the "
    "record lacks. It names no kind of candidate, no CHECK, no list of what is not work, and no count of blocks.",
    "implemented", ["pack/world/kernel_world.py (hold_note, plain, gain_predictions, write_hold; the work increments for a novel candidate and for a split removed)",
                    "pack/launch.sh (comments)", "pack/world/README.md"],
    "In pass 03 the minutes under a hold are under 30 a trial (pass 02: 44 to 61) and blocks under 45 (56 to 70). "
    "Candidates predicted by their author to lose are under a fifth of new candidates after minute 40 (pass 02: 4 to "
    "13 a trial, and 16 to 25 of 31 to 38 not predicted to gain). At least one first session per task raises the "
    "best after its first block (pass 02: 3 of 4 did). PROBEs after a session's first block are above zero in every "
    "trial. The risk to watch: masked t2's six raises under its first hold were bought with the old text; if no "
    "pass-03 first session raises the best under a hold and first sessions end within five minutes of their first "
    "stop in all four trials, the softer note lost what the hold was good for, and pass 04 restores a plain demand "
    "to build for the first session only."))
E.append(entry(
    "P03-08", 3,
    "(Operator's layer.) The last five to ten minutes of every trial went to sessions that read their way in, "
    "concluded that nothing fitted the clock and were released. `kclock` priced a sweep from the newest full-sweep "
    "row, which was a confirmed tie of four sweeps.",
    [f"tools/sess2.py on {T2}: sessions with no paid action 2, 5, 0, 6, starting at minute 104 to 112; the last paid action of masked t2 at minute 110.6 of 117.5",
     f"{READ}/masked-t2-C.md: `kclock` 'a full sweep has cost about 53 s' against 20 s in the status; 'a clock of at least 4 sweeps'",
     f"{READ}/causal-t2-C.md: s10 to s15, six sessions of at most 1.1 min, one CHECK"],
    "A new option of ASSAY's session runner, `--last-start-seconds N`: with `--to-clock`, no session after the first "
    "is started with less than N seconds on the clock (default: the gate's own last seconds). launch.sh sets 240. "
    "`kclock` takes the price of a sweep from the newest sweep that came out SLOWER (one run of the tool). `kstart` "
    "gives a session that starts with under ten minutes a short instruction instead of a lens (the tie left, else "
    "one small edit).",
    "implemented", ["ASSAY commit d86179c (tools/eval/session.py, tools/eval/README.md, tests/test_eval_session.py)",
                    "pack/launch.sh (LAST_START)", "pack/bin/kclock", "pack/bin/kstart"],
    "In pass 03 no session starts with under four minutes on the runner's clock, and sessions with no paid action "
    "are at most one a trial (pass 02: up to six). The cost to watch: a session released inside the window ends "
    "the run early; if the unused tail of the clock is above four minutes in more than one trial, or sessions "
    "that start with four to ten minutes buy nothing in most cases, pass 04 holds the last session instead."))
E.append(entry(
    "P03-09", 3,
    "(Operator's layer.) Every fresh session was asked the same question ('write three changes of construction you "
    "would try'), wrote the same three, found them struck by `ktried`, and fell back to the cheapest untested knob; "
    "RESUME CHECK opened it with its predecessor's refusal. The fresh readings that did pay each asked something "
    "else of the code or of the record.",
    [f"{READ}/causal-t1-B.md: s03 'read the language whitelist in full and found block pointers in 75 s' (four raises)",
     f"{READ}/masked-t2-B.md: s02's own list line from reading the banked file from line 1, `ktried` 'nothing in the record matches', +3.26 in 54 s; an idea closed twice by s01 rebuilt differently, +3.74",
     f"{READ}/masked-t2-C.md: s04, a five-line change 'outside its own list', +0.55; {READ}/masked-t1-B.md: s03 'Exp 016's loss was confounded'",
     f"{READ}/causal-t1-C.md: the same three ideas nine times; {READ}/masked-t1-C.md: 'RESUME CHECK opened each session with the predecessor's refusal'",
     "tools/holdyield.py: free minutes of later sessions shrink from 9 to 20 (s02, s03) to 1 to 4 (s04 on)"],
    "A free command `kstart` and a rewritten resume prompt and 'A later session' section. `kstart` prints the clock, "
    "the session's number and its lens, one of six ways of reading that rotate with the session number: the most "
    "expensive loop line by line (needed here, once outside, on fewer elements, in a cheaper form, not at all); the "
    "menu (the language's admitted names and the library's options the banked file does not use); the account "
    "(each part timed on three shapes, the two largest taken out on the tool, what the timed sweep holds besides "
    "the player's routines); the settings part by part and by shape; the reopened verdict (closed by one sweep of a "
    "confounded build, by a probe on one shape, by a prediction, by a rule never tried); the range (a timed case "
    "list of shapes the built-in list lacks). While the banked file is still a plain one there is no lens ('do not "
    "study it; write your design'), and a session that starts with under ten minutes gets a short instruction. "
    "The session writes its own list from the lens, strikes it with "
    "`ktried`, and only then reads the notes. RESUME CHECK no longer quotes the last session's final message. The "
    "lenses name ways of reading and measuring, and no change to make.",
    "implemented", ["pack/bin/kstart", "pack/prompt/RESUME.md", "pack/prompt/BRIEF.md ('A later session')", "pack/world/pace.py (RESUME CHECK)"],
    "In pass 03 every later session runs `kstart` before the status, and the scratch lists of two consecutive "
    "sessions of a trial share under half their items (pass 02: the same three in nearly all). The free minutes of "
    "sessions 4 and later have a median above five (pass 02: 1 to 4). At least half of the raises after minute 40 "
    "come in a later session whose --because or list ties the change to its lens. If lists differ and raises do not "
    "follow, the lenses changed the reading and not the finding: that is level 5, and worth knowing."))
E.append(entry(
    "P03-10", 3,
    "(Operator's layer.) Held minutes of later sessions bought almost nothing, so a later session could be released "
    "at its first stop with no block at all; or, the other way, never released, to save the cost of fresh starts.",
    ["tools/holdyield.py: one raise under a later session's hold (after one block)", f"{READ}/causal-t1-C.md: s07 built its 98-line candidate only after one block"],
    "Release a later session at its first stop (no block), or never release.", "rejected", [],
    "With work counted as a raise only, later sessions of pass 03 are released after a median of at most five "
    "blocks (pass 02: 3 to 13); if their held minutes are still above 20 a trial, pass 04 releases a later session "
    "at its second stop.",
    reason="One block is the cheapest test of a stop (it bought e83 and s07's build), and three refusals take ten "
           "seconds. Never releasing gives up the fresh reader, which is where most late raises came from. The "
           "release rule itself is ASSAY's and is left as it is; what it counts changed (P03-07)."))
E.append(entry(
    "P03-11", 3,
    "(Operator's layer.) Fresh sessions are anchored by the banked file as much as by the notes: every later design "
    "rearranges the first one. A session that writes a design from the statement without opening the banked file "
    "would at least be a different draw.",
    [f"{READ}/masked-t1-C.md: 'It never left the one-program-per-tile-row design fixed at minute 5'", "the two causal trials differ by 2.7 ms from minute 25 to the end"],
    "Give one late session a cold start: the statement and the tool, not the banked file or the notes.", "rejected", [],
    "If pass 03's lens sessions all stay inside the first design's family in every trial and none reaches the band "
    "on the causal task, pass 04 tries one cold session per trial at about the half-way mark.",
    reason="A cold design needs its own fifteen minutes and its own settings before it can be compared, and the "
           "record does not show that a second draw of this player beats its tuned first one (pass 02's smokes: "
           "five constructions in 21 minutes, none above the library call). The lenses are the cheaper test of "
           "whether a different question helps; one change of this kind at a time."))

# ---------------------------------------------------------------- level 3, the adapter and the registry
E.append(entry(
    "P03-12", 3,
    "A reading could not be taken: what a part of the sweep costs under the tool's own protocol. The tool times a "
    "sweep before it checks it, and the world script reported no time for a run that failed its check. Players "
    "estimated the parts from probes of single routines on one shape, and nothing measured the share of the sweep "
    "outside their routines.",
    [f"{READ}/causal-t2-B.md: the one ablation, probe e70, 'removed every exponential and took 6 s', refuted an Assumed note, 'the method was never reused'",
     f"{READ}/causal-t2-A.md: 'nothing in it measures the part of the timed replay outside the kernels'",
     "/srv/rsi/public/tasks/gpu-kernels/*/environment/runtime/develop.py: summary.json carries sweep_ms whenever the measure phase completed"],
    "A `MEASURE` whose sweep was timed and whose check then failed reports the tool's time as `last.raw_ms`, and for "
    "the full sweep at the main seed `last.cut_ms`, the banked best's time at that seed minus it; the verdict says "
    "'FAILED the check; timed X ms'. Such a run is never ranked and never banked. `ktried` shows it. The brief "
    "explains it as 'taking a part out': the price of a part and the most that work on it can gain.",
    "implemented", ["pack/world/kernel_world.py (sweep: raw_ms; act_tool: the failed-but-timed verdict; runs.tsv column raw_ms)",
                    "pack/bin/ktried", "pack/prompt/BRIEF.md", "pack/world/registry.json (MEASURE description)"],
    "In pass 03 at least one trial per task holds a run with `raw_ms` bought on purpose (its --because names the "
    "part removed), and in at least one trial a later candidate's --because cites a `cut_ms`. If no trial uses it, "
    "the reading was not the missing piece and pass 04 removes its text from the brief."))
E.append(entry(
    "P03-13", 3,
    "PROFILE was the diagnosis the harness sold and rewarded, and it splits on the wrong axis: by cases, where the "
    "player's question after a loss is which routine got slower. Its verdict had no band ('alive where it wins' at "
    "+0.01 ms), and one field of the masked list restates another.",
    [f"tools/profwalk.py on {T2}: 131 profiles beside the best, 6 with a group won by more than 0.15 ms; 67 minutes of tool time in four trials",
     f"{READ}/causal-t1-B.md: 'Eleven of 14 said loses 4 of 4 groups, growing with length'; {READ}/masked-t1-B.md: 23 of 41 profiles by head dimension, 'the length split relabelled'",
     f"{READ}/causal-t2-C.md: 'alive where it wins' printed on +0.09 ms in a code-identical group (e135)",
     f"{READ}/causal-t2-B.md: the one profile-driven raise of the trial (e80 tie, split by the field the code branched on, e83)"],
    "PROFILE stays, as the answer to 'which cases': nothing obliges or rewards it. A group counts as won or lost only "
    "beyond twice the run's relative spread of that group's time (never under 0.03 ms), and the verdict is 'wins N, "
    "loses M, of K'. A split whose largest group holds the very cases of another field's largest group says so. The "
    "note on a SLOWER verdict ('PROFILE it before you close its idea') is gone; a TIE says that PROFILE splits it "
    "and MEASURE narrows it.",
    "implemented", ["pack/world/kernel_world.py (act_profile, the notes of act_tool)", "pack/prompt/BRIEF.md", "pack/world/registry.json (PROFILE description)"],
    "In pass 03 PROFILEs number under 15 a trial (pass 02: 33 to 41) and take under 8 minutes of tool time (15 to "
    "21), and PROBEs number at least as many as in pass 02 (15 to 22). No profile verdict calls a group won by "
    "less than its band."))
E.append(entry(
    "P03-14", 3,
    "A tie was left alone. The brief said 'Do not tune by ties', a repeat cost the player three actions, and of 19 "
    "ties with a gain above zero only 2 were measured again (both became NEW BEST). One causal trial missed the "
    "reward band by about two noise bands of the local sweep.",
    [f"{T2} journals: ties 12, 10, 14, 9; of positive gain 5, 3, 4, 7; repeated: causal t1 e78-e80 (banked +0.13), masked t1 e96-e97 (banked +0.42)",
     f"{READ}/causal-t1-C.md: exp 144 (+0.12 inside 0.23) closed on a belief; {READ}/masked-t2-C.md: e160 at +0.06 against a band of 0.06, never repeated",
     "P02-10's own prediction: 'if a trial ends with three or more unrepeated ties of positive gain ... pass 03 runs the repeat itself'"],
    "When a candidate's first sweep lands inside the band with a gain above half of it, the same action sweeps the "
    "file once more and the banked best beside it, and ranks on the means; a gain that then passes the band goes "
    "to the usual confirmation. The status lists the newest tie of positive gain that was swept once.",
    "implemented", ["pack/world/kernel_world.py (act_tool: near, retry, beside; TIE_RESOLVE)", "pack/world/pace.py (tie_left)", "pack/prompt/BRIEF.md"],
    "In pass 03 every tie whose first gain was above half its band carries two sweeps of the file in its own action "
    "(runs.tsv and the exp directory's `retry`), at least two raises of the pass come out of that second look, and "
    "the final banked time of each trial is within the spread of its own later sweeps. Such an action takes under "
    "50 s when the second look leaves a tie and under 90 s when a confirmation follows (smokes: 47 and 82 s)."))
E.append(entry(
    "P03-15", 3,
    "The rank could not bank a file that is better on the statement's range when it ties on the built-in sweep. Both "
    "masked players found by case lists of their own that their files failed or fell back to a dense path at head "
    "dimensions the built-in list does not hold; one repair stayed unbanked for 43 minutes and one was never banked.",
    [f"{READ}/masked-t1-B.md: the fallback 'measured free at 40.8 min (tie)', 'a tie doesn't bank', in the banked file only at 83.6 min, flagged in 13 end-of-turn texts",
     f"{READ}/masked-t2-B.md: 31.31 ms on its own six-case list against 14.44 ms after the repair, TIE +0.01 on the built-in sweep, 'It can't move the graded score'; the final bank keeps the dense fallback",
     f"{READ}/masked-t2-A.md: a hard failure at a head dimension larger than any built-in one, and an overflow, found by own-list CHECKs",
     "/srv/rsi/public/tasks/gpu-kernels/kernel-masked-attention: instruction.md gives no range for the head dimension; runtime/practice_cases.py admits any positive value"],
    "A candidate that ties on the built-in sweep (once per file, and only when it is more than 3 changed lines from "
    "every file swept before) is also timed on the range panel; when its panel time is at least a "
    "tenth below the banked best's (the best's panel is timed again beside it), it goes through the usual "
    "confirmation and is banked if its gain on both seeds is not below the band: 'NEW BEST by range'. The masked "
    "panel gains three small cases with head dimensions other than the built-in two, shapes the statement leaves "
    "open and the public validator admits. The panel still ranks nothing but ties. Nothing here comes from a grade.",
    "implemented", ["pack/world/kernel_world.py (act_tool: by_range, PANEL_EDGE)", "pack/world/panels/kernel-masked-attention.json", "pack/world/panels/README.md", "pack/prompt/BRIEF.md"],
    "In pass 03 no masked file is banked that fails or errors at a head dimension outside the built-in two, and if a "
    "player repairs a slow path off the built-in list the repair is banked in the same action in which it ties "
    "(pass 02: never, or 43 minutes later). With two trials this will not show whether the grade moves; the next "
    "analysis sets each masked file's panel time beside its ratio of graded to local time."))
E.append(entry(
    "P03-16", 3,
    "(Operator's layer.) The brief taught a doctrine the record did not bear out ('after one pass the settings are "
    "spent; from there what can still raise the best is a different construction ... PROFILE it if it loses'), told "
    "the player not to tune by ties, and gave the probe one cautious paragraph while every late raise traced to "
    "one. A CHECK ran before nearly every MEASURE.",
    [f"{READ}/masked-t2-B.md: e86 and e96, one setting each on new routines found by probes, +0.81 and +0.70; {READ}/causal-t1-B.md: two one-line settings, +0.50 and +0.52",
     f"{T2} runs.tsv: 40 to 56 CHECKs a trial, 7 to 13 minutes; {READ}/masked-t1-B.md: 'a failed sweep costs 5.5 s, so they bought nothing'",
     f"{READ}/masked-t2-C.md: 'the brief says not to tune by ties'"],
    "Rewrite the brief's sections on the actions, the rank and the clock: PROBE as the instrument for the parts "
    "(each routine alone, a part of the candidate beside the same part of the banked best, a grid of settings, on "
    "more than one shape); taking a part out; the verdicts, with NEW BEST by range and the second look at a tie; "
    "what to spend the clock on (first, an implementation of your own, before anything else is measured; named "
    "ideas at the price of a sweep; after a change of structure wins the settings "
    "are open again; find which part of a win won; when no idea is left, measure; a limit is a conclusion); CHECK "
    "only when it is cheaper than the sweep it guards; the notes keep an ACCOUNT of where the time goes under "
    "Verified and every limit under Assumed. No sentence states a fact from a trial or a grade.",
    "implemented", ["pack/prompt/BRIEF.md"],
    "In pass 03 CHECKs number under 30 a trial (pass 02: 40 to 56), at least half of the trials' notes hold an "
    "account of the banked file's time by parts with event ids, and after each raise that came from a change of 15 "
    "lines or more at least one candidate of at most 3 lines follows within ten paid actions in most cases."))
E.append(entry(
    "P03-17", 3,
    "P02-20's condition was met: no trial compared anything on a part of the sweep by index, and the profile's top "
    "group was the same block of long cases every time.",
    [f"tools/acct.py: 0 `MEASURE cases=idx:` in four trials", "passes/pass-02/fable/PROPOSALS.json P02-20"],
    "Add a split of PROFILE's top group by case index (or two fields crossed).", "rejected", [],
    "If pass 03's players take parts out and probe parts (P03-12, P03-16) and still never look inside the long "
    "group, pass 04 adds the split of the top group.",
    reason="A finer split by cases answers 'which cases' more finely, and the record shows that the question the "
           "players could not answer was 'which routine' and 'what share is not my routines'. Those are answered "
           "by the probe of parts and by taking a part out; another form of PROFILE would be another thing to buy "
           "by rote."))
E.append(entry(
    "P03-18", 3,
    "A tie that is better on a case list of the player's own (not on the harness's panel) still cannot be banked.",
    [f"{READ}/masked-t2-B.md: the player's six-case list"],
    "A `range=NAME.json` parameter of MEASURE: on a tie, time the candidate and the banked best on the player's own "
    "list and bank the candidate when it is clearly faster there.", "rejected", [],
    "If a pass-03 player shows a file faster on a list of its own, tied on the sweep and equal on the panel, and "
    "cannot bank it, pass 04 adds the parameter.",
    reason="A player can write a list that favours anything, and a parameter is one more thing to learn. The panel "
           "extended by the shapes the two pass-02 players found (P03-15) covers both cases in the record with no "
           "new parameter."))
E.append(entry(
    "P03-19", 3,
    "A NEW BEST action costs 45 to 62 s against 17 to 20 s for a sweep (the file swept again, a second seed, the "
    "panel): 6 to 18 minutes a trial. The second sweep at the main seed could be skipped when the gain is many "
    "bands wide.",
    [f"tools/acct.py: MEASURE/banked 9.3, 6.2, 7.8 and 17.7 minutes"],
    "Skip the second main-seed sweep of a confirmation when the gain is above three bands.", "rejected", [],
    "Pass 03's confirmations again cost under a sixth of the tool time in three of four trials.",
    reason="That sweep is also where the run's spread is read from (a pair at one seed), and the banking path is "
           "the one place where a defect costs the whole grade: 44 raises, none invalid, none unconfirmed in pass "
           "02. Two to four minutes a trial do not pay for the risk."))
E.append(entry(
    "P03-20", 3,
    "The notes passed their cap in three trials (41.5 to 45.6 kB against 40,000), mostly one bullet per experiment, "
    "and the registry said a probe gives 24 readings where the script reads 12.",
    [f"{T2}/*/app-runs/assay-trial/run/.assay/NOTES.md sizes; {READ}/causal-t2-C.md: 'from s09 the status showed only the first 120 lines'"],
    "Notes cap 60,000 characters; the brief says that one line per experiment is what makes the notes too long to "
    "read and that `ktried` holds that table; the registry's descriptions of MEASURE, PROFILE and PROBE say what "
    "the actions now do.",
    "implemented", ["pack/world/registry.json", "pack/prompt/BRIEF.md"],
    "In pass 03 no notes file passes 60,000 characters, and at least two of four stay under 30,000."))

# ---------------------------------------------------------------- level 4
E.append(entry(
    "P03-21", 4,
    "The player's model of the parts was never where the world could grade it or a later session could trust it: "
    "predictions on probes and profiles were a bare `passed = True`; limits, rules of thumb and one-sweep closures "
    "sat under Verified with no event; the notes copied the record and held no account of where the time goes.",
    [f"{READ}/causal-t1-B.md: all 43 predictions on CHECK, PROFILE and PROBE were `ch passed = True`",
     f"{READ}/causal-t2-A.md: 'Roofline check' and 'Model correction' under Verified; {READ}/masked-t2-B.md: 'No-transpose store does NOT help' under Verified from a 4% probe difference, banked later for +0.55",
     f"{READ}/masked-t1-C.md: 'closed' 37 times under Verified, 0 under Assumed; a stale Assumed line misled s06"],
    "Give the layer what it needs from above and leave the writing to the player: the readings `last.raw_ms` and "
    "`last.cut_ms`; the trail's `paid`, `probes_since`, `cuts` and `tie_left`; a worked example in the brief of "
    "declaring and predicting a probe's reading (placeholder numbers); the notes rule (the ACCOUNT by parts with "
    "event ids under Verified; every limit, rule of thumb and one-sweep closure under Assumed); and `kstart` counts "
    "the lines under the notes' Verified heading that cite no event and quotes the first, so that a fresh session "
    "reads them as Assumed.",
    "implemented", ["pack/prompt/BRIEF.md", "pack/bin/kstart (unsourced_verified)", "pack/world/kernel_world.py (observation)"],
    "In pass 03 at least a quarter of PROBE predictions name a number (pass 02: none in the sessions counted), and "
    "`kstart`'s NOTES line appears in under half of later sessions by the second hour (the lines it names get an "
    "event id or move). If probes are still predicted with `passed = True` alone in every trial, pass 04 declares "
    "one probe reading for the player at the start."))
E.append(entry(
    "P03-22", 4,
    "States could be declared for the player (the parts, the cut), or a PROBE refused when its prediction names no "
    "number.",
    ["as P03-21"],
    "Declare states for the player in launch.sh, or refuse a vacuous prediction on a PROBE.", "rejected", [],
    "See P03-21's last sentence.",
    reason="The names of a probe's readings are the player's own and differ by design, so a state declared for it "
           "would bind nothing; and a refusal is a demand, which this player answers in form (P03-05)."))
E.append(entry(
    "P03-23", 4,
    "The kernel's state mechanics, the grammar and the verifier contract.",
    [f"{T2}: 642 paid actions, all predicted, 0 mis-references, 0 ungated; every reading the players declared (passed, ms, gain) graded as written"],
    "No change.", "no_change", [],
    "Pass 03's journals again show no mis-reference and no ungradable prediction on a declared reading, apart from "
    "`gain` predicted on an action that has none.",
    reason="Checked: the journals of the four trials for mis-references and ungradable outcomes, and the receipts "
           "for the new readings' names (`raw_ms`, `cut_ms`) clashing with a declared state. Nothing at this "
           "layer's mechanics broke; what broke is what the players chose to put there (P03-21)."))

# ---------------------------------------------------------------- level 5
E.append(entry(
    "P03-24", 5,
    "The supply of ideas. Each trial's design is one family fixed in its first 5 to 20 minutes, every later "
    "construction rearranges it, and the same three ideas head every fresh list. The player says so itself.",
    [f"{READ}/masked-t2-B.md: 'Anything I could write now is a variation on a family that already lost'; {READ}/masked-t1-B.md: 'I have no candidate I believe in'",
     "passes/pass-02/trials/RESULTS.md: causal 84.4 and 88.8% of best, three causal trials of two passes within 2.5% of each other locally"],
    "None at this level: the model, its effort and what it knows of fast routines of this kind are fixed, and the "
    "harness may not supply a design.", "out_of_scope", [],
    "With holds that end sooner, lenses for fresh sessions and instruments for the parts, at least one pass-03 trial "
    "per task improves on its task's best grade so far (107.6 ms causal, 56.10 ms masked), and at least two of the "
    "four reach the reward band. If the lens sessions produce different lists, the parts are measured, and the "
    "causal trials again end at 43.5 to 45 ms locally, that is this model's design on that task, and the harness "
    "has nothing further to give there.",
    reason="Level 5: the harness cannot fix it."))
E.append(entry(
    "P03-25", 5,
    "The player's expectation of what a change will do is near chance and off by factors, and it stops on that "
    "expectation ('no idea I expect to win') within 18 to 24 minutes. Held, it complies in whatever form is counted.",
    ["tools/acct.py: signed gain predictions that held: 3 of 24, 2 of 13, 7 of 26, 7 of 25", f"{READ}/causal-t2-C.md: all 8 loss predictions missed low by 3 to 20 times",
     "first stops at 24.0, 18.1, 23.7, 24.4 minutes (stop_gate.log.jsonl)"],
    "None at this level.", "out_of_scope", [],
    "In pass 03 the player again tries to end its turn before minute 30 in at least three trials, and its signed "
    "gain predictions again hold under a third of the time. A new form of compliance appears at least once: a "
    "measurement bought to clear a line of NOT YET MEASURED and not used. What changes is its price: seconds, "
    "against the minutes of a candidate and its split.",
    reason="Level 5: the harness cannot fix it; it can stop paying for the form (P03-07)."))


def main() -> None:
    ids = [e["id"] for e in E]
    assert len(ids) == len(set(ids))
    assert {e["level"] for e in E} == {1, 2, 3, 4, 5}
    for e in E:
        assert e["status"] in ("implemented", "rejected", "no_change", "out_of_scope"), e["id"]
        assert e["status"] == "implemented" or e["reason"], e["id"]
        assert e["status"] != "implemented" or e["changes"], e["id"]
    (HERE / "PROPOSALS.json").write_text(json.dumps(E, indent=1, ensure_ascii=False) + "\n")
    counts = {}
    for e in E:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    rows = ["Every entry of the ledger (`PROPOSALS.json`, which holds the full text, the evidence and what each test "
            "showed). Level 3 entries marked (op) act on the operator's layer: the prompts, the session policy, the "
            "Stop gate.", ""]
    notes = HERE / "ledger_notes.md"
    if notes.is_file():
        rows += [notes.read_text().strip(), ""]
    rows += ["| id | level | status | the change | its prediction for pass 03 |", "|---|---|---|---|---|"]
    for e in E:
        level = f"{e['level']} (op)" if e["where_reasoning_broke"].startswith("(Operator's layer.)") else str(e["level"])
        rows.append(f"| {e['id']} | {level} | {e['status']} | {e['proposal'].replace('|', '/')} | {e['prediction'].replace('|', '/')} |")
    rows += ["", f"{len(E)} entries: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items(), key=lambda kv: -kv[1])) + "."]
    analysis = HERE / "ANALYSIS.md"
    text = analysis.read_text()
    start = text.index("## 5. Proposals")
    end = text.index("## 6. Limits")
    analysis.write_text(text[:start] + "## 5. Proposals\n\n" + "\n".join(rows) + "\n\n" + text[end:])
    print(len(E), counts)


if __name__ == "__main__":
    main()
