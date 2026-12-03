#!/usr/bin/python3
"""build_ledger.py: writes PROPOSALS.json for pass 07 from the entries below and `tested.json` (what each test
showed), and prints the table of ANALYSIS.md section 5."""
import json, sys
from pathlib import Path

here = Path(__file__).resolve().parent
tested = json.loads((here / "tested.json").read_text()) if (here / "tested.json").exists() else {}
T = "passes/pass-06/trials/"
C1, C2, M1, M2 = T + "kernel-causal-attention/t1", T + "kernel-causal-attention/t2", T + "kernel-masked-attention/t1", T + "kernel-masked-attention/t2"
R = "passes/pass-07/fable/readers/"
E = []


def add(id, level, status, broke, evidence, proposal, prediction, changes=None, reason=None, short=None):
    E.append({"id": id, "level": level, "where_reasoning_broke": broke, "evidence": evidence, "proposal": proposal,
              "status": status, "reason": reason or "", "changes": changes or [],
              "tested": tested.get(id, "untested: not built" if status != "implemented" else "untested"),
              "prediction": prediction, "_short": short or proposal})


# ---------------------------------------------------------------- level 1
add("P07-01", 1, "implemented",
    "The manual's habits were followed where they were wrong or silent. 'Start the split from the floor' did not say on what file: one trial took the floor on a stand-in, read it 9.7 ms too high for 106 minutes and filed the mismatch as a rule ('cuts are upper bounds, not shares'). Nothing said that the parts must add up, so the two masked accounts left out the largest part (17 and 22 ms of per-call work outside the routines). 'What your construction assumes beyond the promises is a debt ... make the construction check it' was applied to a property the statement promises. Nothing said that what a construction adds grows with the input.",
    [C1 + " exp 002 (floor 24.08 on a stand-in), e145 (14.38 at minute 108.6); notes 'they are not additive; I'll note that rather than force it' (" + R + "causal-t1-A.md, break 1)",
     M1 + " e9 to e11 (cuts 5.5, 6.8, 6.0 of 35 ms of work); exp 059 and exp 110 came from the part in no cut (" + R + "masked-t1-A.md, masked-t1-B.md)",
     M2 + " e21, e24, e46 ('~18 ms of glue in run()' at minute 22, dropped after one build, +10.95 ms at minute 60); e4 --because 'element mask read per tile so no block-structure promise is assumed' (" + R + "masked-t2-A.md)",
     M2 + " exp 080: a buffer of batch x heads x length^2 elements, never run above the built-in list's largest size (" + R + "masked-t2-B.md, masked-t2-C.md section (d))"],
    "Constitution, section 'Worlds that end at a clock': the floor is taken on the result itself, with nothing else changed; the parts must add up to the total minus the floor, a sum above it means the floor is not one, a sum far below it leaves a remainder that is a part like the others; a fact the statement states is a promise and not an assumption, to be built on unchecked; what a construction adds grows with the input and its law of growth is measured at the largest input of the range; settings are searched again after a rebuild; a small change that costs far more than its size is a lead; an enumeration is not a count to empty and a use that could not matter was not a trial; a change is priced by its part times the share of the inputs it applies to, and no build expected to lose is made to have a build.",
    "In pass 07 no notes file carries a sentence that cuts 'are upper bounds' or 'are not additive' as a rule (pass 06: two of four), and every trial's ACCOUNT at minute 60 names a remainder or has parts that sum to within a quarter of the banked time minus the floor. At least one masked trial uses, by minute 30, the uniformity of a block that the mask's maker builds uniform without reading its elements (pass 06: minute 47 in one trial, never in the other). If neither masked trial does, the sentence has failed to reach the draft in three passes and the draft is the model's (P07-25).",
    changes=["assay commit 5e54807 (CONSTITUTION.md)"],
    short="Constitution: the floor is taken on the result itself and the parts must add up (a remainder is a part); a stated fact is a promise, not an assumption; what a construction adds has a law of growth; settings again after a rebuild; an enumeration is not a count to empty; price a change by its share.")

add("P07-02", 1, "rejected",
    "A result far from its prediction was reverted with a cause written under Assumed and not measured, in every trial: seven misses of 2 to 24 ms in one masked window, six steps of about 0.9 ms in the other masked trial, losses of 4 to 10 ms from one to six lines in both causal trials.",
    [M1 + " sessions 4 to 9: 0 probes, 0 cuts in 37 actions (" + R + "masked-t1-C.md break 1)", M2 + " exp 096 to 107 and 129 (" + R + "masked-t2-C.md break 3)",
     C1 + " e57 (-10.59 from six lines), e105, e118, e128 (" + R + "causal-t1-B.md, causal-t1-C.md)"],
    "A manual rule, enforced by a module in block mode, that the action after a miss of more than ten bands must be a probe or a part taken out.",
    "The open item of P07-04 names the one surprise by its experiment number and is cleared by a probe or a cut. If in pass 07 fewer than two trials follow such an item with a probe within five paid actions, the next step is this demand, with the RSI paper's warning that block-mode demands produce compliance in form.",
    reason="The manual already says it three times and the brief once; the RSI paper and five passes of this arm show a demand served in form (a probe on one shape, unrelated to the line). The advisory that names the experiment is the cheaper test of whether naming is enough.")

# ---------------------------------------------------------------- level 2
add("P07-03", 2, "implemented",
    "No code compared the player's cuts with the work they divide. The status repeated a wrong floor in every line for 106 minutes, and in both masked trials the readings sent 19 to 25 candidates to 'the routine with the largest cut' while the next gains (2.44 + 1.02 ms in one, 10.95 ms in the other) sat in a remainder that no cut had priced.",
    [C1 + " MODULE pace 'THE FLOOR ... 24.08 ms (exp 002) ... 22.57 ms of the banked time is your work' in every status; cuts 11.66 + 18.89 + 9.97 at minute 9.9 against 30.9 ms of work",
     M1 + " minutes 24.7 to 40: 25 actions for 0 ms on the backward; exp 059 (+2.44) from the unlisted plan (" + R + "masked-t1-A.md break 2)",
     M2 + " sessions 3 to 10: 19 of 28 candidates on one gradient routine, both raises elsewhere (" + R + "masked-t2-C.md break 2)"],
    "The trail computes `parts`: the cuts of single parts taken over the last three raises, against the banked time minus the floor. Above 1.2 times the work: an open item that the floor is not the player's file with its routines out (or two cuts overlap), to be taken again. Below 0.75 of it: an open item that names the remainder in milliseconds as a part to take out and read. Both stand in the status's OPEN and in the gate's note, and both are cleared by a measurement. THE FLOOR says that it is a floor only if that file was the player's own with every routine out.",
    "In pass 07 no trial holds, for more than twenty minutes after its routines were first cut, a floor more than 3 ms above the smallest all-out time it later measures (pass 06: 106 minutes, 9.7 ms). In each masked trial whose routine cuts leave more than a quarter of the work unpriced, the remainder item is printed by minute 30 and a cut of the remainder or a raise that names it follows within ten paid actions. If the item stands in more than twelve consecutive gate notes of a trial, it has become an item no action clears and pass 08 ages it out.",
    changes=["pack/world/kernel_world.py (trail `parts`, open_items, record `cut_ms`)", "pack/world/pace.py (_open, THE FLOOR)"],
    short="The trail compares the cuts of the parts with the banked time minus the floor: a sum above it names the floor as suspect, a sum far below it names the remainder as a part.")

add("P07-04", 2, "implemented",
    "A small edit that lost several bands was never looked into (P06-07's prediction held: at most one such miss a trial was followed by a probe).",
    [M2 + " six steps of about 0.9 ms, 'a probe was named six times and never bought'", M1 + " seven misses of 2 to 24 ms, 0 probes", C2 + " e28, e39 (-4.20, -7.92) reverted with a note line each (" + R + "causal-t2-A.md)"],
    "The trail names the newest candidate since the best moved that changed three lines or fewer and lost five bands and 3% of the banked time with no probe and no cut after it: an open item with its experiment number, cleared by a PROBE or a part taken out, aged out after twelve candidates.",
    "In pass 07 at least two trials follow a named surprise with a PROBE or a cut within five paid actions (pass 06: one trial, once), and at least one raise of the pass has a --because that cites such a probe. If the probes bought under the item do not time the changed part beside the banked one in three trials, the item was served and the habit stays the model's (P07-25).",
    changes=["pack/world/kernel_world.py (trail `surprise`, open_items)", "pack/world/pace.py (_open)"],
    short="An open item names a small edit that lost several bands and was not looked into; a probe or a cut clears it.")

add("P07-05", 2, "implemented",
    "Settings were chosen for a structure that was then rebuilt, and the one reading that paid in a causal trial came last. One pipeline setting kept from a probe of the file before a rebuild was worth 1.47 ms twenty minutes later; grids by probe bought 5.0 ms in the other causal trial where one-value sweeps bought nothing; four cells a grid had shown losing were swept again by sessions that could not see the grid.",
    [C1 + " exp 012 probed the routines of exp 007, exp 013 rebuilt them, exp 069 +1.47 at minute 52.4, 2.4 minutes after SETTINGS was handed as the fifth reading (" + R + "causal-t1-A.md break 3, causal-t1-B.md)",
     C2 + " two grids (190 s) bought +1.29 and +3.71 (" + R + "causal-t2-A.md)", M2 + " session 1: 14 one-value setting sweeps, 10.5 minutes, 0 ms"],
    "The trail names `grid`: a raise of fifteen changed lines or more banked with no probe since, once four candidates were swept on it: an open item, cleared by a PROBE. The settings reading is third in the deck and is handed again after such a rebuild (P07-16).",
    "In pass 07 each causal trial banks at least one raise within five paid actions of a grid PROBE after minute 20 (pass 06: +1.47 and +0.30), and one-value sweeps of a setting cell that an earlier probe of the same structure showed losing are under five a trial. If the item is cleared by probes that are not grids in three trials, it is served and pass 08 drops it.",
    changes=["pack/world/kernel_world.py (trail `grid`, open_items)", "pack/world/pace.py (_open)", "pack/bin/kstart (choose)"],
    short="An open item says when the banked file was rebuilt and no probe has run since: its settings are of the file before.")

add("P07-06", 2, "implemented",
    "Two sentences of the module said things the record did not hold. 'Of the 12 raises, 12 were candidates whose gain you had predicted at zero or below, or not at all' was eleven times a prediction of `ms` in place of `gain`; 'what you expect of a change has not been a guide in this run' was printed while the player's sign was right on 13 of 13 predicted losses, and was used to ask for builds it had rightly predicted to lose.",
    [M1 + " gate notes: '12 of 14 raises ... or not at all' (" + R + "masked-t1-C.md (g), masked-t1-B.md)", C1 + " sessions 4 to 7: 13 of 13 predicted losses right, 4.4 tool minutes (" + R + "causal-t1-C.md)"],
    "A raise counts as unforeseen only when its gain was predicted at zero or below in so many words; the status's expectations sentence states the counts and what to do with a result far outside the band, and no longer says that expectation is no guide; the sentence is out of the gate's note. SMALL CHANGES names the open items instead of 'a larger build'.",
    "In pass 07 no reader finds the expectations sentence false of its player, and the count of 'unforeseen' raises is at most a third of the raises in every trial. No candidate's --because says it was built because the gate or the status asked for a larger build (pass 06: at least nine such builds).",
    changes=["pack/world/kernel_world.py (expectations, hold_note)", "pack/world/pace.py (_expectations, _small_run)"],
    short="The expectations sentence says only what the counts show and leaves the gate's note; a raise is unforeseen only when its gain was predicted at zero or below.")

add("P07-07", 2, "implemented",
    "The coverage ledger's count was served. 'One measured file that holds the name takes it off the list' made the cheapest use the last one: in both causal trials every name that states a fact to the compiler was closed by one use that could not matter (two facts true by construction; a fixed loop of one trip; hints on offsets that feed two small masked loads), and none was tried again. The last one or two names stood in 11 to 19 gate notes of each trial, were argued away in nine to twelve stop messages and were cleared by insertions the player called no-ops. The documentation `kmenu` printed for the last names came from another package.",
    [C1 + " exp 022, 023, 035 to 037 (all ties, minutes 19.5 to 29.6); e58, e59, e112 declared no-ops (" + R + "causal-t1-A.md table of names)",
     C2 + " e34, e37, e44: 'each stand in exactly one file' of 130 (" + R + "causal-t2-A.md)",
     M1 + " 13 names, 12 sweeps, 3 compile failures, 0 ms; five sweeps wrapped an unchanged value (" + R + "masked-t1-A.md)",
     "kmenu: 'min: aten::min [torch/onnx/...]' (" + R + "causal-t1-B.md, causal-t2-C.md)", "P06-03's own conditional: the names all measured by minute 60 in both causal trials, and both ended above 43.4 ms"],
    "`kmenu` is a reference: no reading waits for it, the gate's note and OPEN no longer count it, and its closing text says how a name is tried (where it changes what a routine computes or what the compiler is told about a value the loops run on; names that state facts tried together, every fact known about the costliest routine's loop values in one build, then split). The documentation is read from the package that defines most of the whole group, not of the names left.",
    "In pass 07 no gate note names `kmenu`, and fewer than three sweeps a trial are insertions that the player's own --because calls a no-op (pass 06: 3 to 5). At least one causal trial sweeps a file that states three or more facts about the loop values of its costliest routine at once. If neither causal trial sweeps any unused name of the language after minute 20, the reference is read by nobody and the 3.99 ms that pass 05's ledger found once is given up knowingly: pass 08 then weighs a reading that asks for the facts and not for the names.",
    changes=["pack/bin/kmenu", "pack/world/menu.py (describe_group)", "pack/world/kernel_world.py (open_items: no menu item)", "pack/world/pace.py", "pack/bin/kstart (the reading is gone)"],
    short="`kmenu` is a reference: nothing counts the names off, no reading and no gate item waits for them; facts for the compiler are tried together; the documentation comes from the group's own package.")

add("P07-08", 2, "rejected",
    "The account in the notes was kept by hand and disagreed with the cuts in two trials (P06-22's conditional: 'if two do, pass 07 computes the account').",
    [C1 + " parts 29.8 ms against 22.5 ms of work", M2 + " single cuts 15.9 ms against an all-out cut of 10.96 ('cuts are not additive here. Assumed')"],
    "Let the player name what each cut removed (`part=NAME`) and print the account from the record.",
    "With the consistency check of P07-03, no notes file of pass 07 ends with parts that sum to more than 1.2 times the work above the floor. If two do, the check was read and not acted on, and naming the parts in the action is next.",
    reason="What went wrong was not the arithmetic but two facts code can state without names: the cuts exceed the work (the floor is wrong), or fall far short of it (a remainder). P07-03 says both; a `part` parameter would add a field to every cut and a way to mislabel it.")

add("P07-09", 2, "rejected",
    "Large builds were aimed at a quarter of the sweep (one head dimension, the shorter lengths) and judged on the total; no profile by another field than length was ever bought.",
    [C2 + " ANOTHER WAY round 2 built for one head dimension, 28% of the sweep (" + R + "causal-t2-C.md)", C1 + " stored-intermediate builds covered about 11 of 46.6 ms (" + R + "causal-t1-B.md)"],
    "A module that multiplies a routine's cut by the share of cases a build applies to and prints the most the build can win.",
    "With the sentence in the brief, the manual and the reading ('price a build: its part's cut times the share of the cases it applies to'), at least one trial of pass 07 buys a PROFILE by a field other than length before or after a build for some cases only. If none does, the price is not something this player computes.",
    reason="Code cannot know which cases a build applies to: that is in the player's branch conditions, not in the record.")

# ---------------------------------------------------------------- level 3: the binding
add("P07-10", 3, "implemented",
    "A banked file was graded invalid, the first since pass 00, and the confirmation could not have seen its two size-dependent properties. From exp 080 on the file keeps a buffer with one tile-sized block for every pair of row tile and column tile per batch and head (2 bytes x batch x heads x length^2; peak allocation 3.4 to 4.29 GiB at that banking) and computes its index inside the routines in the default integer width. The largest case of the built-in list and the largest of the range panel have the same batch x heads x length^2 (2^29 elements): no run of the trial was larger than the built-in sweep. The player wrote nothing about how the buffer grows and ran no check of its own (0 CHECK, 0 case lists, `kcases` never run). The grader gives no reason, and the record cannot say this was the cause: the last raise (exp 129, one line of the forward's mask read, against a line of the player's own notes) is the other candidate, and its checked outputs are identical to its predecessor's on 213 cases.",
    [M2 + " result.json valid 0; exp 079 to 080 (gib 3.4 to 4.29); answers_dkdv.txt 'a write+read of ~0.27 GB per 8192 head group' the only sizing; " + R + "masked-t2-B.md (d), masked-t2-C.md (d)",
     "pack/world/panels/kernel-masked-attention.json: largest batch x heads x length^2 = 5.4e8, the built-in list's own; the causal task's public built-in list holds a case of 4.3e9",
     "P06-12's and P06-21's predictions ('no banked file fails the graders' checks'): refuted"],
    "A scale list per task where the built-in list does not hold the joint corner (masked: one case at the longest length with three batches and sixteen heads, values the panel already uses). A file of the player's own is run on it untimed the first time it passes a full sweep (a reading in the receipt) and at every confirmation (a failure there is `unconfirmed`, with an error that names size). When the candidate computed its outputs and the tool could not evaluate the reference, the list is switched off for the run and refuses nothing. `CHECK cases=scale` runs it alone. A banking whose peak allocation is a tenth above the replaced file's says so in its receipt.",
    "In pass 07 no file is banked that fails the scale case, every banked masked file of the player's own has a passed scale run in its exp directory, and no trial is graded invalid. If one is graded invalid with the scale check passed, the cause is not size: what remains is a late small change against the player's own notes, which no instrument of the pack can see. The check costs at most 15 s a banking.",
    changes=["pack/world/kernel_world.py (scale_file, scale_outcome, act_tool, SPEC `scale`, MEMORY_RISE)", "pack/world/panels/kernel-masked-attention.scale.json", "pack/bin/kcases", "pack/prompt/BRIEF.md"],
    short="A scale list at the joint corner of the statement's range: a file of the player's own is checked there the first time it passes a sweep and before every banking; a rise of peak memory is said in the receipt.")

add("P07-11", 3, "implemented",
    "The rank compared a candidate of this minute with the banked file's sweeps of its banking, which were chosen for being low. One banked file's later sweeps ran 0.3 to 0.5 ms above its banking mean for 45 minutes, during which 8 of 23 'slower' verdicts lost 0.5 ms or less; another was banked on an outlier sweep (41.16, 39.51, 42.86) and five ties were then ranked SLOWER by 1.2 to 1.7 ms against a band of 0.21.",
    [C2 + " exp 027: banked at 47.11, later sweeps +0.52 and +0.32 (" + R + "causal-t2-A.md 'baseline drift', causal-t2-B.md)", M2 + " exp 035 (" + R + "masked-t2-A.md 'the false baseline')",
     "passes/pass-07/fable/tools output in ANALYSIS section 3 (later sweeps of each banked file against its banking mean)"],
    "A file's time is the mean of its newest four sweeps at a seed. The banked best is swept again beside a candidate that did not win when it has fewer than three sweeps at the main seed or its newest is eight candidates old; gain and band are then recomputed.",
    "In pass 07 the later sweeps of every banked file lie within one band of the value candidates were compared with at that time (pass 06: outside it for 45 minutes in one trial and after one banking in another), and no reader finds a run of ties ranked SLOWER against a banked time its own repeat does not reach. The cost is at most 15 extra sweeps a trial (about five minutes).",
    changes=["pack/world/kernel_world.py (file_time, standing, act_tool `stale`, BASE_WINDOW, BASE_STALE, BASE_FEW)"],
    short="The rank compares with the banked file's newest sweeps and sweeps it again beside a candidate every eight candidates.")

add("P07-12", 3, "implemented",
    "One trial learned the range through failed confirmations: five first files were refused by the panel at the end of their confirmations, 273 s in all, where the other masked trial ran three checks on a list of its own in 25 s.",
    [M2 + " exp 005, 007, 011, 012, 016 `unconfirmed` (" + R + "masked-t2-A.md)"],
    "Until a file of the player's own has passed the panel once, a confirmation begins with the panel's untimed check and stops there when it fails; `CHECK cases=range` of such a file counts; the brief says to run it before the first sweep of a new file.",
    "In pass 07 no trial spends more than 60 s in confirmations that the panel then refuses, and at least three of four first sessions run `CHECK cases=range` before their first own sweep.",
    changes=["pack/world/kernel_world.py (precheck, panel_ok)", "pack/prompt/BRIEF.md", "pack/bin/kcases"],
    short="The range panel's check comes first in a confirmation until an own file has passed it; `CHECK cases=range` is named in the brief.")

add("P07-13", 3, "implemented",
    "`ktried` hid what a fresh session needed. Builds that failed before timing were shown only with `-a`, the reason was matched as cut to 220 characters, and a probe showed four of its readings: the trial's one late raise was bought as 'not in ktried as a sweep' (false), a paired-loop build was rebuilt as 'never measured' after three compile failures of it, and four setting cells that a grid had timed as losing were swept again.",
    [C1 + " exp 139 = exp 078; exp 135 after exp 086 to 088; e98's cells re-bought (" + R + "causal-t1-D.md, causal-t1-C.md)", M1 + " sessions 5 and 6: `ktried` 'Output too large (34.5KB)' (" + R + "masked-t1-C.md)"],
    "`ktried` lists builds that did not run (with the last line of their error), searches the whole reason, prints every reading of a probe and where its full output is, and without a word shows the newest 60 lines and says so.",
    "In pass 07 no --because says 'not in ktried' or 'never measured' of a file, build or grid cell that the record holds, and no session gets an 'output too large' from `ktried`.",
    changes=["pack/bin/ktried"],
    short="`ktried` shows builds that did not run, searches the whole reason, prints all of a probe's readings and stays short.")

add("P07-14", 3, "rejected",
    "The invalid grade invites a stricter confirmation of every banked file: more seeds, more sweeps, or a fallback to the file banked before a late small raise.",
    [M2 + " exp 129: error values identical to exp 115's for every output of every case in three runs (213 cases)"],
    "A third and fourth seed at confirmation, or finalize keeping the best file that is older than fifteen minutes.",
    "No pass-07 file banked in the last fifteen minutes of a trial is graded invalid. If one is, with the scale check passed, the late small raise is the remaining candidate and pass 08 holds back raises of under twice their band in the last ten minutes.",
    reason="More samples of the same lists would have shown nothing: the checked results of the last raise were identical to its predecessor's. And a rule that throws away late raises throws away the two real ones of pass 06 (0.96 and 0.21 ms) on the evidence of one event whose cause is unknown.")

add("P07-15", 3, "no_change",
    "The registry, the adapter, the four actions, the hooks, the banking rule and the panels' cases were examined and left as they are.",
    ["all four audits clean: 151, 130, 150 and 143 paid actions, all predicted, 0 ungated", "hook refusals: 36 in one causal trial by a reader's count, 15 of them in the seven sessions of its last 18.5 minutes, each a fresh session relearning the command forms; two `sed` commands refused as naming `.assay`"],
    "No change.",
    "With fewer fresh sessions (P07-17) hook refusals are under fifteen a trial in pass 07. If the false `.assay` refusals of `sed` recur in three trials, the path rule is narrowed.",
    reason="The refusals are a cost of the session count, which P07-17 changes; the false `sed` refusals cost seconds (P06-16 again). No failure of pass 06 traces to an action the registry lacks.")

# ---------------------------------------------------------------- level 3: the operator's layer
add("P07-16", 3, "implemented",
    "(operator) The readings were served as a rotation. 11 to 17 hand-outs a trial where the ledger predicted nine at most; LINE BY LINE, ANOTHER WAY and REOPEN two to five times each, 12 of 17 in one trial on a banked file that had not changed, each labelled 'the banked file has changed since the last'; lists rewritten by four sessions with the same three struck answers; at least nine builds made to meet a count ('The gate has now blocked me four times, so I am making a build'; a file slowed on purpose; an answers file written after the measurement). The line counts of 'worked' turned real second builds of seven lines away and turned one idea away because it was not in the largest part. The order put what paid last: the promise question was first asked at minute 43 of one masked trial (2.58 ms) and never in the other; the settings grid was the fifth reading and the only one that paid in a causal trial.",
    ["lenses.json of the four trials: 17, 11, 15, 12 hand-outs", C1 + " sessions 7 to 10: 'IN HAND, NOT DONE' seven times, four lists with the same three struck answers (" + R + "causal-t1-D.md, causal-t1-C.md)",
     M1 + " exp 069, 070 under ANOTHER WAY at minute 47 (" + R + "masked-t1-A.md)", C1 + " exp 069 under SETTINGS at minute 52.4",
     C2 + " REOPEN round 3 in hand across four sessions; second builds of 7 lines against a threshold of 8 (" + R + "causal-t2-C.md)"],
    "Five readings, handed once each, in the order the records show them paying: what the statement promises (new, written, with what the file assumes beyond it); where the time is, with the floor on the player's own file and the remainder, then the largest part line by line; the settings by a grid; another way to do the largest part; what one build closed. No rotation: a reading comes again only when the banked file has changed (the settings after a rebuild with no probe since, the account after three raises or fifteen changed lines, another way after fifteen changed lines), and otherwise `kstart` says that none is in hand and names what the record holds open. The tests of 'worked' count written lists and measurements, not the lines of a build; ANOTHER WAY is done when its written answers say that the record already holds each. The first reading is announced in the receipt of the first own banking.",
    "In pass 07 at most eight readings are handed in any trial and none on a banked file unchanged since that reading's last hand-out. The promises list is written in every trial by minute 25 (pass 06: never before minute 43), and in at least one masked trial a raise's --because cites a line of it. `kstart` prints NONE IN HAND in at least two trials. No reader finds a build whose own --because says it was made to satisfy a reading or the gate (pass 06: at least nine). If the promises list is written and every line of it says 'used' in three trials, the first reading was served and the question does not reach this player in writing either.",
    changes=["pack/bin/kstart", "pack/world/kernel_world.py (the note at the first own banking)", "pack/prompt/BRIEF.md"],
    short="(op) Five readings handed once, promises first and settings third; no rotation on an unchanged file; tests of 'worked' without line counts; `kstart` can say that none is in hand.")

add("P07-17", 3, "implemented",
    "(operator) On a plateau the release rule re-contexted the run every few minutes. A session was released after three stops with no raise between them, whatever it had bought: 9 to 14 sessions a trial, a median of 3.7 to 5.1 minutes after the first, 4 to 7 starting in the last twenty minutes. Each re-read about 70 thousand characters, took 0.3 to 1.5 minutes to its first action (16 to 27% of the late windows), relearned the hooks (15 refusals in 18.5 minutes), and had lost why the last build had lost: one stored-intermediate design was rebuilt three times and one tile width five times, for losses of 0.6 to 32 ms. Releases came 12 s after a large build lost, and 2.8 and 8 minutes after raises.",
    ["sessions.json and stop_gate.log.jsonl of the four trials; passes/pass-07/fable/tools/p06.py", C1 + " sessions 8 to 14 (" + R + "causal-t1-D.md)", M1 + " release at minute 54.1 with 63 minutes left, eight paid actions between the blocks (" + R + "masked-t1-A.md break 4)",
     C2 + " sessions 4 to 10 (" + R + "causal-t2-C.md)", "P06-13's prediction (median of six minutes, at most four late sessions): refuted in three trials"],
    "The world's count of work under a hold (`hold.json`) rises with a raise of the banked best and, while the running session is younger than twenty minutes, with every new measurement. A session that keeps buying is kept for twenty minutes, raise or no raise; three stops in a row with nothing bought between them still end it; after twenty minutes the pass-02 rule (raises) applies. A session that starts in the last twelve minutes gets a card with the command forms it cannot guess (the prediction form, `ktried` as a bare command, no pipes), since it is told not to read the brief.",
    "In pass 07 no trial runs more than seven sessions (pass 06: 9 to 14), the median length of the sessions after the first is at least twelve minutes (3.7 to 5.1), and no session is released within three minutes of a raise. Sessions that start in the last twelve minutes issue no malformed command (pass 06: four sessions). If more than ten candidates a trial carry a --because that says they were made to answer the gate, the hold has bought pass 02's queue again and pass 08 returns to raises alone.",
    changes=["pack/world/kernel_world.py (record, session_minutes, KEEP_MINUTES)", "pack/bin/kstart (LAST)", "pack/prompt/RESUME.md"],
    short="(op) A session younger than twenty minutes is kept while it buys new measurements, raise or no raise; late sessions get a card with the command forms.")

add("P07-18", 3, "implemented",
    "(operator) The gate's note carried sentences no action could clear. Its closing sentence ('small edits ... are ties ... the next one is a larger build') was fixed text in every one of 189 blocks, printed 0.3 minutes after a one-line edit had raised the best by 0.96 ms and while larger builds went 0 for 16 on the causal task; its expectations sentence likewise; the `kmenu` item named a last name in 11 to 19 blocks of each trial. The items that did lead to raises were item (1), 'whatever you have named and not measured' (+0.74 in one trial), the reading in hand (+1.47) and 'a first build lost by little' (+2.44).",
    ["stop_gate.log.jsonl of the four trials: 'small' and 'ties' in 58 of 58, 45 of 45, 45 of 45 and 41 of 41 blocks", R + "masked-t2-C.md (g), causal-t1-C.md (g), masked-t1-B.md (g)"],
    "The note keeps item (1); two open items of the record that an action clears (the parts against the work, a surprise, settings of an older structure, ties to combine or sweep again, a first build that lost by little); and a pointer to `kstart`. The closing sentence, the expectations sentence and the `kmenu` item are gone.",
    "In pass 07 no sentence of the note other than item (1) and the `kstart` pointer stands unchanged through more than twelve consecutive blocks of a trial, at least one raise per task follows a block within three paid actions, and blocks answered with text only stay under a third outside the last six minutes (pass 06: 18 to 31%).",
    changes=["pack/world/kernel_world.py (hold_note, open_items)"],
    short="(op) The gate's note keeps item (1), two open items an action clears and the `kstart` pointer; the fixed closing sentence, the expectations sentence and the `kmenu` item are gone.")

add("P07-19", 3, "implemented",
    "(operator) The brief's own words sent players the wrong way. 'A design that assumes more than is promised ... make the file check it and take another correct path' was carried out on a property the statement promises (a first draft that re-read the mask element by element 'so no block-structure promise is assumed'; another called the same thing a virtue). 'Settings last' was contradicted by what paid (5.0, 2.8 and 2.2 ms from early grids). 'Take all of your routines out once (the floor)' did not say on which file. The predicted `cut` was misread as the raw time five times. The account had no remainder. Nothing named the cheap check of the panel.",
    [M2 + " e4 --because; " + M1 + " 'correctness doesn't rely on the block size being 64 or 128' (" + R + "masked-t2-A.md, masked-t1-A.md)", C2 + " e50, e52; " + M2 + " e52, e70, e101: the raw time predicted as `cut`", C1 + " exp 002"],
    "The brief: a fact the statement states or the input maker builds in is a promise, to be built on unchecked, and written at the top of the first file; sizes are the commonest debt; the floor is taken on a copy of the player's own file and the parts must add up, with the remainder as a part; settings by a grid and again after every rebuild; look before the next edit when a result is far from its prediction; price a build by its part and its share of the cases; a tie above zero is swept again or combined; `CHECK cases=range` before the sweep of a new file; `kmenu` as a reference; a later session reads the lists in `work/` and does not write them again.",
    "In pass 07 no first own file reads, element by element, an input structure that the statement and the input maker make uniform, in at least one of the two masked trials (pass 06: both did); no first session takes its floor on a file that is not its own with the routines out; and the first paid action comes within 1.6 minutes as before. If both masked drafts again re-derive the mask's structure at run time, the wording was not what kept the promise out of the draft.",
    changes=["pack/prompt/BRIEF.md", "pack/prompt/RESUME.md"],
    short="(op) The brief: a stated fact is a promise, not an assumption; the floor on the player's own file and the remainder; settings by a grid after every rebuild; the cheap checks named; a build priced by its share.")

add("P07-20", 3, "rejected",
    "(operator) Every trial's design was the one written from memory in its first minutes ('about 40 seconds'), and asked for another way the players gave the same three answers each time. A fresh session that writes a second implementation without reading the first would be a second draw of the draft.",
    [C1 + ", " + C2 + ": first own files banked at 59.9 and 58.5 ms, the same three-routine design; " + R + "causal-t1-A.md, causal-t2-A.md", M1 + ", " + M2 + ": 43.3 and 67.1 ms, 'the same design' (" + R + "masked-t2-A.md)"],
    "A reading handed to a fresh session on a plateau: write a second implementation cold, then compare the two files part by part.",
    "In pass 07 the first own files of the two causal trials are again within 10% of each other at their first banking, so a second draw of the draft would have returned the first. If the two masked first files again differ by more than a third and the slower trial is still more than 5 ms behind the faster at minute 45, pass 08 builds the cold draft for that case.",
    reason="The two causal drafts of pass 06 were one design at one speed; what separated the trials of this arm (41.5 to 47.8 ms) was found after the draft, in settings and details. The two masked drafts were also one design; the 24 ms between them was a load form and per-call work that the slower trial removed itself by minute 67. The record gives no case where a second draw would have differed in kind.")

add("P07-21", 3, "rejected",
    "(operator) P06-13's conditional: 'if the causal trials again run six sessions in their last twenty minutes, pass 07 widens the last-start window to ten minutes'. They ran seven and five.",
    [C1 + " exp 139 (+0.21) by session 11, started at minute 104.4; " + M2 + " exp 129 (+0.96) by session 7, started at minute 103.6, at its first action"],
    "`--last-start-seconds 600`.",
    "With sessions kept for twenty minutes (P07-17) no trial of pass 07 starts more than two sessions in its last twenty minutes. If three trials do, the window is widened.",
    reason="Both late raises of pass 06 were first actions of sessions started 13 to 14 minutes before the end, because they were fresh; a held last session that answers nine blocks with text is ended by the host and the whole window is lost. The count of late sessions is what P07-17 changes; the window stays four minutes.")

# ---------------------------------------------------------------- level 4
add("P07-22", 4, "implemented",
    "The declared state `cut` is the banked time minus the time of a wrong file, and five predictions gave the time itself: the floor forecast exactly (12.9 against 12.89) and graded a miss; the account's one graded belief was partly a grade of a unit.",
    [C2 + " e50 (" + R + "causal-t2-A.md (h), causal-t2-B.md (h))", M2 + " e52, e70 (" + R + "masked-t2-B.md (h))"],
    "A ninth declared reading, `raw` (`last.raw_ms`): the time of the wrong file. The floor is predicted as `raw`, a part as `cut`; the brief says which is which, and the notes' ACCOUNT lists the floor, each routine and the remainder.",
    "In pass 07 no prediction of a part taken out misses because the other quantity was meant (pass 06: five), and predictions of `cut` or `raw` hold in more than half of the timed wrong files of at least three trials (pass 06: 75%, 63%, 72%, 39%).",
    changes=["pack/prompt/BRIEF.md (the ninth state, the notes rule)"],
    short="A ninth declared state, `raw`: the time of a wrong file, beside `cut`; the ACCOUNT in the notes lists the remainder.")

add("P07-23", 4, "rejected",
    "The notes' Plan was kept by hand and went stale: a first-session line 'Remaining NEVER names' sent a last-minutes session to six actions on names swept an hour before; one session's only structural idea existed in a final message that no later session could see.",
    [M1 + " session 8 (" + R + "masked-t1-C.md break 4 and 5)"],
    "A Plan computed from the record, or a check that a Plan line leaves only with an experiment number.",
    "With the last-minutes card ('look it up with `ktried WORD` first') no session of pass 07 that starts in the last twelve minutes spends more than two actions on a Plan line the record had measured. The notes are again 25 to 36 thousand characters.",
    reason="The Plan is the player's own state; the cheap repair is where it is read (the card, `ktried` that searches the whole reason), and the brief now says that an idea only a last message holds is lost.")

# ---------------------------------------------------------------- level 5
add("P07-24", 5, "out_of_scope",
    "One design per trial, written from memory in its first minutes, and no working model of the compiled loop. Asked five times for another way to do the largest part, a player gave the same three answers; its alternatives were named correctly, built in half a minute and lost on first contact by 0.6 to 32 ms; 0 of 20 signed predictions of gain held in one run, 8 of 25, 7 of 15 and 4 of 24 in the others; the same fact for the compiler that was worth 3.99 ms in one pass-05 trial lost 0.36 ms in a pass-06 trial.",
    [R + "causal-t1-C.md, causal-t2-B.md, masked-t1-C.md ('What the harness could not have fixed')", "passes/pass-07/fable/tools/p06.py: gain predictions"],
    "None in the harness. P07-03 to P07-05 put what the record can show (the unpriced part, the unread surprise, the stale settings) in front of the player; they do not supply a design.",
    "In pass 07 the banked design of each trial is again the family of its first own file, and signed predictions of gain hold less than half the time in at least three trials.",
    reason="A level-5 failure: which designs the model can write, and how well it can forecast compiled code, are behind its API. The harness can change what the player is shown and when; it cannot change what the player knows.")

add("P07-25", 5, "out_of_scope",
    "The player ends its turn to report after one to three actions and misjudges the clock: first stop attempts at minute 22.5, 36.2, 24.7 and 33.5 with 81 to 95 minutes left; 'not enough time' at least eleven times in the last sessions of one trial beside the gate's 'a median of 0.7 min each'; 'about 6 minutes remained' with 19.7 left. The first drafts did not use what the statement promises, with the sentence in the brief and the manual.",
    [R + "causal-t1-D.md, causal-t2-C.md, masked-t1-A.md"],
    "None: the gate hands the turn back, which is what turned stops at minute 22 to 36 into 2.9, 0.2, 6.3 and 20.3 ms of later gains; the habit itself is the model's.",
    "In pass 07 every first session again tries to stop before minute 45 with more than an hour left, and at least five statements a trial say that the clock is too short for a build that the status prices at under a minute.",
    reason="A level-5 failure: the habit of reporting and stopping and the misjudged clock are the model's. The operator's layer already answers them (the gate hands every ended turn back, the status prices a build from the run's own record); no further change of the harness removes the habit.")

out = [{k: v for k, v in e.items() if not k.startswith("_")} for e in E]
(here / "PROPOSALS.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
levels = {e["level"] for e in E}
assert levels == {1, 2, 3, 4, 5}, levels
if "--table" in sys.argv:
    cut = lambda text: text if len(text) < 640 else text[:636].rsplit(" ", 1)[0] + " ..."
    for e in E:
        print(f"| {e['id']} | {e['level']} | {e['status']} | {e['_short'] if e['status'] == 'implemented' else e['proposal']} | {cut(e['prediction'])} |")
from collections import Counter
print(len(E), "entries:", dict(Counter(e["status"] for e in E)), file=sys.stderr)
