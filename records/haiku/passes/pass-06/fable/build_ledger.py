"""build_ledger.py: writes PROPOSALS.json for pass 06 and fills the proposals table of ANALYSIS.md.
The entries are below; `tested.json` (written after the smokes) holds what each test showed, by id."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T5 = "passes/pass-05/trials"
R = "passes/pass-06/fable/readers"
PACK = "passes/pass-06/pack/"
tested = json.loads((HERE / "tested.json").read_text()) if (HERE / "tested.json").exists() else {}

E = []


def entry(id, level, broke, evidence, proposal, status, prediction, changes=None, reason=None, short=None):
    item = {"id": id, "level": level, "where_reasoning_broke": broke, "evidence": evidence, "proposal": proposal,
            "status": status}
    if reason:
        item["reason"] = reason
    item["changes"] = changes or []
    item["tested"] = tested.get(id, "untested: " + ("not implemented" if status != "implemented" else "see PACK.md"))
    item["prediction"] = prediction
    item["_short"] = short or proposal
    E.append(item)


# ---------------------------------------------------------------- level 1
entry("P06-01", 1,
      "The manual's enumeration ('go through what the world offers place by place ... \"Does not apply\" is the world's "
      "to say') had no bound and no notion of a real trial. The players followed it to the letter: names inserted so "
      "that nothing changed, files built to be refused, a list that grew as it was served. And its 'second debt, of "
      "cost' taught that a design owes speed to inputs no measurement holds, with no sentence for the other half: "
      "what the statement promises is to be used. The manual already says that when small changes stop moving the "
      "total the next experiment is 'a different design', and names no way to get one.",
      [f"{T5}/kernel-causal-attention/t1: journal e95 ('its value is unused by the branches, so the expected result is a tie; it is measured as the placement the lens names'), e138, e141; {R}/causal-t1-B.md (58 placements, 25 identities, 0 raises)",
       f"{T5}/kernel-masked-attention/t1: digest s06:L68 ('identity by construction, a placement of the name only ... Not a meaningful speed test, only the name's coverage'); {R}/masked-t1-C.md (31 of 36 placements same-value rewrites)",
       f"{T5}/kernel-causal-attention/t2: journal e148, e153 (files predicted `passed = False`, built so that the check would say 'does not apply'); {R}/causal-t2-C.md",
       f"{T5}/kernel-masked-attention/t1: exp 006 (the first draft: the mask reduced on the host at every call and read element by element in every routine; 40.81 ms; no fallback); digest s01:L78 ('divides both block widths', never used); {R}/masked-t1-A.md",
       "runs.tsv of the four trials: after minute 60 one candidate of 15 changed lines or more a trial, none a raise"],
      "Constitution, 'Worlds that end at a clock'. (a) 'One sample is not the range': the statement cuts both ways: its "
      "promises about the inputs are yours to use and are written down before the design; what the construction "
      "assumes beyond them is a debt. The 'second debt, of cost' is gone. (b) 'When the named ideas end, enumerate': an "
      "enumeration is bounded: each thing the world offers gets one real trial where the total is largest; a trial "
      "is a change of what is done or of what the world is told, and an item put in so that nothing changes was not "
      "tried; a list that grows as you work it is a walk, not a count. (c) 'Spend the clock': a different design "
      "starts from the account taken again on the result held now and from three questions about the largest part "
      "(what it works out that another part also works out; what the statement promises that it does not use; what "
      "it does at a finer grain or more often than the result needs).",
      "implemented",
      "In pass 06 no session sweeps more than five candidates whose own `--because` says the change leaves every "
      "value the same (pass 05: 25, 31 and 26 in three sessions). In both masked trials the first banked "
      "implementation of the player's own does not read the mask element by element on tiles that the statement's "
      "block structure makes uniform, or the first session removes that by minute 30 (pass 05: never in one trial). "
      "If both masked first drafts are again above 38 ms and neither notes file lists the statement's promises "
      "before the draft, the sentence did not reach the draft and the lever is not the manual.",
      changes=["assay commit d6772e5 (CONSTITUTION.md, section 'Worlds that end at a clock')"],
      short="Constitution: the statement's promises are to be used and what goes beyond them is a debt (the 'debt of cost' is gone); an enumeration is bounded, one real trial each where the total is largest, and an item put in so that nothing changes was not tried; a different design starts from the account and three questions about the largest part.")

entry("P06-02", 1,
      "77 to 93% of the predictions on new candidates after minute 40 hold zero in their band and are graded as held. "
      "The meter the paper names ('specificity prices an empty prediction, not a vague one') is blind here as it was "
      "on ARC-AGI-3, for the fourth pass running.",
      ["passes/pass-06/fable/tools/p04.py on the four trials: zero-centred share 93%, 77%, 88%, 89%",
       f"{R}/causal-t1-A.md (0 of 55 gain predictions of session 1 exclude zero)"],
      "A manual rule, or a refusal in the pack, that a prediction of gain on a changed file must exclude zero.",
      "rejected",
      "If pass 06's predictions of `cut` (P06-17), which have no zero to hide in, hold within their band less than "
      "half the time in three trials, the player's model of where the time goes is as weak as its model of what a "
      "change gains, and a number demanded for `gain` would only be a guess with a sign.",
      reason="Pass 03 tried pressure on the form of the prediction and got bands that hold zero as the answer to it "
             "(P04-03). A refusal would be the pack overriding ASSAY's grammar, which admits the form; and the "
             "record shows no measurement skipped because of a zero band in pass 05: the candidates were swept "
             "anyway. The lever chosen instead is a reading that cannot be written with a zero band, the cut "
             "(P06-17).")

# ---------------------------------------------------------------- level 2
entry("P06-03", 2,
      "The coverage ledger counted every admitted name in every routine. The count rose as it was served (every "
      "placement opened the same name in the other routines), number types and aliases counted as names, and "
      "re-placements stood before names never tried. It was worked as a queue in all four trials, a quarter to a "
      "third of all paid actions. First placements of a name still paid (3 raises in 13 in one session, among them "
      "3.99 ms); re-placements paid once in more than thirty. The players opened one or two docstrings for 20 to 40 "
      "placed names.",
      [f"{T5}/kernel-masked-attention/t1: sessions/stop_gate.log.jsonl ('24 routine placements never measured' at 18:55, 39 and 40 later, 57 at minute 99.6); {R}/masked-t1-C.md",
       f"{T5}/kernel-masked-attention/t2: gate log (8, 28, 54, 38 placements owed); {R}/masked-t2-C.md (42 placements in 21.9 minutes, 0 raises; one name refused by the build three times: e127, e166, e169)",
       f"{T5}/kernel-causal-attention/t1: {R}/causal-t1-B.md (22 entries at minute 46.1, 30 at 61.6 after 28 actions; 26 numeric type names placed; docstrings opened for 2 of 21 names)",
       f"{T5}/kernel-causal-attention/t2: journal e108 (a NEVER name, predicted 0 ± 0.4, +3.99 ms at minute 76.7; printed under NEVER five times from minute 17.9); {R}/causal-t2-B.md ('first placements raised 3 times in 13; re-placements once in more than 30')",
       "passes/pass-05/fable/PROPOSALS.json P05-04: 'if a trial sweeps more than 40 placements for no raise, the list has become this pass's retune and pass 06 caps it at the largest routine'"],
      "`world/menu.py`: the count the status and the gate carry is the names no measured file ever held, with the "
      "names that spell a number type left out by a pattern (`open_names`): it can only fall, one sweep a name. "
      "`bin/kmenu` prints NEVER with the first lines of each name's own documentation and the place it is defined, "
      "read at run time from the package the banked file imports (`describe_group`: the package's own words, "
      "nothing added, every name alike); ONCE and KEPT are printed below as a reading, not a list to work off. The "
      "closing text says what a trial is (a change of what is computed or of what the compiler is told) and that "
      "an insertion that changes nothing is not swept.",
      "implemented",
      "In pass 06 the `kmenu` count in the gate's notes never rises within a trial, and no trial sweeps more than "
      "25 candidates whose `--because` names a `kmenu` line (pass 05: about 73, 52, 69 and 62). In each causal "
      "trial every name under NEVER that takes a condition or a fact about a value has been measured in the "
      "routine with the largest cut by minute 60 (pass 05: minute 76.7 in one trial, in the wrong routines in the "
      "other). At least one raise per task again has a `--because` that names a NEVER name. If the NEVER names are "
      "all measured by minute 60 in both causal trials and both again end above 43.4 ms locally, the language's "
      "names have no more to give this player and pass 07 takes the reading out of the deck.",
      changes=[PACK + "world/menu.py (TYPE_NAME, open_names, imported_places, describe, describe_group; count['open'])",
               PACK + "bin/kmenu (NEVER with documentation; ONCE and KEPT as a reading; the THEN text)",
               PACK + "world/kernel_world.py (trail: `menu` is the bounded count)"],
      short="The coverage ledger's count is bounded: the names no measured file held, number types left out; it only falls. `kmenu` prints each such name with the first lines of its own documentation; ONCE and KEPT are a reading, not a list.")

entry("P06-04", 2,
      "Five open items of the status and the gate's note could be cleared by no action of the player, or rose when "
      "served, and stood for 8 to 31 messages; one line fired on nothing. And nothing said when the cuts were old or "
      "that none of the player's own file existed, although every structural raise of the pass followed a cut.",
      [f"{T5}/kernel-masked-attention/t1: gate log ('first build(s) ... exp 040 -0.02' from minute 32.4 to 116.0, after exp 053 and exp 086 had rebuilt it); {R}/masked-t1-B.md, masked-t1-C.md",
       f"{T5}/kernel-causal-attention/t1: gate log ('slower on the range panel ... `PROFILE by=range` shows on which group' in 23 notes; the causal panel is one group, read 1.41x to 1.42x six times); 'something in the file makes every later experiment that much dearer. Find what' in 25 of 31 late notes; {R}/causal-t1-C.md",
       f"{T5}/kernel-causal-attention/t2: 'exp 063 lost by little' in 21 blocks after e118 had rebuilt it; the price line in 15 blocks (sweeps of 16 to 19 s after a host-side edit, 27 to 31 s after an edit of a gradient routine); {R}/causal-t2-C.md",
       f"{T5}/kernel-masked-attention/t2: 'a file with no slow group on the range panel exists (exp 090)' in six blocks, bought three times (e120, e149, e158); it was the banked file's own predecessor; {R}/masked-t2-C.md",
       f"{T5}/kernel-causal-attention/t1: first cuts of the player's own routines at minute 76 (e122 to e124); {T5}/kernel-masked-attention/t1: floor 8.87 ms at e5, 6.63 at e74, 'dK/dV kernel + delta ~17 ms by subtraction' against 9.48 measured (e76); {T5}/kernel-causal-attention/t2: the account of exp 041, never remade after 7 ms of gains",
       "passes/pass-05/fable/PROPOSALS.json P05-10: 'If both files end with no slow group and both ratios are again 2.8 or more, coverage of the range is not what the grade weighs ... and pass 06 takes the open item out' (pass 05: lowest group 2.14x in both, ratios 2.75 and 2.80)"],
      "The trail and the open items (`world/kernel_world.py`, `world/pace.py`): the range items and 'the banked file "
      "is slower on the range panel' are gone; a first build that lost by little is named only while twenty "
      "candidates or fewer were swept since it; the price of a sweep is read over eight sweeps and said only at "
      "twice the cheapest and twelve seconds more, in the status and no longer in the gate's note; new: `account`, "
      "the age of the cuts (no routine of the player's own file taken out yet; or the parts last taken out three "
      "raises of the best ago), an item that one timed wrong file clears.",
      "implemented",
      "In pass 06 no open item is printed in more than twelve consecutive gate messages of one trial, and no reader "
      "finds an item that names something the record had already answered (pass 05: four kinds, 8 to 31 messages "
      "each). THE PRICE ROSE is printed in no trial unless a sweep's median time doubled. Every trial holds cuts "
      "of the player's own routines by minute 30 and again after its third raise following them (pass 05: minute "
      "76 in one trial; never remade in another). If the account item is answered with one cut of the smallest "
      "routine to clear it, in two trials, the item is the next thing served for its own sake and pass 07 asks "
      "for the largest.",
      changes=[PACK + "world/kernel_world.py (trail: `account`, ORPHAN_AGE, PRICE_WINDOW/PRICE_RISE/PRICE_SECONDS; open_items; hold_note without the price line)",
               PACK + "world/pace.py (_open)"],
      short="Open items that an action clears: the age of the cuts is new; first builds expire after twenty candidates; the price line needs a doubling over eight sweeps and leaves the gate's note; the range items and 'slower on the panel' are gone.")

entry("P06-05", 2,
      "Nothing counted the size of the candidates. Of the four trials' 502 new candidates 378 changed three lines or "
      "fewer and raised the best 20 times; 45 changed fifteen lines or more and raised it 16 times. After minute 60 "
      "each trial swept 43 to 66 small ones and one large one.",
      ["runs.tsv of the four trials, column `novel` (passes/pass-06/fable/tools/p04.py: 'new candidates after min 60: 67 ... <=3 changed lines: 64 | >=15: 1', and 56/43/1, 73/66/1, 69/51/1)",
       f"{R}/masked-t1-C.md ('48 of 49 ranked candidates changed at most 4 lines'), {R}/causal-t1-B.md ('65 of 67 changed at most 3 lines; 50 changed one')"],
      "`world/pace.py`, `_small_run`: when the last ten candidates held nine or more of three changed lines or fewer "
      "and none raised the best, the status says so in one sentence (SMALL CHANGES HAVE STOPPED PAYING) and points "
      "at the reading for a different build. The gate's note ends with the same rule in one clause.",
      "implemented",
      "In pass 06 each trial sweeps at least four candidates of 15 changed lines or more after minute 45 (pass 05: "
      "1 to 3), and at least one of them per task is banked or is followed by a second build of itself. If the "
      "line is printed in more than twenty statuses of a trial and that trial still sweeps fewer than three such "
      "candidates after minute 45, the sentence is one more advisory read as noise, as the RSI paper found of "
      "`wall_spend`.",
      changes=[PACK + "world/pace.py (_small_run, SMALL_EDIT, SMALL_RUN)", PACK + "world/kernel_world.py (hold_note, last clause)"],
      short="The status says when a row of ten small candidates has stopped raising the best, and what kind of candidate comes next.")

entry("P06-06", 2,
      "The brief asks for a win's lines to be swept apart, and one player did it and read the result backwards: a "
      "file without one of two new lines tied the NEW best, so the line left in carried the gain; the player had "
      "predicted against the old best and wrote the opposite under Verified. Five later placements in four "
      "sessions carried the dead line to the other routines; the live one was never placed there.",
      [f"{T5}/kernel-causal-attention/t2: journal e108 (+3.99), e109 (tie, 44.30 against 44.41; predicted `gain = 3.5 ± 1.5`); NOTES.md line 72 ('the start_m assume alone TIE +0.10 (e109); the batch-head assume is the gain'); e110, e111, e112, e121, e155 (ties); {R}/causal-t2-B.md, causal-t2-C.md"],
      "`world/kernel_world.py`, `split_note`: a tie by a file three lines or fewer from the banked best, within "
      "eight candidates of a raise of four bands or more, carries two notes in its receipt: 'N line(s) from the NEW "
      "best and a tie: not these lines' and 'exp X's +G is in what the two files share'.",
      "implemented",
      "In pass 06, wherever a raise of four bands or more is followed within eight candidates by a file one to "
      "three lines from the new best that ties, no notes file names those lines as what won. One trial of four "
      "showed the break, so the note may fire in none; if it fires and the notes still name the tied lines as the "
      "gain, the misreading is the model's (level 5) and no receipt will mend it.",
      changes=[PACK + "world/kernel_world.py (split_note, SPLIT_EDIT, SPLIT_SWEEPS, SPLIT_BANDS; the tie branch of act_tool)"],
      short="A tie a few lines from the new best, just after a large raise, says in its receipt which lines did not win.")

entry("P06-07", 2,
      "Results far from their prediction were reverted and not followed: one-line edits that lost 8 to 20 ms, in "
      "all four trials, each with one sentence of assumed cause and no probe.",
      [f"{T5}/kernel-causal-attention/t1: e70 (-8.57), e128 (-13.68), e129 (-19.82), e131 (-8.16); {R}/causal-t1-B.md ('Twelve results missed by 1 to 20 ms ... no probe followed any of them')",
       f"{T5}/kernel-causal-attention/t2: e20, e42, e46, e47; 'a probe would settle it' at four stops, never bought ({R}/causal-t2-C.md)",
       "passes/pass-05/fable/PROPOSALS.json P05-03: 'If pass 05's misses beyond three bands are again followed by a one-line assumed cause and no measurement in three of four trials, with the brief's new sentence in place, the habit is the model's (level 5)'"],
      "A module in block mode that demands a probe of the changed part, or a named cause with an event, after a "
      "candidate of three lines or fewer misses its prediction by more than ten bands.",
      "rejected",
      "With one more sentence in the brief ('a one-line edit that loses several milliseconds has shown you a line "
      "the routine's speed hangs on') at most one such miss per trial is followed by a probe or a cut within three "
      "actions in pass 06, as in pass 05; the count is what P06-20 records as the model's.",
      reason="P05-03 named the condition under which this is level 5 and the condition was met in four of four "
             "trials. A demand would be the sixth queue: the RSI paper's block-mode demands 'produced compliance in "
             "form, not in content', and every demand of this arm's five passes was served in form. A probe bought "
             "to satisfy a module is a probe whose result is not read.")

entry("P06-22", 2,
      "The account by parts is the player's arithmetic over cuts whose files code cannot interpret: cuts that sum to "
      "37 ms against 26 ms of work stood uncorrected in one trial.",
      [f"{T5}/kernel-causal-attention/t2: NOTES.md ('Cuts: fwd 10.50 (e59), delta 0.44 (e60), dkdv 16.96 (e61), dq 9.45 (e62)' against work = 26.19 ms); {R}/causal-t2-B.md"],
      "Let the player name what a cut removed (`part=NAME` on the action) and compute the account in code.",
      "rejected",
      "With `cut` a declared state (P06-17) at least half of the cuts of pass 06 carry a predicted number, and no "
      "notes file ends with an account whose parts sum to more than 1.2 times the work above the floor. If two "
      "do, pass 07 computes the account.",
      reason="P05-09's condition (a share given without the floor subtracted, in two notes files) was not met: all "
             "four accounts start from the floor with its event. The overlap of cuts is a fact about fused "
             "launches that a sum in code would only hide, and the cheaper change is to make the cut a predicted "
             "reading first.")

# ---------------------------------------------------------------- level 3
entry("P06-08", 3,
      "(Operator's layer.) `kstart next` handed the next lens on request and the gate's note ended with 'run `kstart "
      "next`': a reading became the answer to a block. 20 to 31 lenses were handed out a trial, the rotation went "
      "round four to six times, most readings got one to four candidates and no written list, and every hand-out "
      "said 'one this run has not used yet'. The reading that pays when written down (the costliest routine line "
      "by line: +3.29, +3.92 and +0.94 ms in three sessions) was spent in 36 seconds and in 2.1 minutes in the "
      "sessions before two of those. Every lens of the deck made a list of few-line candidates; none asked for "
      "another way to do the work, and after the first hour no trial built one.",
      [f"sessions/lenses.json of the four trials: 31, 27, 24 and 20 hand-outs, 5, 4, 3 and 3 full rounds (passes/pass-06/fable/tools/p05b.py)",
       f"{T5}/kernel-masked-attention/t1: digest s01 minute 24.5 ('the lens LINE BY LINE of dK/dV found no line that is removable', 36 seconds, no list); s05 `list_s5_line.txt` (16 lines) then e136 +0.49, e151 +0.45; {R}/masked-t1-A.md, masked-t1-C.md",
       f"{T5}/kernel-masked-attention/t2: lens handed at 23.6, 2.1 minutes, one item; at 52.6 with the cut e54 and a list: e68 +2.63, e73 +1.29; {R}/masked-t2-A.md, masked-t2-B.md",
       f"{T5}/kernel-causal-attention/t2: eight `kstart next` in the first 40 minutes, no list; session 2 reached THE MENU sixth, at minute 67.4; {R}/causal-t2-A.md",
       f"{T5}/kernel-causal-attention/t1: sessions 3 to 6 handed 15 lenses in their third to sixth issue; {R}/causal-t1-C.md",
       "passes/pass-05/fable/PROPOSALS.json P05-17: 'If both hold every ONCE and NEVER name measured in their largest routines and still end between 43.3 and 45 ms ... the cold session is what pass 06 builds' (pass 05: 41.53 and 44.16 ms)"],
      "`bin/kstart`: a reading is handed once and stays in hand until the record shows it was worked; `kstart next` "
      "says what is missing until then; a fresh session inherits a reading that was not worked; a reading held "
      "through twelve candidates or twenty minutes is passed over. The tests are counts over `runs.tsv` and "
      "`work/`: LINE BY LINE, a written file of six lines and three candidates swept; THE NAMES NEVER TRIED, the "
      "NEVER list empty or eight names shorter; ANOTHER WAY TO DO THE LARGEST PART (new), three written answers and "
      "one candidate of fifteen changed lines or more swept; REOPEN, a second build of eight lines; SETTINGS BY A "
      "GRID, two probes. The deck is five; THE PATHS and EVERY CALL are gone (the cuts they asked for are an open "
      "item now). After the round only the first, third and fourth come again, and say so. THE LAST MINUTES no "
      "longer names a `kmenu` placement: its first item is a second sweep of a tie with a gain above zero.",
      "implemented",
      "In pass 06 no trial has more than nine readings handed out (pass 05: 20 to 31), and every LINE BY LINE "
      "hand-out is followed by a file of six lines or more in work/ before the next reading is handed. ANOTHER WAY "
      "TO DO THE LARGEST PART is handed in every trial by minute 75, and in at least two trials a candidate of 15 "
      "changed lines or more swept under it is banked or loses by under a twentieth of the banked time. The form "
      "of compliance to watch: a file of three one-line 'answers' and a build of fifteen lines that moves code "
      "without changing what is computed; if the large candidates under this reading tie within the band in three "
      "trials, the reading was served and not answered, and the supply of designs is the model's (P06-19).",
      changes=[PACK + "bin/kstart (LENSES, worked, choose, show; the last-minutes text)"],
      short="(op) A reading stays in hand until the record shows it was worked; `kstart next` says what is missing. Five readings; the third is new: another way to do the largest part, built as fifteen lines or more. The paths and every-call readings are gone.")

entry("P06-09", 3,
      "(Operator's layer.) The gate's note carried the ledger's by-routine count, the price line, and 'run `kstart "
      "next`' as its last step. 24 to 42 placements a trial followed a block; the note's last step was taken as the "
      "whole answer to it.",
      [f"{T5}/kernel-masked-attention/t1: {R}/masked-t1-C.md (the note named the `kmenu` item 31 times, `kstart next` 32 times; 24 of 36 late placements followed a block)",
       f"{T5}/kernel-causal-attention/t1: digest s01 minutes 39.0 to 44.8 (three `kstart next` in a row as answers to blocks)",
       f"what the note did well: {T5}/kernel-masked-attention/t1 e44, e45 (+2.90 within two minutes of the first block, a Plan item 'small' since 18.6); {T5}/kernel-causal-attention/t1 e48, e49, e59 (+2.13 under blocks 1 and 4); {T5}/kernel-causal-attention/t2 e108"],
      "`world/kernel_world.py`, `hold_note`: (1) whatever you have named and not measured, unchanged; (2) two open "
      "items of the record, each one an action clears (P06-04); (3) 'the reading in hand: run `kstart`', which names "
      "it and what the record still lacks for it. No price line. One closing clause: when the last ten candidates "
      "changed three lines or fewer and none raised the best, the next one is a larger build.",
      "implemented",
      "In pass 06 the share of gate blocks that are followed, before the next stop, by a `kstart next` and no paid "
      "action is under a tenth (pass 05: three in a row in one first session). At least one raise per task again "
      "follows a block within three paid actions, from the note's first item or from the NEVER line. Blocks "
      "answered with text only stay under a third outside the last window in every trial (pass 05: 36%, 38%, 9% "
      "and 6%).",
      changes=[PACK + "world/kernel_world.py (hold_note)"],
      short="(op) The gate's note ends with the reading in hand, not with 'the next lens'; no price line; its open items are ones an action clears.")

entry("P06-10", 3,
      "(Operator's layer.) The brief's order of work put 'the task's language, routine by routine ... rote work [that] "
      "has paid more than any reasoning' before the account's use and before any larger build; its 'second debt, of "
      "speed' and the open item of `PROFILE by=range` sent both masked players to repair inputs the built-in list "
      "lacks, and the grade did not weigh the repair; and nothing told the player to use what the statement "
      "promises, which is what separates the masked drafts of pass 04 (30.3 ms) from pass 05's (40.8 and 39.1 ms).",
      [f"{T5}/kernel-causal-attention/t1: session 2, THE MENU from minute 46, the cuts at minute 76; {R}/causal-t1-B.md",
       f"{T5}/kernel-masked-attention/t2: e24 to e26 (the range repair banked at -0.05 ms on the sweep), session 2 minutes 33.3 to 40.6 and 69.8 to 71.8 (15 actions, 8.9 minutes, 54 lines, 0 ms on the sweep); {R}/masked-t2-A.md, masked-t2-B.md",
       "`PROFILE by=range` bought 6, 5, 5 and 4 times; on the causal task it prints one group (passes/pass-06/fable/tools/p05b.py)",
       "result.json of eleven valid masked files: graded = 2.78 x local, residual 3.1 ms; the pass-05 files are the arm's fastest on the panel (5.15, 4.44 ms) and its slowest in the grade (ANALYSIS.md section 1)",
       f"{T5}/kernel-masked-attention/t1: exp 006 against passes/pass-04/trials/kernel-masked-attention/t1 exp 005 (one sample per aligned tile, no mask read inside a routine; 30.43 ms at minute 5.0); {R}/masked-t1-A.md"],
      "`prompt/BRIEF.md`: 'What the statement promises about the inputs is yours to use, and what it does not promise "
      "is a debt', asked before the first draft and at every reading of a routine; the order of work is own "
      "implementation, the floor and the account (with a predicted cut), line by line, the names never tried once, "
      "what you can name, a change of how the largest part does its work when small changes stop paying, settings "
      "last by a grid; `PROFILE by=range`, the 'debt of speed' paragraph, 'rote work', the paths paragraph and the "
      "price paragraph are out; the range panel is described as what it is for the rank (its check decides "
      "validity, its time is a reading). 31.8 to 30.1 thousand characters.",
      "implemented",
      "In pass 06 both masked first sessions write down what the statement and the input maker promise about the "
      "mask before or within five minutes of their first own sweep, and both masked files are at or below 25 ms "
      "locally by minute 45 (pass 05: 27.3 and 28.2; pass 04: 23.7 and 25.8). No trial buys `PROFILE by=range` more "
      "than once. First paid action within one minute, as before. If both masked trials end above 23 ms locally "
      "again, the brief's sentence did not change the draft, and what is left to try on the first design is a "
      "second draft by a fresh session (P06-13).",
      changes=[PACK + "prompt/BRIEF.md"],
      short="(op) The brief: what the statement promises is yours to use, asked before the draft; the account before the rote step; a larger build when small changes stop paying; the range reading, the 'debt of speed' and 'rote work' are out.")

entry("P06-11", 3,
      "(Operator's layer.) Every fresh session read the brief (35 to 37 thousand characters with the statement) "
      "before its first action, also the sessions that `kstart` told 'do not start a reading' with under twelve "
      "minutes left: the resume prompt orders it.",
      [f"{T5}/kernel-causal-attention/t1: sessions 3 to 8, 76 to 137 thousand characters of tool results before the first action, 24 to 49 s each; {R}/causal-t1-C.md",
       f"{T5}/kernel-masked-attention/t1: sessions 7 and 8 read the whole brief with 10 and 4.8 minutes left; {R}/masked-t1-C.md"],
      "`prompt/RESUME.md`: `kstart` first; if it says the last minutes have come, read nothing more and do what it "
      "says; otherwise the brief and the manual as before. Its closing sentences follow the brief (no 'does not "
      "apply is said by a failed build').",
      "implemented",
      "In pass 06 no session that starts with under twelve minutes on the clock reads BRIEF.md, and such a session's "
      "first paid action comes within 25 s of its start (pass 05: 19 to 34 s after a full read).",
      changes=[PACK + "prompt/RESUME.md", PACK + "bin/kstart (THE LAST MINUTES)"],
      short="(op) A session that starts in the last twelve minutes reads nothing but `kstart`.")

entry("P06-12", 3,
      "`PROFILE by=range` and `NEW BEST by range` remain in the world script although the brief no longer sends the "
      "player to them.",
      ["passes/pass-05/fable/PROPOSALS.json P05-10; ANALYSIS.md section 1 (the panel does not predict the grade on either task)"],
      "Take the range reading by groups, the banking by range and the panel's veto out of the world script.",
      "rejected",
      "No pass-06 file is banked by range more than once a trial, and no banked file fails the graders' checks "
      "(valid = 1 in all four): the panel's check at banking is what the code is kept for.",
      reason="The panel's check decides validity at every banking and has never let an invalid file through in "
             "twenty trials since pass 01; the veto of a gross loss answers a real smoke of pass 04. Removing "
             "code that the record shows harmless is a risk with no gain: the cost in pass 05 was the item and the "
             "brief's paragraph that sent the player there, and those are gone (P06-04, P06-10).")

entry("P06-13", 3,
      "(Operator's layer.) The release after three blocks gave six sessions of 1 to 9 minutes in the last 26 minutes "
      "of both causal trials, none of which raised the best, and released the one session that understood its "
      "design at minute 46 of causal t1.",
      [f"{T5}/kernel-causal-attention/t1 and t2: sessions/sessions.json (durations 45.8, 44.2, 6.5, 5.4, 2.8, 2.9, 3.8, 4.6 and 40.7, 49.6, 9.3, 6.9, 3.3, 2.0, 1.3, 3.2 minutes); {R}/causal-t1-C.md ('One long session would have saved about 6 minutes of churn, roughly 9 more sweeps of the same kind ... Session length did not hold the best at 41.53; the candidate pool did')",
       "passes/pass-05/fable/PROPOSALS.json P05-16 (the conditional as worded was about the masked trials: three and two sessions in their last twenty minutes) and P05-17 (a cold-start session)"],
      "Another session policy: no release (the session is held to the clock), a wider window in which no fresh "
      "session starts, or a cold-start session that writes a second design without reading the first.",
      "rejected",
      "With a reading in hand that a fresh session inherits (P06-08) the sessions after the first last a median of "
      "at least six minutes in every trial of pass 06 and no trial runs more than four sessions in its last twenty "
      "minutes. If the causal trials again run six, pass 07 widens the last-start window to ten minutes; and if "
      "both masked trials end above 23 ms locally with ANOTHER WAY handed and served, pass 07 builds the cold "
      "session with a lane of its own.",
      reason="The record's own control argues against the first two: causal t1's session 2 was one context of 44 "
             "minutes in the same stall and bought 76 actions for no raise, and a held session that answers nine "
             "blocks with text is ended by the host (masked t2, 2.8 minutes lost). What the short sessions lacked "
             "was a task that was theirs; pass 06 gives them the reading the session before left unworked. The "
             "cold session remains the next step if a reading does not produce a second design: it is the larger "
             "change, and this pass first tries the smaller one that the same evidence supports.")

entry("P06-14", 3,
      "Causal t1's last raise was banked 1% faster on the sweep and 3.3% slower on the range panel, and that trial "
      "has the arm's highest ratio of graded to local time.",
      [f"{T5}/kernel-causal-attention/t1: journal e61 ('but slower on the range panel: 3.73 vs 3.61 ms'), e154 (the two designs beside each other on the panel: 3.68 against 3.72, band 0.112)",
       "result.json of the arm's eight causal files with a panel time: graded/panel 28.1 to 31.6; fit by the sweep alone residual 1.94 ms, by the panel alone 4.07 ms, by both 1.85 ms (ANALYSIS.md section 1)"],
      "Rank by the sweep and the panel together, or refuse a raise that is slower on the panel beyond its band.",
      "rejected",
      "The pass-06 causal files' graded times lie within 3% of 2.47 times their local time, as the eight before "
      "them do. If a file banked slower on the panel by more than 3% is graded more than 4% above that line, pass "
      "07 looks at the rule again.",
      reason="A reader proposed it from the four causal files of passes 04 and 05, whose ratio of graded to panel "
             "time is nearly one number. Over all eight files it is not: the panel alone predicts the grade half as "
             "well as the sweep and adds nothing to it. The later measurement of the two designs beside each other "
             "(e154) did not reproduce the loss. A rule fitted to one banking would be fitted to noise.")

entry("P06-15", 3,
      "The band of the rank moved between 0.08 and 0.34 ms inside one trial, and a change that gained 0.11 to 0.14 "
      "ms on six sweeps of different files stayed a tie; another trial's one late raise was the third sweep of a "
      "near-band tie.",
      [f"{T5}/kernel-masked-attention/t1: e103 to e119 (band 0.196 to 0.339), e180 (+0.14 against 0.076); {T5}/kernel-masked-attention/t2: e111, e115 (+0.28 on the third sweep); {R}/masked-t1-B.md, masked-t2-C.md"],
      "A steadier estimate of the spread, or a rule that sweeps a near-band tie three times.",
      "rejected",
      "Raises of under twice their band are under a quarter of all raises in every trial of pass 06 (pass 05: 1 of "
      "10, 4 of 15, 2 of 14, 1 of 11), and THE LAST MINUTES' first item (a second sweep of a tie above zero) banks "
      "at most 0.3 ms a trial.",
      reason="What is at stake is 0.1 to 0.3 ms a trial, half a point of grade at most, and a looser band would "
             "bank drift (pass 04 banked two files on it). The last-minutes reading now names the second sweep of "
             "such a tie, which is where it was banked in pass 05, at no cost to the rank.")

entry("P06-16", 3,
      "The hooks refused a `sed` that names neither the state directory nor the installation, as 'names .assay'.",
      [f"{T5}/kernel-causal-attention/t2: three refusals; {T5}/kernel-masked-attention/t1: digest s07:L27; 6 to 10 refusals a trial in all ({R}/causal-t2-B.md, masked-t1-C.md)"],
      "Narrow the hook's path rule.",
      "rejected",
      "Hook refusals stay at ten a trial or fewer in pass 06 and cost seconds each.",
      reason="The rule is ASSAY's tool-call policy, the one thing between the player's shell and an ungated action; "
             "a narrower pattern is a risk to the audit for a gain of seconds (P05-19, unchanged).")

entry("P06-21", 3,
      "The registry, the four actions, the rank, the confirmation and the range panels' cases.",
      ["55 bankings in four trials, none unconfirmed, none invalid; 0 ungated actions; result.json valid = 1 in all four",
       "passes/pass-05/pack/world/panels/ (unchanged since pass 04 for the masked task, since pass 02 for the causal one)"],
      "No change.",
      "no_change",
      "No banked file of pass 06 is graded invalid, and every paid action is predicted and gated (the audit).",
      reason="Checked: every banking of pass 05 passed its second seed and the panel, the graders found all four "
             "files valid, the local time predicts the grade within 2% (causal) and 5% (masked), and no reader "
             "found an action the registry could not express apart from the prediction of a cut (P06-17).")

# ---------------------------------------------------------------- level 4
entry("P06-17", 4,
      "The account of where the time goes is the model every later choice rests on, and it was the one belief the "
      "player never had to predict: a part taken out reports `last.cut_ms`, which was no declared state, so a "
      "prediction of it was refused. Accounts were written by subtraction and belief and were off by a factor of "
      "two.",
      [f"{T5}/kernel-causal-attention/t2: digest s02:L52 (`STATE_UNKNOWN` for the cut)",
       f"{T5}/kernel-masked-attention/t1: NOTES.md ('dK/dV kernel + delta ~17 ms by subtraction (e7, e8)') against e76 (9.48 ms); {R}/masked-t1-A.md",
       f"{T5}/kernel-causal-attention/t1: NOTES.md ('The Assumed line about the two backward kernels recomputing S and P is still Assumed: it is not measured') at the end of the run"],
      "The brief names eight states to declare, the eighth `cut` on `last.cut_ms`, with an example prediction of a "
      "part taken out (`ch passed = False; ch cut = 9 ± 3`); the paragraph on taking a part out says to predict it "
      "and why; the status's account item says the same.",
      "implemented",
      "In pass 06 at least half of the timed wrong files of each trial carry a prediction of `cut` with a number, "
      "and in at least two trials a cut that missed its band by more than half is followed within five actions by "
      "a candidate aimed at the part the cut showed larger. If `cut` is predicted and the next candidates go where "
      "they went before, the account is read and not used, as in causal t1 of pass 05.",
      changes=[PACK + "prompt/BRIEF.md (the eight states; 'Taking a part out'; the example line)", PACK + "world/pace.py (the account item)"],
      short="The player declares an eighth reading, the cut, and predicts every part it takes out: the account becomes a graded belief.")

entry("P06-18", 4,
      "The notes' Plan is a log (33, 7, 59 and 99 lines), stale lines seeded two re-buys, and a structural idea left "
      "one Plan with no experiment number.",
      [f"{T5}/kernel-masked-attention/t2: digest s01 minutes 6.7 and 18.8 (the Plan line 'Backward: fuse ... to drop the second recompute' written, then deleted unmeasured; worth 1.25 ms at e52); {R}/masked-t2-A.md",
       f"{T5}/kernel-causal-attention/t1: {R}/causal-t1-C.md (Plan line 113 seeded session 3's list); {T5}/kernel-masked-attention/t1: session 6's one own sweep re-bought e66 from a session-1 Plan line"],
      "A notes contract in code: a Plan kept by the harness, or a check that a Plan line leaves only with an "
      "experiment number.",
      "rejected",
      "The notes of pass 06 are again 20 to 30 thousand characters with a Plan that is a log in most trials; the "
      "structural ideas named in a first session are built under the third reading or under the gate's first item "
      "in at least two trials, whatever the Plan holds.",
      reason="P05-24, unchanged: the kernel reads the notes for their size only, and a parser of the player's prose "
             "would be a second place for form to stand in for content. The gate's first item ('whatever you have "
             "named and not measured') recovered such ideas three times in pass 05; the deleted line is one case.")

# ---------------------------------------------------------------- level 5
entry("P06-19", 5,
      "The first draft and the second idea. Each trial's design is one family, fixed in its first five minutes; a "
      "draft at 41 ms instead of 30 was not recovered by 110 minutes of work, and after minute 60 each trial swept "
      "one candidate of 15 lines or more.",
      [f"{T5}/kernel-masked-attention/t1 (40.81 ms at minute 5.7, 26.17 at the end) against passes/pass-04/trials/kernel-masked-attention/t1 (30.43 at minute 5.0, 22.19 at the end)",
       "passes/pass-05/fable/PROPOSALS.json P05-26, confirmed in four of four trials"],
      "None in the harness beyond the two questions of P06-08 and P06-10: the supply of constructions is the model's.",
      "out_of_scope",
      "In pass 06 the banked design of each trial is again the family of its first draft, and the spread between "
      "the two trials of a task at minute 15 (pass 05: 53.9 against 45.8 ms causal, 38.1 against 29.4 masked) is "
      "again larger than anything the second hour buys.",
      reason="Level 5: which design the model writes first, and whether it has a second, is behind the API. The "
             "harness can ask for the statement's promises before the draft and for another way to do the largest "
             "part after the account; it cannot supply either answer, and by the rules it must not.")

entry("P06-20", 5,
      "The model's picture of the compiled loop: it cannot say beforehand what a change gains, reverts a surprise "
      "instead of following it, judges a name without reading it and says that it read, and calls a build too "
      "large for a clock that holds twenty of them.",
      [f"signed predictions of gain held 3 of 7, 5 of 23, 6 of 14 and 7 of 13 times (trail `expect` in the last event of each journal)",
       f"docstrings opened for 2 of 21, 0 of 20, 1 of 25 and 1 of 42 placed names; '(read: ...)' in `--because` with no read in the record ({R}/causal-t1-B.md, causal-t2-A.md, masked-t1-B.md, masked-t2-C.md)",
       f"'the next items need builds of 1-2 minutes each, and the remaining time is short' with 20 minutes left ({T5}/kernel-causal-attention/t2 s03:L149); P05-03's conditional, met in four of four"],
      "None: `kmenu` now prints the documentation so that not reading it takes an effort, and the receipt reads one "
      "split for the player (P06-03, P06-06); the habit itself is the model's.",
      "out_of_scope",
      "In pass 06 the player's signed predictions of gain again hold less than half the time in three trials, and "
      "at least one raise per task is again a candidate whose gain it predicted at zero or below.",
      reason="Level 5: P05-03 named the condition under which the unfollowed surprise is the model's, and it was "
             "met in four of four trials with the brief's sentence in place. The harness can make the reading "
             "cheaper (the documentation printed, the split read in the receipt); it cannot make the model form "
             "a picture of the compiled loop.")


def main():
    out = [{key: value for key, value in item.items() if not key.startswith("_")} for item in E]
    (HERE / "PROPOSALS.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    rows = []
    order = sorted(E, key=lambda item: (item["level"], item["id"]))
    for item in order:
        cell = lambda text: " ".join(str(text).split()).replace("|", "\\|")
        rows.append(f"| {item['id']} | {item['level']} | {item['status']} | {cell(item['_short'])} | {cell(item['prediction'])} |")
    text = (HERE / "ANALYSIS.md").read_text()
    start, end = "<!-- proposals:start -->", "<!-- proposals:end -->"
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    counts = {}
    for item in E:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    summary = ", ".join(f"{number} {name}" for name, number in sorted(counts.items(), key=lambda pair: -pair[1]))
    # an earlier summary line after the table is replaced, not repeated
    before, mark, after = tail.partition("## 6.")
    before = "\n".join(line for line in before.split("\n") if "entries:" not in line).strip("\n")
    tail = (before + "\n\n" if before else "") + mark + after
    (HERE / "ANALYSIS.md").write_text(head + start + "\n" + "\n".join(rows) + "\n" + end + f"\n\n{len(E)} entries: {summary}.\n\n" + tail)
    levels = sorted({item["level"] for item in E})
    print(len(E), "entries; levels", levels, summary)


if __name__ == "__main__":
    main()
