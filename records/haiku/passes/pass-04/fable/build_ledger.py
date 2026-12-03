"""build_ledger.py: writes PROPOSALS.json for pass 04 and fills the proposals table of ANALYSIS.md.
The entries are below; `tested.json` (written after the smokes) holds what each test showed, by id."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T3 = "passes/pass-03/trials"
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
entry("P04-01", 1,
      "The manual defined an idea by belief ('An idea is a change you can name with the reason it should gain ... a candidate "
      "made up to have a candidate ... is a guess') and told a player with none left to measure and not to make one up. A "
      "change the player could name and did not believe in was, by that sentence, not an idea. All four players quoted the "
      "sentence, or the gate's copy of it, as the reason to stop, and one left a three-line change unmeasured for nine minutes "
      "and three sessions that then gave the trial's largest late gain.",
      [f"{T3}/kernel-causal-attention/t1: digests s09:L64, L90, L107, L111; s10:L85; s11:L67, L71; events e142 to e144 (+0.63, +0.43, +0.86 ms at minutes 108.3 to 110.6); readers/causal-t1-C.md section 0",
       f"{T3}/kernel-causal-attention/t2: s10 'the gate's own rule is that a guess costs as much as an idea' (readers/causal-t2-C.md)",
       f"{T3}/kernel-masked-attention/t1: 'Making up another change to use the clock would be the guess the gate itself warns against' (readers/masked-t1-B.md)",
       f"{T3}/kernel-masked-attention/t2: s07, s09, s10 (readers/masked-t2-C.md)",
       "20 assistant texts in four trials refuse a build citing belief or guessing (grep over digests, ANALYSIS.md section 4)",
       "P03-02's condition (the lenses produce raises in half the trials: 3 of 4) moves their general core into the manual"],
      "Replace the paragraph 'When you have no idea, measure; do not manufacture one' of CONSTITUTION.md, section 'Worlds that "
      "end at a clock', by two, world-agnostic. (a) 'What you can name and have not measured is open, whatever you expect of "
      "it': an expectation is a prediction with a record, and while that record is near chance it closes nothing a cheap "
      "measurement can test; a change you can name is an idea whether or not you believe in it. (b) 'When the named ideas end, "
      "enumerate': the next step is a list made by going through something from end to end (what the world offers that the "
      "result never used, read from its own description; every setting of every part on the result as it is now; every change "
      "that gained, in each other part; every step paid once per unit of work; every idea closed on one build), gone down in "
      "order of cost and not of hope. A measurement of where the total comes from belongs to the same list. What is not worth "
      "a measurement is a renamed variant of something already measured.",
      "implemented",
      "In pass 04 no transcript gives 'I do not believe in it', 'low prior', 'a guess' or 'not inventing one' as the reason for "
      "leaving a named change unmeasured in more than one trial (pass 03: 20 such texts, 4 of 4 trials). In every trial at least "
      "one scratch list in work/ is made by enumeration with one line per item, and at least three quarters of its items that "
      "are not marked 'does not apply' reach a full sweep. If the lists are written and their items are still refused by "
      "expectation, the sentence did not move the habit and pass 05 has only the gate's note to work with.",
      changes=["ASSAY commits 63b9a15 and f37cf14 (CONSTITUTION.md, section 'Worlds that end at a clock'; CHANGELOG.md)"],
      short="Constitution: replace 'when you have no idea, measure; do not manufacture one' by 'what you can name and have not measured is open, whatever you expect of it' and 'when the named ideas end, enumerate' (a list made end to end, gone down in order of cost).")

entry("P04-02", 1,
      "Four habits the manual lacked, each visible in two or more trials. (1) The order of work: a slow first draft was answered "
      "with grids of settings and its loop was never read; work the statement makes unnecessary stayed in the hot loops for an "
      "hour; settings were searched one at a time although the player had written that they interact. (2) A first build of a "
      "different construction was compared with a tuned file and its idea closed on that one sweep. (3) Ties on the gaining "
      "side were re-swept one at a time or closed; the times two were combined, the combination was banked. (4) A choice made "
      "by the total of one sample was taken for the range.",
      [f"{T3}/kernel-causal-attention/t2: s01 minutes 4 to 23, 21 probes and 20 scripts of settings, own draft 82.4 ms, the loop first read by s02's list (readers/causal-t2-A.md); 'the warps and tile size interact' at minute 5.8, the winning pair first tried at minute 82 (readers/causal-t2-B.md)",
       f"{T3}/kernel-masked-attention/t1: mask work in the loops from minute 20 to 82, e114 to e119 (+1.68 ms); three ideas 'Rejected (measured)' on one build each, later worth 3.64 of the 4.77 ms found after session 1 (readers/masked-t1-A.md, masked-t1-B.md)",
       "tools/rivals.py: of 32 constructions of 15 lines or more that lost or tied, 26 had no candidate built on them; of the 6 that had, 4 led to a raise (causal t1 exp 008 to 013; causal t2 exp 013 to 025 and exp 052 to 056; masked t2 exp 057 to 058)",
       f"{T3}/kernel-causal-attention/t1: e94, e120, e123 are combinations of changes that had each tied (readers/causal-t1-B.md, causal-t1-C.md); 76 positive ties in four trials",
       f"{T3}/kernel-masked-attention/t2: e41 banked with the panel worse; exp 060 reverted because it 'does not show' (readers/masked-t2-A.md, masked-t2-C.md)"],
      "Add to the same section, world-agnostic: 'Remove before you tune' (read a part step by step for work that is not needed, "
      "done more often or on more than needed, in a costlier form than the tolerance asks, or as a guard against something the "
      "statement rules out, and for what is paid once per unit of work, before searching its settings; vary settings two at a "
      "time); in 'A result that loses ...': a first build is compared with a first build, gets settings of its own, and an idea "
      "is closed by two different builds that lose; in 'Learn the noise first': several ties on the gaining side are measured "
      "together, since real gains add and noise does not; in 'One sample is not the range': know what your sample is made of, "
      "since a choice made by its total is made by what it holds most of.",
      "implemented",
      "In pass 04 the first session of at least three trials reads its own first draft's loop (a list of its lines, or edits "
      "that remove work) before its first grid of settings; at least one trial per task sweeps a second build of a construction "
      "that lost its first sweep, and at least one sweeps a combination of ties; no notes file writes 'rejected' or 'dead end' "
      "for an idea that one build measured in more than two trials (pass 03: all four).",
      changes=["ASSAY commit 63b9a15 (CONSTITUTION.md)"],
      short="Constitution: remove before you tune (and settings two at a time); a first build is compared with a first build and an idea is closed by two builds that lose; ties on the gaining side are measured together; know what your sample is made of.")

entry("P04-03", 1,
      "Predictions were written so that they cannot miss (`gain = 0 ± B` on 85 to 100% of candidates after minute 40), which "
      "the manual already calls testing nothing.",
      ["tools/predforms.py: of 296 predictions on new candidates 231 held zero in their band and 30 named no gain",
       "CONSTITUTION.md already says 'A band wide enough to hold both \"better\" and \"worse\" is graded as held whichever happens, so it tests nothing' (pass 02), and it changed nothing in pass 03"],
      "A rule in the manual that a prediction of a change must name a sign.",
      "rejected",
      "If pass 04's status line on expectations (P04-04) leaves the share of zero-centred predictions on new candidates above "
      "three quarters after minute 40 in every trial, the form is this player's honest report of having no expectation, and it "
      "is harmless so long as no measurement is skipped on it (P04-01, P04-09).",
      reason="The sentence exists and did not move the habit; a stronger one would be answered in form ('0.31 ± 0.3'). The vacuous "
             "prediction was taught from above, by a count that rewarded it and a receipt line that punished a sign (level 2), and "
             "that is where it is changed. The manual now says the two rules side by side: write the number the model gives, "
             "with its sign, even when you trust it little; and never let it decide whether a cheap measurement is bought. "
             "(Its first wording, 'a band that holds both answers is the honest prediction when you have no expectation', "
             "was read by the first smoke's player as the default: 14 of 16 predictions of gain held zero. It was replaced.)",
      short="A manual rule that a prediction of a change must name a sign.")

# ---------------------------------------------------------------- level 2
entry("P04-04", 2,
      "The module's lines taught the wrong thing or nothing. 'Held K of N' counted a band that holds zero as held, so it rose "
      "while the player's model stayed wrong, and no player used it. The `model` receipt line fired on the measurements it asks "
      "for and pushed predictions to zero, which silences it. The yield by size of change was used by nobody and was wrong. The "
      "'tie swept once' item fired at +0.01 against a band of 0.305 and on files its own action had swept twice. 'No probe since "
      "the best changed' bought near-identical accounts.",
      ["causal t1: 'held' 20 of 46 to 32 of 63 over sessions s08 to s12 while 4 of 5 raises were predicted ties (readers/causal-t1-C.md section 10)",
       "causal t2 s01: 'held 6 of 6 ... so \"small\" ... [is a] weak reason' (readers/causal-t2-A.md)",
       "`model` line: 23, 0, 12, 0 printings, 2 reactions (tools/p03.py; readers/masked-t1-A.md, causal-t1-B.md)",
       "yield line quoted in 0 of 4 trials; '3 of 54' for six small-change raises (readers/causal-t2-C.md)",
       "37 hand re-sweeps of ties, 9 raises of 0.10 to 0.30 ms (runs.tsv, `same_as`); masked t2 e141 banked on a third sweep with one 'spread outlier'"],
      "Rewrite the status line of the pack module pace. THE RECORD gives when the best moved and what was swept since; YOUR "
      "EXPECTATIONS, from the journal: of the raises of the best, how many the player had predicted to tie or to lose; of its "
      "predictions that named a sign, how many held; how many held zero in their band ('graded as held whichever way the sweep "
      "goes'); and OPEN, items a count can establish (P04-06, P04-05, P04-14). Gone: the yield by size, the `model` receipt "
      "line, 'held K of N', and the items 'tie swept once', 'no probe since', 'no part taken out', 'no case list of your own'.",
      "implemented",
      "In pass 04 the count of raises 'predicted to tie or to lose' is quoted or paraphrased by the player in at least two "
      "trials when it decides to measure something it expects little of. Hand re-sweeps of a tied file fall under 15 a trial "
      "(pass 03: 7 to 13 files, 37 sweeps in all), and no raise is banked on a third or later sweep of one file. If the "
      "expectations line is read by nobody, like the yield line before it, pass 05 removes it and keeps the count only in the "
      "gate's note.",
      changes=["pack/world/pace.py (rewritten: _facts, _expectations, _open, trigger)", "pack/world/kernel_world.py (expectations(), trail)"],
      short="pace: the status drops the yield by size, the `model` line and the items 'tie swept once', 'no probe since', 'no part taken out'; it gives the record of the player's expectations (raises it had predicted to tie or lose; signed predictions held; bands that hold zero) and OPEN items a count can establish.")

entry("P04-05", 2,
      "No code read what the world offers against what the record used. The one lens that did it by hand left a name out at "
      "minute 30 and listed it fourth of six at minute 98; in both causal trials the same unused name was first tried after "
      "minute 100 and raised the best.",
      [f"{T3}/kernel-causal-attention/t1: work/lens_list_s3.md (seven items, the name absent), work/lens_list_s9.md item 4; e142 to e144",
       f"{T3}/kernel-causal-attention/t2: s09 e152 to e155 (+0.20 ms at minute 103.8, readers/causal-t2-C.md)",
       "the RSI paper's coverage ledger: 'lines listing the actions, objects ... a level showed but the record never exercised'"],
      "A coverage ledger of the task's language: `world/menu.py` reads the groups of admitted names from the task's own "
      "restricted-language file at run time (it holds no list and names no name) and sets them against every file the run has "
      "put through an action. The free command `kmenu` prints, group by group, the names no file ever used; the trail carries "
      "the count; the status and the gate's note cite it. The instruction with it: one line for every unused name of the groups "
      "the expensive parts are written with ('does not apply' with the reason, or where it would go), and a sweep for each that "
      "applies, cheapest first.",
      "implemented",
      "In pass 04 `kmenu` is run in every trial, in at least half of them before minute 45, and in each trial at least two "
      "names it lists reach a full sweep within the session that listed them. At least one raise per task has a `--because` "
      "that names a `kmenu` item. If the lists are all 'does not apply', the ledger is the new form of compliance and costs a "
      "minute a session.",
      changes=["pack/world/menu.py (new)", "pack/bin/kmenu (new)", "pack/world/kernel_world.py (coverage_count, trail['menu'])"],
      short="A coverage ledger of the task's language: `kmenu` and `world/menu.py` read the admitted names from the task's own file at run time and list the ones no file of the run ever used; one line for every one, a sweep for each that applies.")

entry("P04-06", 2,
      "Three patterns the record holds and no code counted. Constructions swept once, losing by little, never built on (26 of "
      "32). Ties with a gain above zero that were never combined. And the price of a build, which the player estimated as 'too "
      "large for the time left' in every trial while its own larger candidates took a minute or two.",
      ["tools/rivals.py (ANALYSIS.md section 4, level 1)",
       "causal t1 s04 to s07: positive ties re-swept singly (4 re-sweeps, 0 raises) and written 'Closed'; s08 combined two and banked (readers/causal-t1-B.md)",
       "'too large / would take longer than the remaining clock' at 32, 30, 23, 19 and 3 minutes left (readers/causal-t2-B.md, causal-t2-C.md, masked-t1-C.md); P02-03 and P03-07 note the same in earlier passes"],
      "The world script's trail names them. Every ranked run records the nearest earlier file (`near`) and its band. `orphans`: "
      "candidates of 15 changed lines or more that lost by under a twentieth of the banked time or tied, on which no later "
      "candidate was built. `leans`: two or more files since the best moved that tied with a gain above three tenths of their "
      "band. `write_min`: the median minutes from the action before a candidate of 15 lines or more to its own sweep. The "
      "status says each at length under OPEN and beside the clock; the gate's note says the first open item and the price of a "
      "build in one clause.",
      "implemented",
      "In pass 04 at least half of the constructions the status lists as swept once are followed by a candidate built on them "
      "(pass 03: 6 of 32), and at least one such second build per task is banked. 'Too large for the time left' is given as a "
      "reason not to build under ten times a trial (pass 03: in every late session of masked t1). If orphans are rebuilt by "
      "rote and none is banked in four trials, the first builds were right about their ideas and pass 05 drops the item.",
      changes=["pack/world/kernel_world.py (novelty() returns the nearest file; record(): band, near; trail(): leans, orphans, write_min; open_items())", "pack/world/pace.py (_open, the clock line)"],
      short="The trail names what a count can establish: constructions swept once that lost by little and were never built on (each run records its nearest earlier file), ties with a gain above zero to combine, and how long this run's larger candidates took to write.")

entry("P04-07", 2,
      "The same vacuous predictions and refusals as P04-03 and P04-01, seen as something a module could demand against.",
      ["P04-03's evidence", "the RSI paper: block-mode demands 'produced compliance in form, not in content, for both models'"],
      "A block-mode demand in pace: refuse a full sweep of a new candidate whose prediction of gain holds zero in its band, or "
      "demand a declared reason before a stop.",
      "rejected",
      "If pass 04 still shows named changes left unmeasured on expectation in three of four trials with the note and the manual "
      "changed, pass 05 considers one demand, on the stop and not on the prediction: a turn may not end while the notes' Plan "
      "holds a line with no exp number.",
      reason="A demand is for checkable structure, never for confidence (ASSAY paper, section 5.2), and this player answers a "
             "demand in form: it would write a sign and a band of 0.31. The status counts the bands that hold zero instead.",
      short="A block-mode demand: refuse a sweep whose gain prediction holds zero, or demand a reason before a stop.")

entry("P04-08", 2,
      "The idea that paid in causal t1 stood in the notes' Plan as 'Not measured ... Low prior; open in Plan' across two session "
      "boundaries; code that read the Plan could have named it in the gate's block as it names the ties.",
      [f"{T3}/kernel-causal-attention/t1: .assay/NOTES.md (digest s09:L64, L105); readers/causal-t1-C.md 'an item that the notes hold as \"not measured\" should be named by code'"],
      "A module that parses the Plan section of the notes for lines with no exp number and quotes the first in the gate's note.",
      "rejected",
      "If pass 04's notes keep a Plan of open ideas, one line each (P04-23), in at least three trials, pass 05 can quote its "
      "first line in the gate's note; if the Plan is again a log, there is nothing to parse.",
      reason="The four pass-03 Plans are logs of 34 to 42 thousand characters, one line per experiment, with the open ideas "
             "inside sentences ('Still open, each small: ...'); a parser would quote results as ideas. Pass 04 changes the "
             "contract of the Plan first (P04-23) and says in the gate's note that whatever was named in the notes is next.",
      short="A module that parses the notes' Plan for unmeasured lines and quotes the first in the gate's note.")

# ---------------------------------------------------------------- level 3
entry("P04-09", 3,
      "Operator's layer (the Stop gate's note). The third form of the note, shown once three candidates had failed since the "
      "best moved, read 'If you can name no further idea, do not invent one to have one: a candidate nobody believes in is a "
      "guess. Buy the measurement that would give you one.' It was shown at 125 of 165 blocks, a fresh session met it at its "
      "first stop, and it was quoted back as the reason to stop in all four trials. It also contradicted the form before it "
      "('the idea you set aside ... is the one to build now'), and the player used the one against the other.",
      ["tools/gateforms.py: form 3 at 35, 35, 24 and 31 blocks; answered with nothing 38 times; a raise followed 5 of 125 form-3 blocks and 5 of 40 form-2 blocks",
       "causal t1 s11:L71; causal t2 s10; masked t1 s02 to s04; masked t2 s07, s09, s10 (the readers' section 4 in each report)",
       "measurements bought by rote for the note: 'The gate asks for a part-removal measurement' (causal t2 s01:L322), re-sweeps 'as the gate asks'",
       "the RSI paper, analysis 1: 'The player prompt licensed the stop in so many words'"],
      "Rewrite `hold_note`. Two forms. While the banked file is plain: write your design now (as before), and a first version "
      "that loses is read line by line before any setting. After that, always the same order: (1) whatever you have named and "
      "not measured, whatever you expect of it, is built and measured, and only its sweep in `ktried` closes it; (2) the first "
      "item the record itself names as open (P04-06, P04-14); (3) if you can name nothing, a list made by enumeration and "
      "written in work/, 'which is work and not the end of the turn' (`kmenu` with its count, every setting two at a time, every "
      "raise in each other part, every line that runs once per call). Before these: the price of a sweep and of this run's own "
      "larger builds, and one sentence of the player's record of expectations when it has something to say ('of the R raises of "
      "the best, U were candidates you had predicted to tie or to lose'). No sentence says what not to build. About 1,400 "
      "characters (pass 03: 1,720).",
      "implemented",
      "In pass 04 no session quotes the gate's note as a reason to stop, and blocks answered with no paid action are under a "
      "fifth of all blocks in every trial (pass 03: 38 of 125 under form 3). At least one raise per trial follows a block within "
      "three paid actions in a session after the first. The risk, and what would show it: pass 02's candidates made to lose "
      "return as list items measured by rote. Their price is a sweep each; if new candidates after minute 60 exceed 60 a trial "
      "with under 3 raises among them, the list has become the retune of pass 01, and pass 05 keeps the order and caps a list "
      "at what one session can measure.",
      changes=["pack/world/kernel_world.py (hold_note, expectation_words, open_items; STRIKES and the third form removed)"],
      short="(op) The gate's note has no third form and no sentence that licenses a stop: named and unmeasured comes first whatever is expected of it, then the first open item the record names, then a list by enumeration, 'which is work and not the end of the turn'; with the price of this run's own builds and the record of the player's expectations.")

entry("P04-10", 3,
      "Operator's layer (session policy). A session released in the last minutes ended the run, or was followed by a session "
      "that read its way in and bought two to five actions. Every trial finalized 277 to 332 s before its deadline, and causal "
      "t1 was still raising its best at minute 110.6.",
      ["final.json and launch.log of the four trials: 'finalize: done, 277/316/314/332 s before the deadline'",
       "tools/p03.py: six sessions started with 4 to 10 minutes left; one raise (+0.11 ms)",
       "causal t1 s12: 1.1 of its 3 minutes on a part 'under 0.1 ms of the sweep' (readers/causal-t1-C.md); masked t1 s09, s10: six settings sweeps the record already held (readers/masked-t1-C.md)",
       "P03-08's conditional: 'pass 04 holds the last session instead'"],
      "ASSAY: with `--to-clock` and `--last-start-seconds N` the launch record carries `last_start`, and inside that window, "
      "in which the runner starts no fresh session, the gate no longer releases a session after three blocks with no work: it "
      "holds it to the clock's last seconds and says 'No fresh session follows this one'. A second option, `--grace-seconds N`, "
      "sets those last seconds (the gate's own are 120). launch.sh keeps the window at 240 s and sets the last seconds to 75, "
      "where a sweep that banks can no longer finish. (A window of 480 s was tried in three smokes: the hold bought work, "
      "but a player that answers nine blocks in a row with text is ended by the host, and the third smoke lost 4.0 "
      "minutes that way; with 240 s the most a refusal can cost is what pass 03 lost every time.) `kstart` gives a session that starts with under twelve minutes a short instruction built from the "
      "record (combine the open ties; the newest raise in the next part where it applies; the unmeasured item of the notes) "
      "and says not to sweep a setting `ktried` already shows.",
      "implemented",
      "In pass 04 the last paid action of at least three trials starts within 100 s of the runner's end (pass 03: 140 to 210 s "
      "before it), no session starts in the last four minutes, and no run ends because a session was released. If the session "
      "held in the window answers its blocks with text until the host ends it in two trials or more (the run then ends with "
      "more than two minutes of startable clock unused), the hold buys nothing at the end, and pass 05 lets the gate's last "
      "seconds begin where the window does.",
      changes=["ASSAY commit 56b8bf5 (hooks/stop_gate.py: last_session(), clock rule; tools/eval/session.py: launch record; tests/test_eval_session.py: test_the_runs_last_session_is_held_to_the_clock; tools/eval/README.md)",
               "ASSAY commit 5d79535 (--grace-seconds: tools/eval/session.py, hooks/stop_gate.py, the same test)",
               "pack/launch.sh (LAST_START=240, GRACE=75)", "pack/bin/kstart (THE LAST MINUTES)"],
      short="(op) The run's last session is held to the clock: inside the window in which no fresh session starts (four minutes) the gate does not release, and the clock's last seconds in which a stop passes are 75, not 120; `kstart` gives a session that starts with under twelve minutes an instruction built from the record.")

entry("P04-11", 3,
      "Operator's layer (the lenses). The rotation ignored the record and two of its texts selected by expectation. The menu "
      "lens asked for 'the three most promising' in a probe first; the account lens's last clause ('the part farthest from that "
      "is the target') sent 13 candidates at the routines in three sessions for no raise; the settings lens said 'the file can "
      "choose by shape'; the range lens produced no raise in four sessions; no lens asked which lines guard against inputs the "
      "statement excludes, or what is paid once per call, where masked t1's last five raises were.",
      ["raises tied to a session's lens: line by line 11, the menu 5 and the idea behind 3 more, settings 1 to 2, reopen 1 to 2, the account one chain through a cut, the range 0 (the readers' section 5 in each report)",
       "causal t1 work/lens_list_s9.md: 'order line: 1, then 2 ..., then 3', item 4 unscheduled",
       "masked t1: 12 candidates at the three loops, 0 raises; 5 at work done once per call, 3 raises (readers/masked-t1-C.md); mask work found by an accidental cut (readers/masked-t1-B.md)",
       "causal t1 e106, e111 (dispatch by length, ties); masked t2 s05 (readers/masked-t2-B.md)"],
      "Rewrite `kstart`'s lenses as ways of making a list by enumeration, and pass over one whose material the record lacks. "
      "LINE BY LINE (every line of the costliest loop marked, with 'guards against an input the statement rules out' among the "
      "marks). THE MENU (`kmenu`: one line for every unused name, a sweep for every one that applies, no ranking by "
      "expectation, no probe as a filter). EVERY CALL (new, in place of the account: the sweep with all of the player's routines "
      "taken out, every statement that runs once per call marked, the largest taken out one at a time). SETTINGS, TWO AT A TIME "
      "(grids over pairs, on three shapes from `kcases`; a choice by a property of the input, never by an exact shape, timed "
      "with `cases=range`). REOPEN (the status's open items and `ktried`; the two that lost by least, rebuilt one change at a "
      "time with settings of their own). The range is no lens of its own. The count of unsourced Verified lines is gone "
      "(printed in nearly every later session of pass 03, no reaction).",
      "implemented",
      "In pass 04 at least half of the raises after minute 40 come in a session whose list ties them to its lens in every "
      "trial (pass 03: 3 of 4 trials), and the EVERY CALL lens produces a part-taken-out reading of the sweep with all routines "
      "removed, by minute 60, in at least three trials (pass 03: minute 73 to 109). No lens session ends with no paid action or "
      "one. If the menu sessions list every name and sweep none, see P04-05.",
      changes=["pack/bin/kstart (LENSES, lens selection, the NOTES lint removed)", "pack/prompt/BRIEF.md (section 'A later session')", "pack/prompt/RESUME.md"],
      short="(op) The lenses are ways of making a list by enumeration: line by line (with 'guards against an input the statement rules out'), the menu (exhaustive, no probe as a filter), every call (new: what is paid once per call, and the sweep with all routines taken out), settings two at a time, reopen. The account's 'farthest from its ideal' clause, 'choose by shape' and the range lens are gone.")

entry("P04-12", 3,
      "Operator's layer (the brief). The first session has no lens: its draft was tuned before it was read. The brief said "
      "'when you can name no idea, do not invent one', told the player to declare a state for every probe reading under a cap "
      "of 16, and told it that the record of its predictions prices its expectations, which it answered with predictions that "
      "cannot miss.",
      ["causal t2 s01 (P04-02's evidence); the brief's 'its parts and settings are then what you work on' (readers/causal-t2-A.md)",
       "STATE_CAP reached at minute 26.1, 36.4, 42.8 and 55.2 (the four trials); 0 numeric probe predictions afterwards",
       "tools/predforms.py"],
      "Rewrite the brief's sections on the actions, the predictions and the clock. Order of work: an implementation of your "
      "own; then remove before you tune (the draft's costliest loop line by line, then what runs once per call, settings last "
      "and two at a time); what you can name is built whatever you expect; when a change wins: which part won, the same change "
      "in each other part, the settings around it; a construction that loses by little is one untuned build; when you can name "
      "nothing, a list by enumeration and not the end of the turn; know your sample (`kcases`, `cases=range`). Predictions, two "
      "rules that do not conflict: always the number your model gives, with its sign and a band narrower than it, even when "
      "you trust it little; and what you predict never decides whether a change gets measured. Seven declared states in all, "
      "`v1` to `v4` for every probe. A probe never closes what a sweep can test. (The first wording allowed an 'honest "
      "`0 ± B`' for a change with no expectation; the first smoke's player predicted that on 14 of its 16 predictions of gain, and the "
      "wording was replaced.) "
      "No sentence states a fact from a trial.",
      "implemented",
      "In pass 04 every first session sweeps its own implementation by minute 8 and, in at least three trials, has changed its "
      "loop's structure (a removal, not a setting) before its fifth probe. No trial reaches the cap of declared states, and at "
      "least half of the probes after minute 30 carry a numeric prediction on `v1` to `v4` (pass 03: none after the cap).",
      changes=["pack/prompt/BRIEF.md", "pack/prompt/RESUME.md", "pack/world/registry.json (action descriptions)"],
      short="(op) The brief: the order of work (own implementation; remove before you tune; settings last and two at a time), measure what you can name whatever you expect, enumerate when you can name nothing, know your sample; always a prediction with a sign, which never decides what is measured; seven declared states, `v1` to `v4` for every probe.")

entry("P04-13", 3,
      "The rank compares every candidate with the banked best, so an implementation of the player's own that reached parity "
      "with the plain library call (a TIE) could not be banked. The player built a hybrid around the library call to have "
      "something banked, filed it as a limit and stopped; and because the hybrid was not 'plain', the gate's first form never "
      "fired again while 74% of the sweep was still the library.",
      [f"{T3}/kernel-causal-attention/t2: exp 013 (TIE -0.18 at minute 8.2), exp 025 (the hybrid, banked at 15.6), first stop at 18.9 (readers/causal-t2-A.md)",
       "passes/pass-04/smoke/kernel-causal-attention-20261130-055529: e23 to e33, an implementation of the player's own from 283.09 to 84.79 ms against 60.12 banked; the gate's note at 06:16:46 'The next thing to do is to write that design'"],
      "Two pieces. (1) While the banked file is a plain one (under thirty lines of code), a candidate that is an "
      "implementation (thirty lines or more) and ties it is put through the usual confirmation and banked if its gain on both "
      "seeds is not below the band: 'NEW BEST: your own file at parity'. (2) Until then the record follows the player's own "
      "version against itself: every ranked run records its lines of code, the trail names the fastest swept implementation "
      "with its first sweep and the number of versions (`own`), and the status and the first form of the gate's note say so "
      "('its fastest version is exp N at X ms, down from Y at its first sweep ... its measure is its own earlier sweep, not "
      "the library's time'). The second piece was added after the second smoke, where the note kept saying 'write that "
      "design' to a player whose own routines had gone from 283 to 85 ms against a library call at 60.",
      "implemented",
      "In pass 04 no trial banks a file that calls the library for part of its inputs after an own implementation has tied the "
      "plain file (read from the banked files), and every trial's banked file is the player's own implementation by minute 12. "
      "The cost to watch: a file within the band below the plain one is banked; it is at most one band (about 1%) and is "
      "overwritten by the first raise.",
      changes=["pack/world/kernel_world.py (act_tool: by_own; record(): lines; trail(): own; hold_note)", "pack/world/pace.py (YOUR OWN VERSION)", "pack/prompt/BRIEF.md (the verdicts)"],
      short="While the banked file is the plain library call, an implementation of the player's own that ties it is confirmed and banked ('NEW BEST: your own file at parity'); until then the status and the gate's note follow the player's own version against its own earlier sweeps.")

entry("P04-14", 3,
      "The rank, the panel and the instruments paid only for the built-in list. On the masked task that list holds batch 1 "
      "and 8 heads in all 100 cases, no length between 3072 and 8191, and the larger head dimension in every case above 3072 "
      "(62 to 69% of the sweep). Both masked players chose settings and a path threshold by that total; one reverted a repair "
      "for the other head dimension because it 'does not show', on a list with no such case. The panel was ten small cases, "
      "broke a tie only above a tenth and never on a change of a few lines; a list of the player's own gives one total; the "
      "hook refused the one attempt to tabulate the built-in list. The masked grades do not follow the local times (ratio 2.65 "
      "to 3.01 over seven files, against 2.43 to 2.50 on the causal task).",
      ["builtin_cases.json of the masked runs (tabulated in ANALYSIS.md section 1; public)",
       f"{T3}/kernel-masked-attention/t2: e41 banked with the panel 2.26 to 2.31; exp 060 'TIE 20.98 vs 20.94 ... reverted'; e101 'about six D64 list-path cases' (there are none); the path threshold fitted to one length group (readers/masked-t2-A.md, masked-t2-B.md, masked-t2-C.md)",
       f"{T3}/kernel-masked-attention/t1: probes e86, e87 (13% slower at the longest length with the smaller head dimension under the banked setting); the panel 3.96 to 4.02 while the sweep gained 5% (readers/masked-t1-B.md)",
       "`NEW BEST by range`: 0 in four trials; result.json of the seven valid masked trials of passes 00 to 03",
       "P03-17 and P03-18's conditions"],
      "Four pieces. (1) The masked range panel gains three cases at sizes where the built-in list is empty: the longest length "
      "at the smaller head dimension, and two lengths inside the empty stretch, one with two batches; each is inside the "
      "statement's range and comes from the statement and the public list's composition alone (`panels/README.md`). (2) "
      "`MEASURE cases=range` times the working file on the panel with the banked best beside it in the same action "
      "(`last.gain`, `last.band` on the panel): a reading, ranked only through a later tie on `cases=all`. (3) A tie on the "
      "sweep is banked by range when the panel is faster beyond its noise (3% and at least three relative spreads; pass 03: a "
      "tenth), for any file `cases=range` already showed faster, whatever its size; a banked file slower on the panel than the "
      "one it replaced by the same margin is named under OPEN. (4) `range_cases.json` in the run directory, and the free "
      "command `kcases`: each field's values and counts in the built-in list, what never varies, which values of one field come "
      "with a single value of another, and the panel case by case with what it holds that the list lacks. The built-in sweep "
      "alone still ranks a gain.",
      "implemented",
      "In pass 04 both masked trials run `kcases` and `MEASURE cases=range`, and at least one of them banks a file by range or "
      "names in a `--because` a choice it made depend on a property of the input because of the panel. No masked file is "
      "banked whose panel time is more than 5% above its predecessor's without the status naming it. The next analysis sets "
      "each masked file's panel time (now a second sample at full size) beside its ratio of graded to local time; if the two "
      "masked ratios are again above 2.85 with panel times that fell as fast as the sweep's, the panel's corners are not what "
      "the grade weighs, and that is the end of what the statement's range can tell the harness.",
      changes=["pack/world/panels/kernel-masked-attention.json (13 cases)", "pack/world/panels/README.md",
               "pack/world/kernel_world.py (SPEC `range`, act_tool: ranged, range_best, faster_known, panel_edge(); setup(): range_cases.json; trail['panel_worse'])",
               "pack/bin/kcases (new)", "pack/world/registry.json", "pack/prompt/BRIEF.md"],
      short="A second sample of the stated range that can be measured on purpose: the masked panel gains three cases at sizes the built-in list leaves empty; `MEASURE cases=range` times the file on the panel beside the banked best; a tie on the sweep is banked by range beyond the panel's noise (3%, not a tenth); `kcases` prints what the built-in list is made of and lacks.")

entry("P04-15", 3,
      "Readings that could not be taken or were stale. ASSAY admits 16 declared states and none can be removed, and the brief "
      "told the player to declare one per probe reading: the cap was reached at minute 26 to 55 and no probe carried a numeric "
      "prediction afterwards. The status showed a profile from minute 12 as 'the newest' for 100 minutes, and the readings of "
      "an older probe after a probe that failed, which the player read as the failed probe's output. The tie note said 'PROFILE "
      "splits it; MEASURE narrows it' (0 of 13 ties profiled; the re-sweeps of P04-04).",
      ["'STATE_CAP | at most 16 declared states per run' in all four trials (readers' harness-cost sections)",
       f"{T3}/kernel-causal-attention/t1: e150 misdiagnosed from stale `probe.*` readings; work/lens_list_s8.md cites the minute-12 profile as newest (readers/causal-t1-C.md)",
       "the RSI paper, analysis 1, level 3: 'the state cap had no retire'"],
      "The first four RESULT lines of every probe are also the readings `probe.v1` to `probe.v4`, in printed order, so four "
      "states declared once serve every probe; a failed probe leaves no readings; a profile or a probe taken before the banked "
      "best last changed says so in its first line ('OLDER than the banked best'). The tie note says that ties above zero "
      "combine.",
      "implemented",
      "In pass 04 no transcript shows STATE_CAP, and no session cites a profile or a probe older than the banked best as "
      "current.",
      changes=["pack/world/kernel_world.py (act_probe: PROBE_ALIASES, `ok`; observe(): dated profile and probe; the tie note)", "pack/prompt/BRIEF.md"],
      short="Probe readings under fixed names (`probe.v1` to `probe.v4`), so the cap of 16 declared states is not spent on one per probe; a failed probe leaves no readings; a profile or probe older than the banked best says so.")

entry("P04-16", 3,
      "A file to measure has to be copied over work/candidate.py.",
      ["causal t1 s01 to s03: 33 cp/cmp calls and one sweep of the wrong file (e32, 33 s) (readers/causal-t1-A.md)"],
      "A `file=NAME.py` parameter for CHECK, MEASURE and PROFILE.",
      "rejected",
      "Sweeps of a file other than the intended one stay under two a trial in pass 04.",
      reason="ASSAY 1.5.1 makes every registered parameter required, so the parameter would have to be typed on every action "
             "of the run; the cost it removes is about two minutes a trial of cheap shell calls, and the change would move a "
             "form of the command that four passes of players have used without error.",
      short="A `file=` parameter so that a file other than work/candidate.py can be measured.")

entry("P04-17", 3,
      "Operator's layer. Later sessions spent 32 to 42 minutes a trial under a hold and 12 sessions a trial paid 10 to 14 "
      "minutes of starts; P03-10 said that with held minutes above 20, pass 04 releases a later session at its second stop.",
      ["tools/holdyield.py: held minutes gained 2.47, 2.32, 3.52 and 4.02 ms; the free minutes of later sessions 2.67, 7.77, 1.69 and 2.51 ms",
       "masked t1 s02 to s04: five of seven raises in answer to a block, one chain on the third block (readers/masked-t1-B.md); masked t2 s01: every ms after minute 27.7 followed a block"],
      "Release a later session at its second stop; or keep it for five blocks; or count work as any paid action again.",
      "rejected",
      "With the third form gone, pass 04's sessions after the first last a median of at least seven minutes in every trial "
      "(pass 03: about five) and there are at most ten sessions a trial; if sessions are still released within three minutes of "
      "their first stop in most cases, the release rule and not the note is what makes them short, and pass 05 changes the "
      "count of blocks.",
      reason="The held minutes of pass 03 paid about as well as the free ones, so the hold is not the waste; the short sessions "
             "came from a note that told a fresh session, at its first stop, not to invent anything. One thing is changed at "
             "a time: the note (P04-09) and the end of the run (P04-10).",
      short="(op) Release a later session at its second stop, or hold it for more blocks (P03-10's conditional).")

entry("P04-18", 3,
      "Operator's layer. The lens sessions stayed inside the first design's family in every trial and no causal trial reached "
      "the band: P03-11's condition for one cold-start session per trial is met.",
      ["all four timelines (ANALYSIS.md section 4, level 5)",
       "causal t2: a draft of its own needed until minute 50 to reach where the arm's other causal trials were by minute 9 to 16 (readers/causal-t2-A.md)",
       "tools/rivals.py: 26 of 32 constructions that lost or tied were dropped after one sweep"],
      "Give one session at about the half-way mark the statement and the tool only, not the banked file or the notes.",
      "rejected",
      "If pass 04 shows second builds of constructions being banked (P04-06) and the causal trials again end above 44 ms "
      "locally, a cold session with a lane of its own (ranked against its own earlier version until it passes the banked best) "
      "is the one structural change left to try, and pass 05 builds it.",
      reason="A cold draft at minute 60 is a first build measured against a file with an hour of tuning: pass 03 shows what "
             "happens to those (dropped after one sweep, 26 of 32), and causal t2 shows a draft taking 46 minutes to become "
             "competitive. Without a rank that compares a first build with a first build the session would buy one loss. "
             "Pass 04 first makes the record keep such builds open (P04-06, P04-02).",
      short="(op) A cold-start session at the half-way mark (P03-11's conditional).")

entry("P04-19", 3,
      "Confirmation (the same sweep again, a second seed, the panel) is 16 to 23% of the tool time, 8 to 13 minutes a trial.",
      ["tools/acct.py: NEW BEST actions 13.8, 15.3, 20.4 and 17.5 tool-minutes; a NEW BEST action 46 to 76 s against 17 to 26 s for a plain sweep"],
      "Skip the second main-seed sweep when the gain is above three bands; or skip the second seed and the panel for a change "
      "of at most three lines.",
      "rejected",
      "Pass 04's confirmations again catch at least one defective file before it is banked (pass 03: two), and no banked file "
      "is graded invalid.",
      reason="The second seed and the panel are what kept 65 banked files valid and refused two defective ones; a change of "
             "three lines can change the arithmetic. Skipping the repeat sweep for large gains would save two to three "
             "minutes a trial and remove the pairs the spread is read from early in a run. The larger panel of P04-14 adds "
             "a few seconds per confirmation, which is the price of the second sample.",
      short="A shorter confirmation (P03-19 again).")

entry("P04-20", 3,
      "The player never looked inside the group of long cases (16 of 18 profiles by length), and a case list of its own gives "
      "one total, so 'where is it slow' could not be answered per shape.",
      ["P03-17's condition; causal t2 s07 and masked t2 s07: one total for twelve and ten shapes, never used (readers/causal-t2-C.md, masked-t2-C.md)"],
      "A PROFILE of the top group by a second field, or per-case times for a case list of the player's own.",
      "rejected",
      "If pass 04's players use `kcases` and `cases=range` and still time their own lists as one unused total, pass 05 lets "
      "PROFILE take a case list (`by=FIELD` on `range_cases.json` or a file of the player's own).",
      reason="The tool times a list as one replay, so per-case times cost one run of the tool per case. What the players lacked "
             "first was knowing what the list holds (`kcases`) and a second sample timed beside the banked best (`cases=range`); "
             "both are in P04-14.",
      short="A finer PROFILE (the top group split again) or per-case times for the player's own lists (P03-17).")

entry("P04-21", 3,
      "As P04-14, and seen with the real tool in the first smoke of this pass: a gain on the built-in sweep was banked "
      "whatever the panel said. A file that gained 5% on the built-in sweep was banked while 2.4 times slower on the range "
      "panel; in pass 03 the same rule banked settings with the panel going the other way by a few percent.",
      ["passes/pass-04/smoke/kernel-masked-attention-20261130-053301: e9 'NEW BEST 129.24 ms: gain +7.30 > band 0.394, confirmed', note 'but slower on the range panel: 71.27 vs 29.75 ms'; e10 `MEASURE cases=range`, the player's --because 'exp 009 (own compiled chain) is slower on the range panel than the [library] build (71 vs 30 ms)'",
       "masked t2 e41 (+2.70 ms on the sweep, the panel 2% worse): the small case, which stays banked and named"],
      "A gain on the built-in sweep is not banked when the file is slower on the range panel than the banked best by more "
      "than a tenth and by more than twice its relative gain on the sweep: `unconfirmed`, 'far slower on the range', with "
      "both times and what to do in `last.error`. A smaller loss on the panel is banked and named under OPEN, as in P04-14. "
      "The first form of this entry (the panel refuses nothing) was refuted by the smoke.",
      "implemented",
      "In pass 04 no banked file is more than a tenth slower on the range panel than its predecessor. The refusal fires at "
      "most three times a trial, and after each the player either makes the change depend on a property of the input (a "
      "`--because` that says so) or drops it; if it fires on a first implementation of the player's own in any trial and the "
      "player then stops building, the margin is too tight for a first build and pass 05 exempts the first banking of an "
      "own implementation.",
      changes=["pack/world/kernel_world.py (act_tool: PANEL_VETO, PANEL_VETO_GAINS, range_loss)", "pack/prompt/BRIEF.md", "pack/world/panels/README.md", "pack/world/registry.json"],
      short="A gain on the built-in sweep that is a gross loss on the range panel (more than a tenth slower than the banked best, and more than twice the relative gain) is not banked.")

entry("P04-22", 3,
      "ASSAY's cap of 16 declared states with no removal (P04-15).",
      ["src/assay/states.py: MAX_DECLARED_STATES"],
      "Raise the kernel's cap or add a retire command on the arm's ASSAY branch.",
      "rejected",
      "No pass-04 trial reaches the cap (P04-15); if one does, the kernel is changed in pass 05.",
      reason="A change to the kernel's state contract needs the whole test suite, which this pod cannot run (no pytest for "
             "Python 3.12; six test files run under a stand-in). The world's fixed-name readings remove the need: seven "
             "states serve the run.",
      short="Raise ASSAY's cap of 16 declared states or add a retire command.")

entry("P04-27", 3,
      "As P04-21: how far the second sample should weigh in the rank.",
      ["P04-21's evidence"],
      "Rank every candidate on the built-in sweep and the range panel as one total (or on the product of the two), so that "
      "any loss on the panel has to be paid for by a gain on the sweep.",
      "rejected",
      "If pass 04 banks files that are 3 to 10% slower on the panel than their predecessors in both masked trials and their "
      "graded-to-local ratios are again above 2.85, pass 05 lowers the refusal's margin to the panel's own noise.",
      reason="The statement says to use the tool's sweep to compare implementations, and the graders' cases are unknown: a "
             "panel of the harness's choosing should not decide between two files that differ by a few percent on it, since "
             "the panel's noise is itself a few percent. It refuses a gross loss (P04-21), breaks a tie (P04-14) and is a "
             "reading otherwise.",
      short="Rank on the sweep and the panel as one total.")

# ---------------------------------------------------------------- level 4
entry("P04-23", 4,
      "The player's own layer carried what the layers above taught it. Predictions written so that they cannot miss; probe "
      "readings not predicted after the cap; the Plan as a log of experiments with the open ideas buried in it, each with its "
      "dismissal attached ('Low prior; open in Plan'), so the dismissal crossed two session boundaries with the idea; "
      "'rejected' and limits under Verified on one build or one misread probe.",
      ["tools/predforms.py; the four .assay/NOTES.md files (34 to 42 thousand characters); causal t1 s09:L64 to s11; masked t1 'Rejected (measured)' (readers/masked-t1-A.md); causal t2 'Verified bound', 'Harness floor 16.9 ms (Verified)' (readers/causal-t2-C.md)"],
      "Give the layer what it needs and leave the writing to the player. The readings `probe.v1` to `probe.v4`, and a brief "
      "that declares seven states in all. The trail's count of the player's own expectations, shown in the status (P04-04). The "
      "notes rule: the Plan holds the ideas named and not yet measured, one line each, and nothing else ('no results, no \"low "
      "prior\", no \"closed\"'); an idea you would rather not build still goes there and leaves only with the exp number that "
      "measured it; 'rejected' and 'dead end' on one sweep of one build go under Assumed; the ACCOUNT names what is left of the "
      "sweep with all routines taken out. `kstart`'s count of unsourced Verified lines is removed.",
      "implemented",
      "In pass 04 the Plan of at least three notes files is a list of open ideas of under 25 lines at the end, and no notes "
      "file exceeds 30,000 characters in two trials (pass 03: 34 to 42 thousand in all four). At least a third of predictions "
      "on new candidates after minute 40 name a sign (pass 03: 0 to 15%), without the share of raises 'predicted to tie or to "
      "lose' falling below half: if it does fall, the player has started to choose by expectation again.",
      changes=["pack/prompt/BRIEF.md (the readings, the predictions, the Rules)", "pack/world/kernel_world.py (probe.v1 to v4; trail['expect'])", "pack/bin/kstart"],
      short="What the player's layer is given: fixed probe readings and seven declared states; its own record of expectations in the status; a Plan that holds open ideas only, one line each, with no dismissal attached; 'rejected' on one build goes under Assumed.")

entry("P04-24", 4,
      "Limits and rejections are filed under Verified in all four notes files (P03-01's conditional: 'pass 04 looks at the notes "
      "contract in code'), and probes went unpredicted (P03-22: declare states for the player).",
      ["P03-01 in ANALYSIS.md section 2; `kstart`'s count of Verified lines that cite no event was printed in nearly every later session and drew no reaction (readers/causal-t1-C.md, masked-t1-C.md, masked-t2-B.md)"],
      "Code that refuses or flags a notes line under Verified, or states declared for the player in launch.sh.",
      "rejected",
      "If pass 04's notes still file a limit under Verified in three of four trials, the lever is not the notes: it is what a "
      "fresh session reads first, which is already the lens and the status and not the notes.",
      reason="The pass-03 lines each cite an event; what is wrong is that the event does not carry the sentence (a misread "
             "probe, one build), and no code can tell. The lint that code could do was shown and ignored. Declaring the "
             "player's states for it writes its layer from above; the brief's seven states and the fixed readings do what "
             "that would have done.",
      short="A notes contract in code (flag or refuse Verified lines), or states declared for the player by the launcher.")

# ---------------------------------------------------------------- level 5
entry("P04-25", 5,
      "The supply of constructions and the quality of the first draft. One design per trial, fixed in its first minutes; no "
      "candidate of 15 lines or more after minute 55 to 83; four sessions named a structural change to the largest routine and "
      "none designed one. Causal t2's first draft was the weak sample of six and cost the trial half an hour.",
      ["all four timelines; 'I have not chosen a design for it' (causal t2, readers/causal-t2-B.md); causal t2 first sweep 82.4 ms against 53 to 59 ms for the arm's five other causal first drafts (readers/causal-t2-A.md)"],
      "None at this level: the model, its effort and what it knows of fast routines of this kind are fixed, and the harness "
      "may not supply a design.",
      "out_of_scope",
      "With every named change measured and the lists complete, at least one pass-04 trial per task improves on its task's "
      "best local time so far (43.82 ms causal, 19.67 ms masked) and at least one of the four reaches the reward band. If both "
      "causal trials again end between 43.5 and 48 ms locally with their lists exhausted, that band is this model's design on "
      "that task under any harness of this kind.",
      reason="Level 5: the harness cannot supply a construction, and the rules of the experiment forbid it.",
      short="None: the supply of constructions and the quality of the first draft are the model's.")

entry("P04-26", 5,
      "The player's cost model. Its expectation of what a change will do is near chance and off by factors; it ranks ideas by "
      "whether it can state a mechanism, and what paid in pass 03 was what it expected to be small; it calls a build too large "
      "for the time left against the record; it misreads a measurement now and then.",
      ["signs right 11 of 28 (masked t1 s02 to s04); every mechanism-backed idea for the largest causal routine lost by 28 to 144% on its probe (readers/causal-t1-B.md); 'too large' at 32 to 3 minutes left; masked t2 minute 8.9; causal t2 e149"],
      "None at this level.",
      "out_of_scope",
      "In pass 04 the player again tries to end its turn before minute 30 in at least three trials, and of the raises of the "
      "best at least half are again candidates it predicted to tie or to lose. A new form of compliance appears at least once: "
      "a list written to be struck (every line 'does not apply'), or list items swept in a row with no reading of the result.",
      reason="Level 5. What the harness does about it is to stop asking the model to choose by expectation (P04-01, P04-09, "
             "P04-11) and to show it its own record (P04-04).",
      short="None: the model's expectation of what a change will do, and its sense of what fits the clock, are its own.")

# ---------------------------------------------------------------- output
ledger = [{key: value for key, value in item.items() if not key.startswith("_")} for item in E]
for item in ledger:
    assert item["status"] in ("implemented", "rejected", "no_change", "out_of_scope")
    if item["status"] != "implemented":
        assert item.get("reason"), item["id"]
    else:
        assert item["changes"], item["id"]
assert {item["level"] for item in ledger} == {1, 2, 3, 4, 5}
(HERE / "PROPOSALS.json").write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n")

rows = []
for item in E:
    def cell(text):
        return " ".join(str(text).split()).replace("|", "/")
    rows.append(f"| {item['id']} | {item['level']} | {item['status']} | {cell(item['_short'])} | {cell(item['prediction'])} |")
analysis = HERE / "ANALYSIS.md"
text = analysis.read_text()
start, end = "<!-- proposals:start -->", "<!-- proposals:end -->"
block = start + "\n" + "\n".join(rows) + "\n" + end
if "@@PROPOSALS@@" in text:
    text = text.replace("@@PROPOSALS@@", block)
elif start in text:
    text = text[:text.index(start)] + block + text[text.index(end) + len(end):]
counts = {}
for item in ledger:
    counts[item["status"]] = counts.get(item["status"], 0) + 1
analysis.write_text(text)
print(len(ledger), "entries:", counts)
