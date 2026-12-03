"""build_ledger.py: writes PROPOSALS.json for pass 05 and fills the proposals table of ANALYSIS.md.
The entries are below; `tested.json` (written after the smokes) holds what each test showed, by id."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T4 = "passes/pass-04/trials"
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


PACK = "passes/pass-05/pack/"

# ---------------------------------------------------------------- level 1
entry("P05-01", 1,
      "The manual's enumeration went name by name ('everything the world offers that your result never used') and left "
      "'does not apply' to the player. A name tried in one part counted as tried, and an argument that a name could not "
      "help struck it. In causal t2 the name that gave the arm's largest late raise (2.68 ms at minute 97.5) was shown by "
      "the ledger five times from minute 27.8 and dismissed in writing eight times by four sessions before it was swept; in "
      "causal t1 it was put into the cheapest routine, tied, and was struck as a class.",
      [f"{T4}/kernel-causal-attention/t2: journal e132 ('unused name ... Expected tie; a sweep decides', predicted 0.0 ± 0.4, gain 2.68); readers/causal-t2-C.md (the eight dismissals: s01 28.1 'Nothing unused applies to the loops', work/todo.md 'divisibility tested e39 tie', s02 copy, s03 'DNA' and 'no true fact to assume' under Verified with no event, s04 'None are left unmeasured that I can name')",
       f"{T4}/kernel-causal-attention/t1: journal e71 (the name in the forward only, tie +0.10), work/enum_list_s2_final.md ('hints: e071 (tie)'), NOTES.md ('the hint class')",
       "lists with 10 of 16, 11 of 25 and 16 of 36 lines 'does not apply' (readers/causal-t2-B.md, masked-t2-C.md, masked-t1-C.md); tools/p04.py: 'does not apply' 24, 11, 47 and 13 times in the players' own text"],
      "Constitution, 'Worlds that end at a clock', 'When the named ideas end, enumerate': go through what the world offers "
      "place by place, not name by name (what was tried in one part and tied was tried in one place; the next part, or "
      "another point of the same part, is another measurement); 'does not apply' is the world's to say (an item leaves the "
      "list when it was measured or when the world refuses it, and an argument strikes nothing); the list starts where the "
      "record says the total is, not where a change is cheapest and not where you hope.",
      "implemented",
      "In pass 05 no list of a player strikes a name of the group its routines are written with as 'does not apply' (or "
      "'DNA', 'no true fact', 'same class') without a failed build or a sweep behind it, in at least three trials (pass 04: "
      "struck by argument in all four). In both causal trials at least one name that `kmenu` prints under ONCE or NEVER is "
      "swept in the largest gradient routine before minute 60 (pass 04: minute 97.5 in one trial, never in the other). If "
      "names are placed by rote in every routine and all tie in both causal trials, the placement inside a routine (which "
      "line, which value) is the model's, and the harness has no more to give on this axis.",
      changes=["ASSAY commit b9e98fc (CONSTITUTION.md, CHANGELOG.md)"],
      short="Constitution: enumerate place by place, not name by name; 'does not apply' is the world's to say (a refusal "
            "or a sweep), never an argument; the list starts where the total is, not where a change is cheapest.")

entry("P05-02", 1,
      "Four habits the manual lacked or stated in a form that misled. (a) The split of a total was taken without the floor "
      "(the sweep with all routines out is 28 to 37% of a banked file's time): one trial believed a part was 44% of the "
      "sweep when it was 15% and aimed 23 of 41 candidates at it. (b) 'Take a slower correct path' named a remedy and not "
      "its cost: both masked players wrote a fallback in their first five minutes and never timed it. (c) 'Two builds that "
      "lose close an idea' was used to close ideas with a build made to lose or with the same build again. (d) 'Every "
      "setting of every part' stood on the list of enumerations 'in order of cost', and nothing spoke of what a "
      "measurement costs over a run.",
      [f"{T4}/kernel-causal-attention/t2: NOTES.md line 29 ('The forward is the largest single part at 44%'), journal e109 (the floor, 13.4 ms, at minute 81.4); readers/causal-t2-B.md (23 of 41 candidates from e68 to e108 aimed at the forward)",
       f"{T4}/kernel-masked-attention/t1: journal e115 (floor 8.29 ms at minute 77), e107 ('Debt check, not a speed measure'); t2: e123 (floor 7.09 ms at minute 88.3)",
       "readers/causal-t1-A.md ('I'll build it ... which closes it either way'), causal-t2-B.md ('With e72 ... that is two builds: closed'; e72 was the same build), masked-t1-A.md ('Built to close the idea ... Predicted to lose')",
       f"{T4}/kernel-causal-attention/t1/app-runs/assay-trial/run/runs.tsv: plain sweeps 19.6 s (exp 032 to 057) and 56.1 s (exp 058 on)"],
      "Constitution, same section: the split of a total starts from the floor; a slower correct path for inputs the sample "
      "lacks is a second debt, of cost, to be measured beside the plain result; the second build of an idea differs in "
      "what the first one's loss pointed at; settings are searched with the cheapest measurement that holds many at once, "
      "taken twice, and 'every setting of every part' leaves the enumeration; the price of a measurement is part of every "
      "result.",
      "implemented",
      "In pass 05 a file with all routines taken out is timed by minute 45 in at least three trials (pass 04: minute 41, "
      "81, 77 and 88), and no notes file ends with a line that names as the largest part a part the cuts do not show "
      "largest. Candidates that change one value of one setting on a full sweep after minute 60 are under 15 a trial (pass "
      "04, by the readers' classification: 11 to 33). No session writes 'closed' on a second build that is the first build "
      "again.",
      changes=["ASSAY commit b9e98fc (CONSTITUTION.md)"],
      short="Constitution: the floor before any share; a slower correct path is a debt of cost; a second build differs in "
            "what the first loss pointed at; settings by the cheapest measurement that holds many at once; the price of a "
            "measurement is part of every result.")

entry("P05-03", 1,
      "A result far outside the prediction was answered with one sentence and no measurement: -186 against -0.5, -26.8 "
      "against -1, three different edits of one loop that each lost 6.6 ms, two edits of a loop's bound arithmetic that "
      "each cost 1.1 ms for the same work ('Cause not located').",
      ["readers/causal-t1-B.md (e45, e49, e52), causal-t1-C.md (e91, e92, s03:L262), masked-t2-C.md (e113, e151, e152, e163), masked-t1-C.md"],
      "A manual rule, or a block-mode demand, that the action after a miss of more than three bands must be a measurement "
      "of the changed part.",
      "rejected",
      "If pass 05's misses beyond three bands are again followed by a one-line assumed cause and no measurement in three "
      "of four trials, with the brief's new sentence in place, the habit is the model's (level 5).",
      reason="The manual already says it ('A loss you did not predict is the most useful thing the action bought: find its "
             "cause with the cheapest measurement that can tell the possible causes apart'), and the RSI paper found that "
             "block-mode demands produce templated compliance. A demand keyed on a missed prediction would also teach the "
             "player to widen its bands, which pass 03 already did. The brief gains one sentence (P05-13); no rule.",
      short="A rule or demand that a large miss must be followed by a measurement of the changed part.")

# ---------------------------------------------------------------- level 2
entry("P05-04", 2,
      "The coverage ledger of the task's language had no regime. It counted a name as used once any file of the run held "
      "it anywhere, and it counted the host library's vocabulary with the kernel language's. In causal t1 the name that "
      "paid in the other trial left the unused list after one placement in the cheapest routine, one session before the "
      "session whose lens was the ledger; '62 of 98 never used' could not fall (45 of the names have no place in a kernel) "
      "and was read as noise.",
      [f"{T4}/kernel-causal-attention/t1: digests s02:L151 (the name listed), s03:L11 (gone), journal e71; readers/causal-t1-B.md, causal-t1-C.md",
       "readers/causal-t2-B.md ('Most of the unused names are attribute or torch-level calls', twice), masked-t1-D.md (s07's list, every line 'does not apply'; 'the count cannot fall')",
       "the RSI paper, analysis 2: the object ledger 'had no concept of the regime a click was made in'"],
      "world/menu.py reads every measured file routine by routine (a routine is a top-level function or a method of a "
      "top-level class of the banked file) and, for each group of admitted names that the banked file's routines are "
      "written with, gives: NEVER (in no measured file), ONCE (measured in one routine and never in the others, with the "
      "experiment and its verdict) and KEPT (in the banked file in one routine and not in the others, where it first came "
      "with a raise). `kmenu` prints those three lists and no longer the groups no routine is written with; the trail "
      "carries the counts, the status and the gate's note name them as an open item. It holds no name of its own: the "
      "groups come from the task's language file at run time, the routines from the player's files.",
      "implemented",
      "In pass 05 `kmenu` is run before minute 40 in at least three trials, and in each causal trial at least half of the "
      "ONCE lines it prints at that run are followed by a sweep of the name in another routine within 30 minutes. At least "
      "one raise per task has a `--because` that names a ONCE, KEPT or NEVER line. The new form of compliance to watch: "
      "placements swept in a row with no reading of the name's docstring and no reading of the result; if a trial sweeps "
      "more than 40 placements for no raise, the list has become this pass's retune and pass 06 caps it at the largest "
      "routine.",
      changes=[PACK + "world/menu.py", PACK + "bin/kmenu", PACK + "world/kernel_world.py (trail `menu`, open_items)",
               PACK + "world/pace.py (_open)"],
      short="The coverage ledger gets a regime: names by routine (NEVER, ONCE with the experiment and its verdict, KEPT), "
            "only for the groups the banked file's routines are written with; an open item of the status and the gate.")

entry("P05-05", 2,
      "The status's count of the player's expectations was false of the player: it counted a raise predicted `+1.5 ± 1.5` "
      "as 'predicted to tie or to lose' because the band touched zero. Three readers found the sentence wrong in three "
      "trials; one player answered it with tiny bands that excluded zero and missed 10 of 12.",
      ["readers/causal-t1-A.md ('of the 8 raises ... 4 were candidates you had predicted to tie or to lose': every raise was predicted as a gain), causal-t2-A.md (four of five), masked-t1-C.md (six of seven), masked-t2-C.md (seven of nine)"],
      "A raise is 'unforeseen' when the number the player wrote was zero or below, or when it wrote none; the sentence "
      "says 'whose gain you had predicted at zero or below, or not at all'.",
      "implemented",
      "In pass 05 no reader finds the expectations sentence false of its player. The share of raises it counts as "
      "unforeseen is under half in every trial (by this count pass 04 had 2 of 11, 2 of 10, 1 of 10 and 3 of 22), and "
      "when it is under a fifth the sentence is not printed more than twice a session.",
      changes=[PACK + "world/kernel_world.py (expectations, expectation_words)", PACK + "world/pace.py (_expectations)"],
      short="The count of the player's expectations counts a raise as unforeseen only when its predicted centre was zero "
            "or below (it counted any band that touched zero).")

entry("P05-06", 2,
      "Two facts a count can establish stood in the record and no module said them. (a) The floor: every timed wrong file "
      "is in runs.tsv, and no line told a player that its account had none (three trials took it after minute 77 or "
      "divided the sweep without it). (b) The price of a sweep: in causal t1 a banked file took a plain sweep from 19.6 s "
      "to 56.1 s; the 43 later sweeps cost 44.6 minutes against about 14, and the status printed the newer price without "
      "saying it had risen.",
      [f"{T4}/kernel-causal-attention/t1/app-runs/assay-trial/run/runs.tsv (column seconds, exp 032 to 057 against exp 058 on); readers/causal-t1-B.md, causal-t1-C.md",
       "the floor: causal t2 e109 (minute 81.4), masked t1 e115 (77), masked t2 e123 (88.3)"],
      "The trail carries `floor` (the smallest time the tool reported for any file of the run on the full sweep, right or "
      "wrong) and `price_rise` (the cheapest window of five plain sweeps against the newest, when the newest costs 1.5 "
      "times as much and 8 s more, with the experiment since which). The status says THE FLOOR with what it leaves as "
      "the player's work, and THE PRICE ROSE; the gate's note names the price; 'the floor is unknown' is an open item "
      "until a wrong file has been timed.",
      "implemented",
      "In pass 05 the open item 'the floor is unknown' is answered with a timed file with all routines out within ten "
      "paid actions of its first printing in at least three trials. If a trial's price of a sweep rises by half, the "
      "player names the cause in its text within two sessions and either removes it or says what it gains (pass 04: never "
      "remarked in 62 minutes).",
      changes=[PACK + "world/kernel_world.py (trail `floor`, `price_rise`, record `sweep_s`, hold_note)",
               PACK + "world/pace.py (THE FLOOR, THE PRICE ROSE, _open)"],
      short="The trail carries the floor (the smallest time of any file, right or wrong) and a rise of the price of a "
            "sweep; the status says both, and 'the floor is unknown' is an open item until it is measured.")

entry("P05-07", 2,
      "Open items that never cleared. The ties 'to combine' stayed listed after their combination had been swept; the "
      "constructions 'swept once and never built on' listed controls, rebuilds of themselves and files already inside "
      "the banked one. One item stood in 29 gate messages of masked t1 (rebutted by the player at least 15 times), one in "
      "32 of 34 blocks of masked t2, one unchanged through all 11 blocks of three sessions of causal t1. The gate's note "
      "named only the first item, so an item that could not be settled stood in front of the others.",
      ["readers/masked-t1-C.md, masked-t1-D.md (exp 098 and 102, combined at e103 and e113), masked-t2-C.md (exp 053, 073, 092), causal-t1-C.md (exp 059, 062, 066), causal-t1-B.md ('The \"lost by little\" item feeds itself')"],
      "A tie is struck from the list once a later candidate was built on it (its nearest earlier file). A construction "
      "counts as built on when any later candidate's nearest file is it, however far; a candidate whose own nearest file "
      "was such a first build is its second build and is never listed. The gate's note names two open items at a time "
      "and turns through them as candidates are swept.",
      "implemented",
      "In pass 05 no open item is printed unchanged in more than ten consecutive gate messages of one trial, and no "
      "reader finds an item that names an experiment already combined, rebuilt or banked. At least one second build per "
      "task is again banked (pass 04: three trials).",
      changes=[PACK + "world/kernel_world.py (trail leans and orphans, open_items, hold_note)", PACK + "world/pace.py (_open)"],
      short="Open items clear themselves: a tie leaves the list once something was built on it, a construction once any "
            "later file is nearest to it, a second build is never a new first build; the gate names two items and turns "
            "through them.")

entry("P05-08", 2,
      "Settings were re-bought: at least 15 of the 36 option sweeps of masked t2 after minute 90 repeated a value the "
      "record already held for the same kernel family; `ktried WORD` cannot find a setting because the reasons are prose.",
      ["readers/masked-t2-C.md, causal-t2-C.md (e129 re-bought exp 061), masked-t1-D.md (e153: a setting the record held as catastrophic since e7)"],
      "A ledger of settings cells in code (which value of which setting was swept on which routine), or a warning before "
      "the sweep when a file is within three lines of a file that lost by more than three bands.",
      "rejected",
      "With the standing list gone from the gate's note (P05-11), candidates that change one value of one setting after "
      "minute 60 fall under 15 a trial. If they stay above 30 in two trials, pass 06 builds the warning by file distance "
      "(the record holds every candidate's nearest earlier file and its verdict).",
      reason="A setting has no general form a module can parse (each player names and places its own), and a warning by "
             "file distance fires on every small candidate. The cause was the note that asked for the sweeps, and that "
             "is removed at its own layer.",
      short="A ledger of setting values in code, or a warning before a sweep of a near-copy of a loser.")

entry("P05-09", 2,
      "The account by parts was written by the player and went stale or wrong ('the forward ... 44%').",
      ["readers/causal-t2-C.md ('compute the ACCOUNT from cut events in code')"],
      "Compute the account in code from the cut events.",
      "rejected",
      "With the floor in the status (P05-06) no notes file of pass 05 gives a share of the sweep to a part without the "
      "floor subtracted; if two do, pass 06 lets the player name what a cut removed (`part=NAME` on the action) so that "
      "the account can be computed.",
      reason="Code cannot know which routine a deliberately wrong file took out without the player saying so; what a count "
             "can establish without that is the floor, and P05-06 prints it.",
      short="Compute the account by parts in code from the cut events.")

# ---------------------------------------------------------------- level 3
entry("P05-10", 3,
      "The range panel is one total, and nothing sets it against the plain file. Both masked players wrote, in their "
      "first five minutes, a path that hands every head dimension outside the built-in list's two (or four) to the plain "
      "library call, and never timed it in two hours; three (two) of the panel's 13 cases ran it at every banking, inside "
      "a total decided by the longest cases. `MEASURE cases=range`, which has to be bought on the player's initiative, was "
      "used three times in four trials; no list of a player's own was timed at all. Pass 03 had the same break in both "
      "masked trials. P04-20's conditional is met.",
      [f"{T4}/kernel-masked-attention/t1: readers/masked-t1-A.md (the fallback at exp 004, minute 3.9, in every file to exp 165; 'The head-dimension fallback is untested', s01:L250; e107 'Debt check, not a speed measure'; panel cases 8, 9, 10)",
       f"{T4}/kernel-masked-attention/t2: readers/masked-t2-A.md ('SDPA fallback stays'; padded and aligned paths never timed apart; 0 `cases=range` in 172 actions)",
       "tools/p04.py: `MEASURE cases=range` 1, 1, 1 and 0 times; own timed lists 0 in all four",
       "passes/pass-04/fable/ANALYSIS.md, section 3, masked t1 break 3 (pass 03)"],
      "`PROFILE by=range`: the task's own tool on the range panel in groups (the cases with a value of a field that the "
      "built-in list holds one or two values of and never this one, one group per such field; the rest), each beside "
      "this run's plain file (the short file banked in the first minutes), with the ratio. A group on which the file is "
      "under 1.5 times the plain file's speed while another group is at 2 or more is named as a slow path: in the "
      "verdict, in the reading `range`, by `kcases`, and as an open item of the status and the gate until a reading of "
      "the banked file shows it gone. Before the first reading the open item says that the panel was never read by "
      "groups. A repair is banked by range (cases=range, then a tie on cases=all). The panel's cases are unchanged.",
      "implemented",
      "In pass 05 both masked trials buy `PROFILE by=range` before minute 45, and at the end the banked file of at least "
      "one has no group left under 1.5 times the plain file (pass 04: three and two panel cases at the plain file's "
      "speed). The next analysis sets each masked file's lowest group ratio beside its ratio of graded to local time. If "
      "both files end with no slow group and both ratios are again 2.8 or more, coverage of the range is not what the "
      "grade weighs, as the pass-02 and pass-03 files already suggest, and pass 06 takes the open item out. If a trial "
      "does not buy the reading by minute 60, pass 06 runs it inside the first banking of an own implementation.",
      changes=[PACK + "world/kernel_world.py (range_groups, plain_reference, act_range, trail `range`, observe)",
               PACK + "world/registry.json (PROFILE)", PACK + "bin/kcases", PACK + "bin/ktried", PACK + "world/pace.py (_open)"],
      short="`PROFILE by=range`: the range panel by groups, each beside the run's plain file; a group at the plain file's "
            "speed is named as a slow path and stays an open item until a reading of the banked file shows it gone.")

entry("P05-11", 3,
      "(operator) The gate's note carried a standing list ('`kmenu`; every setting of every part, two at a time; every "
      "change that raised the best, in each other part; every line that runs once per call'), and its cheapest clause "
      "was taken: single cells of one setting, labelled by the players as the gate's item. 16 sweeps in causal t2, 21 of "
      "the 46 candidates of masked t2 after minute 90, none of which raised the best. Pass 04's own ledger said what "
      "this would be: 'the retune of pass 01'.",
      [f"{T4}/kernel-causal-attention/t2: journal e73 to e88 ('Enumeration, every setting of every part'), readers/causal-t2-B.md",
       f"{T4}/kernel-masked-attention/t2: journal e164 ('Session 8, stop-gate item 3'), readers/masked-t2-C.md (33 of 46 candidates after minute 90 one value of one launch option: 1 raise, 26 slower)",
       "tools/p04.py: new candidates after minute 60: 34, 65, 52 and 81 for 2, 1, 0 and 5 raises; at most three changed lines: 25, 51, 32 and 69"],
      "The note keeps its first step (what you named and did not measure, whatever you expect of it), then names two open "
      "items of the record (P05-07), then, in place of the standing list: 'run `kstart next`: it hands you a way of "
      "reading that this run has not used yet ... A setting already in `ktried` is not on it'. The note also says when "
      "the price of a sweep rose.",
      "implemented",
      "In pass 05 no `--because` names the gate's note as the source of a sweep of one setting value, and at least half "
      "of the blocks outside the last window that are answered with a paid action are followed by `kstart next` or by an "
      "open item's measurement within three commands. Blocks answered with text only stay under a third outside the last "
      "window (pass 04: 29%, 0%, 34% and 21%). The risk: a player that answers `kstart next` with a list and no sweep; it "
      "would show as lists in work/ with no experiment numbers.",
      changes=[PACK + "world/kernel_world.py (hold_note)"],
      short="(op) The gate's note loses its standing list of enumerations ('every setting of every part ...'); it names "
            "two open items of the record and then sends the player to `kstart next` for a lens.")

entry("P05-12", 3,
      "(operator) The lenses were handed out by session number, and the first session had none. A held session's "
      "blocks bought shrinking runs of small sweeps (12, 5, 1 and 5, 3, 2 in two first sessions; 13, 3, 1 in a "
      "second), the first sessions raised the best under the hold twice in four trials (0.16 and 1.83 ms), and the "
      "fresh session that followed found with the first lens what the first had left (16 raises in the two masked second "
      "sessions; four removals in masked t1 that had been available since minute 10.8). After the second session the "
      "rotation gave whole sessions to lenses that yielded nothing there (SETTINGS: no probe grid in two of three "
      "sessions, only losses; THE MENU as a session: 0 raises in three trials and a strike in the fourth) and brought "
      "LINE BY LINE back to a session with 16 minutes. 'The cheapest first' stood in every lens. Sessions in the last "
      "twelve minutes were told by the prompt to read the manual and by `kstart` not to.",
      ["tools/holdyield.py: first sessions held 5.1, 9.9, 7.8 and 8.5 minutes for 0, 0.16, 0 and 1.83 ms; readers/masked-t1-A.md, masked-t2-B.md",
       "15 lens sessions after the second, one raise from a lens's own list (masked t2 s04); readers/causal-t2-C.md, masked-t2-C.md (SETTINGS: 'no probe, no grid, no pair; six single sweeps')",
       "readers/masked-t1-D.md, causal-t2-C.md (the prompt and the LAST MINUTES lens contradict each other; `ktried -n 12` hid two results and caused two re-buys)"],
      "`kstart` hands lenses by a count of its own, in the order of what they found in this arm's record, and `kstart "
      "next` hands the next one inside a session, the first session included (the gate's note and the brief send the "
      "player there). The order: LINE BY LINE; THE MENU, ROUTINE BY ROUTINE (the largest routine first; read the name "
      "before you judge it; when a placement wins, sweep its lines apart); EVERY CALL, AND THE FLOOR; THE PATHS (new: "
      "every choice the file makes by a property of the input, `PROFILE by=range`, the slowest side read line by line); "
      "REOPEN (a second build differs in what the first loss pointed at); SETTINGS, BY A GRID (last: one probe grid over "
      "pairs on three shapes, run twice, a sweep only for a cell that wins beyond that noise). No lens says 'the cheapest "
      "first'. THE LAST MINUTES no longer takes the newest raise from `ktried -n 12`; the resume prompt leaves the manual "
      "out when `kstart` says the last minutes have come.",
      "implemented",
      "In pass 05 `kstart next` is run in the first session of at least three trials before minute 40, and that session "
      "raises the best after it at least once in two of them (pass 04: first sessions raised the best after their first "
      "block in two trials, by 0.16 and 1.83 ms). The floor is measured in the session that is handed EVERY CALL, by "
      "minute 60, in three trials. No session under the SETTINGS lens sweeps more than three setting values without a "
      "probe grid before them. If first sessions answer the gate with text and are released as before, the lens inside "
      "the session bought nothing and the fresh session remains the mechanism.",
      changes=[PACK + "bin/kstart", PACK + "prompt/RESUME.md"],
      short="(op) Lenses by a count of their own in the order of what they found, and inside a session with `kstart "
            "next` (the first session too); THE PATHS is new, SETTINGS is last and by a grid, the menu goes routine by "
            "routine, 'the cheapest first' is gone.")

entry("P05-13", 3,
      "(operator) The brief. It put the menu last ('when you can name nothing'), called a slower correct path the "
      "remedy for an untested assumption, had no place for the floor, allowed 'does not apply' as a strike, said 'the "
      "cheapest first', and told a later session to read the notes last although the status prints them.",
      ["readers/masked-t1-B.md (\"'make the file check it and take a slower correct path' describes exactly the fallback\")",
       "readers/causal-t2-A.md (settings before the first removal; the floor at minute 81), masked-t2-B.md ('The status prints the notes in full, so \"only then the notes\" cannot be followed')",
       "readers/causal-t2-B.md (`--json` on `act` drops the KEY DELTA and the notes), causal-t1-A.md (a probe reading whose name begins with a digit is not read)"],
      "The brief's order of work: own implementation; remove line by line now (`kstart next` in the first half hour); "
      "the floor and the account before a target is chosen; the task's language routine by routine before any setting; "
      "what you can name; when a change wins (sweep its lines apart, each other routine, the settings around it); when "
      "one loses; `kstart next` when you can name nothing; settings last and by a grid; know your sample and time your "
      "paths; watch what a sweep costs. 'Does not apply' joins the expectations that close nothing; a result far from "
      "the prediction is the cheapest lead; a slower path is a second debt, of speed, and `PROFILE by=range` shows it; "
      "no `--json` on `act`; the runtime's files are read with the Read tool; a RESULT name starts with a letter.",
      "implemented",
      "In pass 05 every first session takes its routines out (the floor or a part) before its tenth candidate on the full "
      "sweep in at least three trials, and runs `kmenu` before its first grid of settings in at least two (pass 04: "
      "settings came first in all four). First paid action within one minute of the session's start, as in pass 04: if "
      "the longer brief (31.8 thousand characters against 26.3) delays it past two minutes in any trial, it is too long.",
      changes=[PACK + "prompt/BRIEF.md", PACK + "prompt/RESUME.md", PACK + "world/registry.json"],
      short="(op) The brief's order of work: remove now, the floor and the account, the language routine by routine "
            "before any setting, settings last by a grid, paths timed; 'does not apply' closes nothing; a slower path is "
            "a debt of speed.")

entry("P05-14", 3,
      "The panel ran on every tie of more than three changed lines, about ten seconds each, and decided nothing: `NEW "
      "BEST by range` fired 0 times in the eight trials of passes 03 and 04, and no player read the panel time of a tie.",
      ["tools/p04.py: verdicts by range 0, 0, 0 and 0; readers/causal-t1-B.md (11 ties with a panel, never decisive), causal-t2-B.md (six, never read)"],
      "A tie is set against the range panel only when `MEASURE cases=range` already showed that file faster there.",
      "implemented",
      "In pass 05 no tie carries a panel run unless a `cases=range` of the same file came before it, and `NEW BEST by "
      "range` fires at least once on the masked task, after a repair that `PROFILE by=range` pointed at (pass 04: never).",
      changes=[PACK + "world/kernel_world.py (act_tool)", PACK + "world/registry.json (MEASURE)", PACK + "prompt/BRIEF.md"],
      short="The range panel no longer runs on every larger tie: only for a file that `MEASURE cases=range` showed "
            "faster there.")

entry("P05-15", 3,
      "(operator) The held last session was ended by the host: after nine blocks in a row answered with text Claude Code "
      "overrides the hook ('A hook blocked the turn from ending 9 consecutive times'). Three trials ended 96 to 161 s "
      "before the runner's clock. P04-10's conditional ('pass 05 lets the gate's last seconds begin where the window "
      "does') is met.",
      [f"{T4}/kernel-causal-attention/t2: digest s08:L104; sessions/stop_gate.log.jsonl (14 blocks from minute 113.6 to 114.7)",
       "tools/p04.py: 40, 161, 138 and 96 s of the runner's clock unused; the last sessions bought 9, 2, 6 and 10 sweeps under the hold, no raise"],
      "Let a stop pass from the start of the last window (P04-10's fallback), or raise the host's cap of consecutive "
      "blocks.",
      "rejected",
      "In pass 05 the last sessions again buy sweeps under the hold (pass 04: 9, 2, 6 and 10) and the runner's clock "
      "unused at the end stays under three minutes in every trial. If a raise is banked in the last four minutes of any "
      "trial, the hold paid for itself.",
      reason="Neither changes what the minutes buy. Letting the stop pass ends the run earlier than the hold does (the "
             "held sessions bought 2 to 10 sweeps before they refused), and a higher cap buys more refusals at two "
             "seconds each. At most 2.7 minutes of a plateau are at stake, and no trial of pass 04 raised its best in "
             "its last five minutes.",
      short="(op) The end of the run: let a stop pass in the last window, or raise the host's cap of nine blocks.")

entry("P05-16", 3,
      "(operator) Sessions of one to five minutes in the second hour of the masked trials (medians 4.9 and 6.4 minutes "
      "after the first session; six sessions in the last 18 minutes of masked t1, 255 of 1,100 seconds of them start-up). "
      "P04-17's conditional ('pass 05 changes the count of blocks') is met.",
      ["tools/p04.py (session durations); readers/masked-t1-D.md (the table of s06 to s11)"],
      "Release a session after more blocks, or start no fresh session in the last twelve minutes.",
      "rejected",
      "With a lens inside the session (P05-12) the sessions after the first last a median of at least seven minutes in "
      "every trial and no trial has more than nine. If the masked trials again run five or more sessions in their last "
      "twenty minutes, pass 06 widens the window in which no fresh session starts to ten minutes and accepts the host's "
      "cap as its price.",
      reason="A longer hold was tried in pass 02 (held minutes paid less than free ones) and a wider window in pass 04's "
             "smokes (a player that refuses nine times loses the whole window). The release itself is what gave the "
             "second sessions their lens, the most productive mechanism of the pass. What changes is what a block is "
             "answered with (P05-11, P05-12), not how many blocks there are.",
      short="(op) Another release rule: more blocks before a release, or no fresh session in the last twelve minutes.")

entry("P05-17", 3,
      "(operator) P04-18's conditional is half met: second builds were banked in three trials, and one causal trial "
      "again ended above 44 ms locally (44.62) while the other reached 43.33 through a name of the task's language.",
      ["passes/pass-04/fable/PROPOSALS.json, P04-18; section 1 of ANALYSIS.md"],
      "A cold-start session at the half-way mark, with a lane of its own for a second design.",
      "rejected",
      "With the language swept routine by routine, both causal trials of pass 05 end at or below 43.5 ms locally. If both "
      "hold every ONCE and NEVER name measured in their largest routines and still end between 43.3 and 45 ms, the "
      "remaining distance to the best (about 39.6 ms at this arm's ratio) is a construction, and the cold session is "
      "what pass 06 builds.",
      reason="The record points to a cheaper lever for the same gap: 2.68 ms came from two lines that one trial found at "
             "minute 97.5 and the other never placed. A second design from scratch costs this player 30 to 50 minutes to "
             "bring to the first one's level (every trial's own timeline), and no construction of 15 lines or more of "
             "its own won after minute 64 in any trial.",
      short="(op) A cold-start session with a lane of its own for a second design (P04-18's conditional).")

entry("P05-18", 3,
      "The rank banked two files on drift: a gain against the banked file's older sweeps that the banked file's sweep "
      "of the same minute did not show.",
      [f"{T4}/kernel-masked-attention/t2: journal e158 (+0.13 against a band of 0.08; the banked file beside it 21.72 against 21.67 to 21.71); kernel-causal-attention/t1: e75 (44.36 and 44.95; the repeat 45.05)"],
      "Require that a gain also stands against the banked file's sweep taken in the same action.",
      "rejected",
      "No banked file of pass 05 is graded invalid, and the raises of under twice their band are under a quarter of all "
      "raises in every trial.",
      reason="A file banked on drift is as fast as the one it replaces, so the grade does not move; the validity of every "
             "banked file is still checked at a second seed and on the panel. Changing the rule that decides what is "
             "graded, for no gain in the grade, is a risk without a return.",
      short="A stricter rank: a gain must also stand against the banked file's sweep of the same minute.")

entry("P05-19", 3,
      "Hook refusals with no cause in the player's intent: a `sed` back-reference read as naming `.assay` (two or three "
      "a trial), and a shell read of the tool's source, which the brief allows through the Read tool (one player "
      "concluded 'I did not read the loss definition').",
      ["readers/masked-t1-C.md, masked-t2-A.md, causal-t1-A.md (refusals by trial); .assay/activity.jsonl of each trial"],
      "Narrow ASSAY's PreToolUse path rule, and the pack's deny pattern for the tool's name.",
      "rejected",
      "With the brief saying that the runtime's files are read with the Read tool, no pass-05 player reports that it "
      "could not read the tool's source; hook refusals stay under ten a trial and seconds each.",
      reason="The refusals cost seconds, and the rule they come from is what keeps the count of ungated actions at zero, "
             "which the gate of every pass checks. The brief gains the sentence (P05-13); the hook is not touched.",
      short="Narrow the hook's path rule and the deny pattern that refuses a shell read of the tool's source.")

entry("P05-20", 3,
      "An instrument that has to be bought on the player's initiative is not bought: `MEASURE cases=range` three times "
      "in four trials.",
      ["tools/p04.py; P04-14"],
      "Run the reading of the panel by groups inside the first banking of an own implementation, without the player "
      "asking.",
      "rejected",
      "See P05-10: both masked trials buy `PROFILE by=range` before minute 45 because the status and the gate name it "
      "as open. If one does not by minute 60, pass 06 runs it inside the first banking.",
      reason="What the status and the gate named as open was bought in pass 04 (the combinations, the second builds), "
             "unlike what only the brief described. The first banking of an own implementation comes at minute 4 to 9 "
             "with a file that changes within minutes, and the reading costs about a minute of clock there.",
      short="Run the panel by groups automatically at the first banking of an own implementation.")

entry("P05-21", 3,
      "The panel by groups gives a time per group, not per case.",
      ["readers/masked-t1-C.md ('give per-case panel times')"],
      "A timing script of the harness's own that times every panel case in one process.",
      "rejected",
      "The groups are enough to name a slow path: no reader of pass 05 finds a slow path that `PROFILE by=range` ran "
      "and did not show.",
      reason="The task's statement says to use the tool's sweep timing when comparing implementations, and a second way "
             "of timing inside the harness is a stand-in the manual warns about. The tool on four groups costs about "
             "half a minute and measures the way the grade does.",
      short="Per-case panel times from a timing script of the harness's own.")

entry("P05-22", 3,
      "The range panel's cases: two files that are 2% apart on the built-in sweep and 3% apart on the panel were graded "
      "20% apart.",
      [f"{T4}/kernel-masked-attention/t1/result.json (63.36 ms) and t2/result.json (52.64 ms); tools/panel.py (6.32 and 6.13 ms); section 1 of ANALYSIS.md"],
      "None.",
      "no_change",
      "The pass-05 masked files' ratios of graded to local time are again spread over more than 10% (pass 04: 2.43 and "
      "2.86), and the panel's total again does not order them.",
      reason="What I checked: each panel case against the statement's range and the built-in list (every case is inside "
             "the range and outside the list); the two files on the panel, on the built-in sweep by length groups, and "
             "path by path (readers masked-t1-A, masked-t2-A); and the two hypotheses the records allow (section 1). No "
             "public case separates the two files. Adding cases until one does would be fitting the panel to a grade "
             "whose cases I cannot see and must not infer.",
      short="The range panel's cases stay as they are: no public case separates the two masked files that the grade "
            "separates by 20%.")

# ---------------------------------------------------------------- level 4
entry("P05-23", 4,
      "The player's layer had no reading for where in the range its file is slow, and its notes took an argument as a "
      "fact: 'no true fact to assume' and 'The forward is the largest single part at 44%' stood under Verified, the "
      "first with no event, and were inherited by later sessions.",
      [f"{T4}/kernel-causal-attention/t2/app-runs/assay-trial/run/.assay/NOTES.md (line 29, and the Verified line on the hint)", "readers/causal-t2-C.md"],
      "New readings in the observation: `range.low`, `range.high`, `range.lines` (P05-10), and the floor and the price "
      "in the status (P05-06). The notes rule: the ACCOUNT starts from the floor; nothing goes under Verified without "
      "an event id, and 'does not apply' is not a measurement; what earlier sessions concluded is Assumed wherever in "
      "the notes it stands.",
      "implemented",
      "In pass 05 at least three notes files hold an ACCOUNT whose first line is the floor with its event, and no notes "
      "file holds a 'does not apply' or 'no gain possible' line under Verified without an event (pass 04: two trials).",
      changes=[PACK + "prompt/BRIEF.md (the readings table, the rules, 'A later session')", PACK + "world/kernel_world.py (observe: `range`)"],
      short="The player's layer gets the reading of the range by groups, and a notes rule: the account starts from the "
            "floor, nothing is Verified without an event, 'does not apply' is not a measurement.")

entry("P05-24", 4,
      "The Plan is a log in three of four notes files (30, 10, 55 and 31 lines, most of them citing an event), and its "
      "stale lines travel ('still not measured' for items measured two sessions earlier). P04-23's prediction is "
      "refuted and P04-24's conditional met.",
      ["tools/p04.py (Plan lines); readers/masked-t1-D.md, masked-t2-C.md"],
      "A notes contract in code (refuse or flag Plan lines that cite an event, cap the notes), or a Plan kept by the "
      "harness.",
      "rejected",
      "The notes of pass 05 are again 20 to 30 thousand characters with a Plan that is a log in most trials, and the "
      "sessions that find something are again the ones that start from a lens and the status.",
      reason="Two passes of wording did not make the Plan a list, and the one session that found the 2.68 ms had not read "
             "the notes. The lever is what a session reads first, which is the lens, `kmenu` and the open items; the "
             "items a count can keep are now kept by code (P05-04, P05-07).",
      short="A notes contract in code, or a Plan kept by the harness.")

entry("P05-25", 4,
      "The declared states and the probe readings.",
      ["tools/p04.py: STATE_CAP 0 times in four trials; probes after minute 30 predicted on `v1` to `v4`: 3 of 3, 1 of 1, 5 of 5 and 2 of 2"],
      "None.",
      "no_change",
      "No pass-05 trial reaches the cap of declared states, and every probe again carries a number.",
      reason="What I checked: the seven declared states and the fixed probe readings of pass 04 did what they were built "
             "for in all four trials (P04-12, P04-15 confirmed). The zero-centred predictions on sweeps remain (70 to "
             "91% after minute 40); they skipped no measurement in pass 04, and P04-03 says why no rule is made of it.",
      short="The seven declared states and the fixed probe readings stay as they are.")

# ---------------------------------------------------------------- level 5
entry("P05-26", 5,
      "The supply of constructions. No candidate that differed by 15 lines or more from every earlier file won after "
      "minute 55, 11, 52 or 64 in the four trials; every late construction of the model's own lost, by up to 34 ms; 'a "
      "different decomposition of the long-length kernels' was named and never started; 'too large for the time left' "
      "in 28 turn-end texts of one trial with the measured price of a build (half a minute) printed in every block.",
      ["tools/acct.py and runs.tsv of each trial; readers/causal-t1-B.md, causal-t2-C.md (fused backward -34.4, -33.2, -15.2), masked-t1-C.md, masked-t2-C.md"],
      "None at this level.",
      "out_of_scope",
      "In pass 05 no candidate of 15 changed lines or more raises the best after minute 70 in at least three trials, and "
      "the raises of the second hour are again removals, placements of a name, and second builds.",
      reason="Level 5. The harness makes the small work complete and its measurement unconditional; it does not supply a "
             "design, and rule 1 forbids it to.",
      short="None: the supply of constructions is the model's.")

entry("P05-27", 5,
      "The model's picture of the cost. It predicted -1 for -26.8 and 0 for +2.68; it judged a name of the language for "
      "69 minutes without opening its docstring, and its argument against it was wrong; it placed the same name, in the "
      "other trial, on two values where it could not pay; it removed seven things the compiler already removes.",
      ["readers/causal-t2-C.md, causal-t2-B.md, causal-t1-B.md, masked-t1-C.md"],
      "None at this level.",
      "out_of_scope",
      "In pass 05 the player's signed predictions of gain again hold less than half the time, and at least one raise per "
      "task is again a candidate whose gain it predicted at zero or below. Where a name is placed inside a routine is "
      "again uneven between the two trials of a task: at least one name is swept in the same routine of both and wins in "
      "one only.",
      reason="Level 5. What the harness does about it: no text lets the model's expectation or argument decide what is "
             "measured (P05-01, P05-04, P05-11), and the placements are enumerated by code.",
      short="None: the model's picture of what a change costs or gains, and where in a routine it places a name, are its "
            "own.")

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
if "@@COUNTS@@" in text:
    text = text.replace("@@COUNTS@@", f"{len(ledger)} entries: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) + ".")
analysis.write_text(text)
print(len(ledger), "entries:", counts)
