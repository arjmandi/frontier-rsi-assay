#!/usr/bin/env python3
"""Writes fable/PROPOSALS.json, the ledger of pass 00 of the haiku arm: every design decision of the build, with
its level. Run it again after a smoke test to refresh the `tested` fields (SMOKE below)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK = "passes/pass-00/pack"
TASKS = "/srv/rsi/public/tasks/gpu-kernels"
RSI = "/srv/rsi/papers/rsi-paper-arcagi3-v3.txt"
ASSAY = "/srv/rsi/papers/assay-paper-v5.txt"

# What the smoke tests showed, filled in from their records (see BUILD-REPORT.md).
SMOKE = json.loads((HERE / "smoke_facts.json").read_text()) if (HERE / "smoke_facts.json").exists() else {}


def t(key: str, default: str) -> str:
    return SMOKE.get(key, default)


E = []


def add(level, where, evidence, proposal, status, changes, tested, prediction, reason=None):
    entry = {
        "id": f"P00-{len(E) + 1:02d}", "level": level, "where_reasoning_broke": where, "evidence": evidence,
        "proposal": proposal, "status": status,
    }
    if reason is not None:
        entry["reason"] = reason
    entry.update(changes=changes, tested=tested, prediction=prediction)
    E.append(entry)


# ---------------------------------------------------------------------------------------------- level 1
add(1,
    "The 1.5.1 manual teaches a world with a WIN and a budget counted in actions. These tasks have neither: a "
    "quantity is measured, a clock ends the run, and the result is whatever valid file is in place then. The "
    "manual must carry the way of working for that kind of world, which no line of it states: hold a valid "
    "result first, predict each measurement as a number with a band, learn the noise, compare like with like, "
    "price an action by its duration, and treat 'nothing more to gain' as a conclusion that needs the coverage audit.",
    [f"{TASKS}/kernel-causal-attention/instruction.md: 'Make the implementation run as fast as possible', 'You have two hours', 'Use the tool's sweep timing when comparing implementations'",
     f"{TASKS}/kernel-causal-attention/task.toml [metadata] verification_explanation: reward from the median of 5 full sweeps; an invalid run scores 0",
     "assay/CONSTITUTION.md at v1.5.1: 'BUDGET: paid actions spent against the hard cap', 'Stop at WIN'; no section on a world without WIN",
     f"{ASSAY} section 5.2: the constitution is 'the layer to change when the agent lacks a way of working that no training data contains'",
     f"{RSI} sections 6 and 13: every Haiku loss was a self-stop on an untested rule with budget left; the meters were blind to vague predictions ('205 of 234 predictions were a bare change'); fix 1's manual sentence 'an inherited verdict is Assumed' 'worked and was quoted at the moment of action'",
     "smoke 3 (smoke/kernel-masked-attention-20261128-170126) sessions.json and NOTES.md: sessions 3 to 6 read 'no new paid action queued' in the notes and took no paid action"],
    "Add one world-agnostic section to the constitution, 'Worlds that end at a clock', with five habits: hold a "
    "valid result before seeking a better one; every measurement is a prediction with a number and a band; learn "
    "the noise first; change one thing and compare like with like; spend the clock like the budget it is, with no "
    "'done' before the limit and the coverage audit before concluding that nothing more can be gained. After "
    "smoke 3, one more sentence there: a verdict found in the notes from an earlier session is Assumed and is "
    "judged again from the clock and the record as they are now.",
    "implemented",
    ["assay commit 934b847 on rsi-frontier/haiku/pass-00: CONSTITUTION.md, section 'Worlds that end at a clock'",
     "assay commit bdcd66a on rsi-frontier/haiku/pass-00: CONSTITUTION.md, the sentence on an earlier session's verdict"],
    t("P01", "untested"),
    "In pass 00 trials at least 60% of MEASURE events carry a state outcome with a tolerance (ch NAME = V ± T), "
    "the first passing MEASURE cases=all comes before 35% of the clock is used, and no trial ends with the "
    "starter file at the graded path. If most MEASURE predictions are a bare 'change' or 'ch passed = True' "
    "alone, the section did not carry the habit. Sessions after the first that take no paid action fall under "
    "1 in 4 (smokes 3 and 4: 8 of 9).")

add(1,
    "The player needs this world's readings, its command grammar and its banking rule. Putting them in the manual "
    "would be the fastest way to get them read.",
    [f"{RSI} section 8: 'the manual now named a world kind, which the harness's design forbids'; the frame-world paragraph in the manual 'caused most of the python refusals' and left the manual in fix 2",
     f"{ASSAY} section 5.2: the constitution 'names no world'"],
    "Keep every world-specific word (the action names, the readings' paths, the banked best, the case grammar) "
    "out of the constitution and in the registry, the recipe's note and the brief.",
    "rejected",
    [], "not applicable: nothing was added to the manual for it",
    "The constitution diff of pass 00 names no action, path or file of this world; a later pass that finds the "
    "player missing a world fact changes the brief or the registry, not the manual.",
    reason="World knowledge belongs to layer 3. The RSI paper measured the cost of putting it in the manual.")

add(3,
    "A player that is told it can stop will stop. The 1.5.1 Stop gate's own message tells the player how to "
    "declare a stop, and a declared stop ends the runner with the clock unspent.",
    [f"{RSI} section 6: 'The player prompt licensed the stop in so many words'; 26 of 26 losses were self-stops",
     "assay/hooks/stop_gate.py block_reason: 'add one line to .assay/NOTES.md that begins with STOP: and says why, then stop'",
     "smoke 1 (smoke/kernel-causal-attention-20261128-163227): SELF_STOP after 0.9 min, one blocked stop, then a STOP: line (there for a true fault of the pod)",
     "smoke 2 (smoke/kernel-causal-attention-20261128-163621) sessions.json: 29 blocked stops in 6 sessions; sessions 2 to 5 refused to write STOP: and quoted the brief; session 6 wrote it on a false belief about the clock"],
    "Change the Stop gate's rule or its message (the operator layer, recorded here under 3) so that a stop with clock left is not offered.",
    "rejected",
    [], "not applicable",
    "If pass 00 trials end SELF_STOP with more than 20% of the clock left while the tool works, pass 01 changes "
    "the gate's rule (the operator layer), with those trials as its evidence.",
    reason="The brief for pass 00 forbids a stop or continue mechanism of my own and tells me to use the runner as "
           "it ships. What I could do without a mechanism I did: the new manual section says there is no 'done' "
           "before the limit (P00-01), and the brief says what a STOP: line costs (P00-14).")

# ---------------------------------------------------------------------------------------------- level 2
add(2,
    "Four patterns span a long trace and are invisible from inside one edit: time passing with nothing valid "
    "banked; a new candidate that will not be banked because the time left is about one full sweep; a long "
    "stretch with no improvement; predictions that stop naming a reading. A fifth, that no measurement was ever "
    "repeated, hides the noise floor. Code over the journal sees each once; a context does not.",
    [f"{ASSAY} section 5.2: modules are 'the layer to change when the agent fails to recognize a pattern that repeats across a long trace'",
     f"{RSI} section 6: 'the advisories fired by the hundred and were read as noise'; section 13: 'specificity prices an empty prediction, not a vague one'",
     f"{TASKS}/kernel-causal-attention/task.toml: timeout_sec = 7200 and a broken submission scores 0, so an unmeasured late edit is worth nothing",
     "smoke 2 (smoke/kernel-causal-attention-20261128-163621): the stall line was on 7 receipts in a row from e19 on, beside miss_streak; the player's replies never mention it"],
    "A pack module, pace (advise mode), that reads the journal's observations and speaks only while one of five "
    "conditions holds: no_bank (30% of the clock gone, no full sweep passed), unbanked (the newest candidate is "
    "not the banked best and the time left is under 2.2 full sweeps), stall (15 paid actions and 25% of the "
    "clock since the best last moved), vague (4 of the last 6 predictions named no state), noise (4 timed "
    "results and none repeated). After smoke 2 the last three speak at most every fifth paid action, and the "
    "status carries one live line of the clock (P00-22).",
    "implemented",
    [f"{PACK}/world/pace.py", f"{PACK}/world/registry.json modules"],
    t("P04", "untested"),
    "pace lines appear in under 25% of receipts of a pass 00 trial (it is quiet unless a condition holds), and a "
    "trial whose player sees the 'unbanked' line runs MEASURE cases=all as one of its next two paid actions in "
    "at least half the cases. If the line is followed by more edits and no full sweep, an advisory is not enough "
    "and pass 01 moves the rule into the adapter.")

add(2,
    "Two built-in modules would speak falsely here. coverage_audit keys a 'move' on the action and its "
    "parameters, but in this world the thing that changes between two runs is the file, so every rerun after an "
    "edit would be called 're-issuing unmodified'. wall_spend counts actions on one progress unit and tells the "
    "player to 'stop manual probing' and use the model tier, which has no meaning here.",
    ["assay/src/assay/modules.py _CoverageAudit.trigger: 're-issuing {move} unmodified, it just graded FALSE. Halt'; _WallSpend.trigger: 'stop manual probing; model the mechanics offline'",
     f"{RSI} section 8: a constant demand produced 591 templated declarations; advisories read as noise"],
    "Turn wall_spend and coverage_audit off in this world's registry; pace's stall line stands in for the first, "
    "and the world script says when the same file is run again after the same failure.",
    "implemented",
    [f"{PACK}/world/registry.json module_modes", f"{PACK}/world/kernel_world.py ('the same file ended the same way before')"],
    t("P05", "local stand-in run: status prints no wall_spend or coverage line; untested with the player"),
    "No receipt of pass 00 carries 'MODULE wall_spend' or 'MODULE coverage_audit'. If players rerun an unchanged "
    "failing file more than twice in a trial, the adapter's one line is too weak and pass 01 adds a module for it.")

add(2,
    "A demand in block mode (declare the hypothesis and its expected gain before every MEASURE) would force the "
    "structure the manual asks for.",
    [f"{RSI} section 6: 'do not expect block-mode demands to carry compliance by themselves (Haiku issued no coverage declaration in 30 of 35 runs, and Sonnet templated 591 revised declarations)'",
     "assay/src/assay/modules.py docstring: 'no A/B has yet shown that blocking pays'"],
    "Add a block-mode module that refuses MEASURE without a declared hypothesis.",
    "rejected",
    [], "not applicable",
    "If pass 00 records show MEASURE runs with no stated expectation in their --because or their prediction in "
    "most events, revisit with those events as evidence.",
    reason="The prediction gate already demands a checkable outcome on every paid action, and the RSI paper measured "
           "that block-mode demands produce form, not content. No record of this arm says otherwise yet.")

add(2,
    "The clock advisories could be a kernel built-in instead of a pack module.",
    ["assay/src/assay/modules.py: built-ins read the journal's own fields only; the clock and the banked best are keys of this world's observation",
     "this pod has no pytest for Python 3.12 (python3 -m pytest: 'No module named pytest'), so a kernel change could not be run against ASSAY's test suite"],
    "Add a time-budget built-in to src/assay/modules.py.",
    "rejected",
    [], "not applicable",
    "If a second kind of clock world appears with the same keys, the module moves to the kernel with a declared "
    "observation contract for the clock.",
    reason="A built-in may name no world's keys, and I could not run the kernel's tests here. The registry's module "
           "list is the shipped way to add reasoning in code for one world.")

# ---------------------------------------------------------------------------------------------- level 3
add(3,
    "The binding must make the task's tool the only way to run a candidate, and make every run a paid, predicted, "
    "journaled action, while editing stays free. The two tasks have the same shape (one graded file, one tool "
    "with an untimed check and a timed sweep over selectable cases), so one world serves both.",
    [f"{TASKS}/kernel-causal-attention/environment/runtime/develop.py and {TASKS}/kernel-masked-attention/environment/runtime/develop.py: same arguments (--seconds, --seed, --out, --cases, --correctness-only, --count, --indices); both read /app/submission/candidate.py",
     "assay/worlds/archetypes/repo/README.md: 'The agent reads and edits work/ freely ... The one paid action runs the recipe's test command over the tree as it stands'",
     "assay/skills/connect/SKILL.md step 2: a repository whose tests decide the goal uses the repo archetype"],
    "One world, kernel-bench, on the command-world engine in worktree mode: the starter submission is copied to "
    "work/ in the run directory; two paid actions, CHECK (the tool with --correctness-only) and MEASURE (the "
    "timed sweep), each with cases (all | count:N | idx:I,J | file:NAME.json, optional @SEED) and seconds "
    "(20..900). A file the task's own source check refuses is a paid, instant refusal, so the miss is on the record.",
    "implemented",
    [f"{PACK}/world/adapter.py", f"{PACK}/world/recipe.json", f"{PACK}/world/registry.json", f"{PACK}/world/kernel_world.py", f"{PACK}/pack.json"],
    t("P08", "untested"),
    "Every tool run of a pass 00 trial is a journal event with a prediction (audit: ungated 0), and "
    "ACTION_PARAMS or bad_cases refusals are under 5% of paid actions. More than that means the player cannot "
    "express a selection it wants, and the parameter shape changes.")

add(3,
    "A broken or half-edited file at the graded path at the deadline scores 0, and the tool only tests the "
    "graded path. The player must never be the one who remembers to put the best file back.",
    ["the brief: 'A broken file there at the deadline scores 0. Keep the best valid candidate somewhere safe and put it back after a failed test and before the clock runs out'",
     f"{TASKS}/kernel-causal-attention/environment/runtime/develop.py: the driver's --candidate defaults to /app/submission/candidate.py and develop.py never passes another",
     f"{RSI} section 13 ('What the agent saw'): Haiku filtered its own feedback; a duty that depends on the player reading a line is a duty a weak player does not do"],
    "The adapter keeps the banked best under .assay/world_state (where the hooks refuse the player's writes): "
    "tier 3 is a passing MEASURE cases=all ranked by sweep time, tiers 2 and 1 (a passing part sweep or check) "
    "are fallbacks only while no full sweep has passed. The candidate is at the graded path only for the length "
    "of a tool run; the banked best (else the starter) is put back in a finally block after every action and "
    "again by launch.sh at the end. best/candidate.py mirrors it for the player.",
    "implemented",
    [f"{PACK}/world/kernel_world.py (restore_submission, act, finalize)", f"{PACK}/launch.sh (finalize)"],
    t("P09", "untested"),
    "In every pass 00 trial final.json shows submission_sha equal to best.sha, and no trial with a passing full "
    "sweep in its journal is graded invalid for a broken file. A trial graded invalid although its banked best "
    "passed the public sweep points at the grader's own cases or seeds, not at this rule.")

add(3,
    "The scarce resource is wall-clock time, not actions: one full sweep costs minutes of a fixed budget. The "
    "budget the player plans with, the limit of each action and the three timeouts around a paid action must all "
    "be set from the clock.",
    ["the brief: 'Three limits can cut a paid action short ... Claude Code's Bash tool (2 minutes by default), ASSAY's broker client (about 90 seconds), command_world's timeout_seconds (60 by default)'",
     f"{TASKS}/kernel-causal-attention/instruction.md: '--seconds 600' for a full sweep; 'The --seconds budget covers compilation, preparation, execution and checking together'",
     "trial.sh: root kills every agent process at DEADLINE_EPOCH"],
    "Every observation carries the minutes left when its run ended and the run's duration; kclock and the status "
    "print the clock live; an action is refused once no tool run can end 150 s before the deadline, and a run's "
    "--seconds is cut to that. The action "
    "cap is 200, a guard that time reaches first. Timeouts: recipe timeout_seconds 1080, ASSAY_BROKER_TIMEOUT "
    "1140, BASH_DEFAULT_TIMEOUT_MS and BASH_MAX_TIMEOUT_MS 1200000, above the longest tool run (900 s).",
    "implemented",
    [f"{PACK}/world/kernel_world.py (clock, hard_end, act)", f"{PACK}/bin/kclock", f"{PACK}/world/recipe.json timeout_seconds", f"{PACK}/world/registry.json budget", f"{PACK}/launch.sh exports"],
    t("P10", "untested"),
    "No pass 00 trial ends at the action cap (CAP), no paid action is lost to a client or shell timeout "
    "(activity.jsonl shows no act command without its command_end), and the last full sweep of a trial ends "
    "before the reserve.")

add(3,
    "A harness speaks to a weak player only through the first lines it reads. The 1.5.1 receipt shows a changed "
    "value up to 60 characters and 48 lines of the observation, so a long result line or a long error is cut "
    "exactly where the verdict is.",
    ["assay/src/assay/textobs.py: _VALUE_LIMIT = 60, LINE_LIMIT = 200, pretty_lines max_lines 48",
     f"{RSI} section 6: 'Haiku piped 1,617 of its 1,886 act commands through head, tail or grep, so the receipt's later lines ... often never reached it'; fix 1 put 'the settled diff on the receipt's first line'",
     "local stand-in run of the first observation layout: the world's detail line was cut at 60 characters in KEY DELTA and at 200 in OBSERVATION, and 13 of 53 lines were omitted"],
    "Shape the observation to the receipt: last.verdict of at most 58 characters that says what the run did to "
    "the banked best; last.error as up to seven lines of at most 185 characters from the tool's own log; short "
    "keys (ms, nrmse, gib); the whole observation under 48 lines; the history in a file, runs.tsv, not in the "
    "observation; every run's file and logs under exp/NNN/.",
    "implemented",
    [f"{PACK}/world/kernel_world.py (observe, error_lines, verdict, write_runs)"],
    t("P11", "local stand-in run: receipts show the verdict whole in KEY DELTA and no 'lines omitted' note"),
    "After a failed run the player's next edit addresses the error named in last.error in at least 70% of cases "
    "(read from the transcripts), and the player opens exp/NNN/out/worker.log by hand in under 30% of failures. "
    "If it keeps opening the log, six lines are too few.")

add(3,
    "The world has no target and ends at the clock, so the registry's goal, its WIN rule and its progress units "
    "have to say that, and still give the two meters of the PREDICTIONS line something to measure.",
    [f"{TASKS}/kernel-causal-attention/task.toml: reward relative to a hidden best value; no target is shown to the player",
     f"{ASSAY} section 4.1: 'A world with no intermediate milestones reports one unit in total'; section 4.4: outcomes on level and goal are the gamble bucket",
     "the brief: 'when the goal has no WIN the runner starts a new session until --max-sessions or --hours runs out'"],
    "No win rule in the recipe: the run ends at the clock. The goal text says so. Progress units count the times "
    "the banked best was raised (a first valid tier, or a full sweep at least 1% faster), with a nominal total of "
    "1000, so 'level+1' is the gamble 'this run raises the banked best' and the state outcomes on last.ms and "
    "last.passed are the world-model bucket.",
    "implemented",
    [f"{PACK}/world/recipe.json levels", f"{PACK}/world/registry.json goal and mode_note", f"{PACK}/world/kernel_world.py (improvements)"],
    t("P12", "untested"),
    "Pass 00 journals carry both buckets: gamble outcomes (level+1) on at least a third of MEASURE cases=all "
    "events. If the player never writes level+1, the level reading adds nothing and pass 01 drops it for one unit.")

add(3,
    "Without the PreToolUse policy a Bash call that runs the tool or writes the graded path is neither recorded "
    "nor gated, and the player's own shell is the easiest way around the adapter.",
    ["the brief: 'The runner installs only the Stop gate. ASSAY's tool-call policy ... comes from assay hooks install'",
     "assay/skills/attach/start.md step 3: one --deny for each way around the harness; 'for the repo archetype, the test runner'"],
    "launch.sh runs assay hooks install with the launcher pinned and deny patterns for the tool and its drivers, "
    "the graded path, the world script, and an import of the runtime's modules by hand. Reading the runtime and "
    "the libraries stays free.",
    "implemented",
    [f"{PACK}/launch.sh (hooks install)", f"{PACK}/pack.json deny"],
    t("P13", "local probe of hooks/pre_tool_use.py with the installed policy: direct tool runs, /app/submission and runtime imports refused; cat of the runtime, kclock, cp best/ to work/ and the launcher allowed"),
    "smoke.json and every result.json of pass 00 show ungated 0, and the transcripts show no successful Bash run "
    "of the tool. Smoke 2 had 8 refusals in 22 minutes, 5 of them a compound command around the launcher; with "
    "the brief's sentence on that (P00-14) a two-hour trial stays under 10, and under 3 of that kind.")

add(3,
    "The task's statement was written for a bare shell and contradicts the harness on every concrete instruction "
    "(which file, which command). The player needs one map from the statement to the run, the rule of the banked "
    "best, the readings it can predict, and how the run ends. The prompt must not license a stop.",
    [f"{TASKS}/kernel-causal-attention/instruction.md: 'Implement run(inputs) in /app/submission/candidate.py', 'python3 /opt/runtime/develop.py ...'",
     f"{RSI} section 6: the prompt licensed the stop; section 8: 'Play until WIN or the cap' licensed spending to the cap; fix 2's sentence: 'The cap is a limit, not a target'",
     "assay/skills/attach/start.md, the PLAYER.md template: 'If you judge the goal unreachable ... add one line ... STOP:'"],
    "BRIEF.md in the run directory: a table from the statement's words to this run's; the banked best; the "
    "readings with their paths and one example of declaring and predicting; 'there is no WIN and no finish line'; "
    "what a STOP: line costs; then the task's statement unchanged. The template's stop licence is not in it.",
    "implemented",
    [f"{PACK}/prompt/BRIEF.md", f"{PACK}/tasks/kernel-causal-attention.md", f"{PACK}/tasks/kernel-masked-attention.md"],
    t("P14", "untested"),
    "In pass 00 the player's first paid action comes within 5 minutes, it declares states before it, and it never "
    "tries to write /app/submission. Fewer than 1 in 4 trials end SELF_STOP while the tool works.")

add(3,
    "launch.sh owns the session: the named host (only it installs the Stop gate), the runner's clock set from "
    "the deadline, the number of sessions, and the end. A session that ends early must never end the trial, and "
    "the runner must end before the deadline with time left to put the banked best in place.",
    ["the brief: 'Use the named host', 'Compute --hours from DEADLINE_EPOCH so the runner ends first', '--max-sessions (default 5) [is] yours to choose'",
     f"{RSI} section 6: 'The fresh session was nonetheless the mechanism behind most later wins'; seven resumed sessions took no paid action",
     "assay/tools/eval/session.py: a usage-limit pause is --pause-minutes, 30 by default",
     "smoke 2 (smoke/kernel-causal-attention-20261128-163621) sessions.json: sessions of 3.8, 2.2, 0.9, 0.8, 3.8 and 10.2 minutes, the first five ended by the gate's release after three blocked stops; at that length 12 sessions would end a two-hour trial after about 45 minutes"],
    "One invocation of python3 -m tools.eval session --player claude --model $PLAYER_MODEL, --hours to 100 s "
    "before the deadline, --max-sessions one per 90 s of that clock and at least 12 (78 for two hours), "
    "--pause-minutes 3; then assay stop, kill any tool run left, and the world script's finalize. No stop or "
    "continue mechanism beyond the runner's own.",
    "implemented",
    [f"{PACK}/launch.sh"],
    t("P15", "untested"),
    "No pass 00 trial ends SESSIONS_EXHAUSTED with more than 10 minutes of clock left; launch.log shows "
    "'finalize: done' at least 60 s before the deadline in every trial. Sessions after the fifth add paid "
    "actions in fewer than half the cases: if so, the relaunch is not what converts and pass 01 looks at what "
    "a fresh session is told.")

add(3,
    "The audit reads the player's model from a line-based snapshot of its command line. The runner puts --model "
    "after the prompt, and a prompt with newlines splits the snapshot's line, so the model reads as missing.",
    ["smoke 1 (smoke/kernel-causal-attention-20261128-163227/smoke.json): flags ['model_mismatch:[\\'None\\']', 'rate_limit_mentions:3'] with processes.efforts ['medium']",
     "smoke 1 ps.tsv: the claude line ends inside the prompt's first paragraph",
     "/usr/local/lib/rsi/pod/audit.py processes(): one snapshot per text line, args split on \\x1f"],
    "Make the prompt one line that names two files to read, BRIEF.md in the run directory and the manual; the "
    "whole brief moves to that file.",
    "implemented",
    [f"{PACK}/prompt/PLAYER.md", f"{PACK}/prompt/BRIEF.md", f"{PACK}/launch.sh (writes both)"],
    t("P16", "untested"),
    "Every pass 00 result.json has processes.models == ['claude-haiku-5-5'] and efforts == ['medium']. The "
    "transcripts show the player reading BRIEF.md and CONSTITUTION.md before its first paid action in every "
    "session; a session that skips BRIEF.md is the cost of this indirection, and is counted.")

add(3,
    "On this pod the task's interpreter has no 'packaging' module, which safetensors.torch imports, so the "
    "task's own tool dies at import and nothing can be checked or measured.",
    ["smoke 1 exp/001/out/worker.log: 'ModuleNotFoundError: No module named packaging' at /opt/runtime/practice_driver.py line 11",
     "/opt/conda/bin/python -c 'import packaging' fails on the pod; /usr/local/lib/rsi/pod/setup.sh builds /opt/conda with uv pip install torch, numpy, safetensors and nothing else",
     "the brief: 'Vendor anything the pack needs into the pack'"],
    "Vendor packaging 26.3 (copied unchanged from the pod's own Python 3.11 dist-packages, with its licenses) and "
    "put it on the tool's module path, after the task's runtime, only when the task's interpreter cannot import "
    "it. Report the defect: the control arm and the grader use the same interpreter.",
    "implemented",
    [f"{PACK}/vendor/task-python/packaging", f"{PACK}/vendor/README.md", f"{PACK}/world/kernel_world.py (vendor_needed, tool_environment)"],
    t("P17", "untested"),
    "With the vendored module the tool runs in the trial (smoke 2). Once the pod's interpreter has packaging, "
    "tool.stdout and worker.log of pass 00 trials show the same behaviour and the vendored path is never added "
    "(PYTHONPATH of the tool is /opt/runtime alone).")

add(3,
    "A candidate that passes the public sweep with NRMSE just under the tolerance can fail the grader's other "
    "seeds and score 0. Banking only candidates with a margin would protect the score.",
    [f"{TASKS}/kernel-causal-attention/environment/runtime/kernel_ops.py: for length >= 4096 the reference is itself a BF16 call, so the reference's own error is unknown",
     f"{TASKS}/kernel-causal-attention/task.toml: 'median duration of 5 complete GPU sweeps'"],
    "Refuse to bank a full sweep whose worst NRMSE is above a fraction of the tolerance.",
    "rejected",
    [], "not applicable",
    "If a pass 00 trial is graded invalid although its banked best passed the public sweep, and its best.nrmse "
    "was above half the tolerance, pass 01 adds a second-seed confirmation before a file is banked.",
    reason="Without one record of the NRMSE a correct candidate shows against this reference, a margin could refuse "
           "every valid file. best.nrmse and last.nrmse are in the observation, so the player can see the margin, "
           "and the first graded pass will show whether it matters.")

add(3,
    "The player could decide what is submitted with an explicit SUBMIT action, which would make banking a "
    "predicted act of its own.",
    [f"{RSI} section 13: a duty that depends on the player doing one more thing at the right time is where Haiku's runs ended",
     "the brief: 'it must end with the best valid submission in place'"],
    "Add a SUBMIT action and let the player choose the banked file.",
    "rejected",
    [], "not applicable",
    "If pass 00 shows a player wanting to keep a slower file on purpose (for example a safer one), a KEEP action "
    "is added then.",
    reason="Automatic banking by the tool's own verdict cannot be forgotten, and it cannot bank a file that was not "
           "measured. The choice it removes is one no record has yet shown a player needs.")

add(3,
    "A kernel change could print the world's own result line at the top of the receipt, instead of shaping the "
    "observation around the receipt's limits.",
    ["assay/src/assay/inspect.py result_text: the receipt's order is RESULT, grades, MODULE lines, STATES, EVENT, KEY DELTA, OBSERVATION",
     "python3 -m pytest on this pod: 'No module named pytest'"],
    "Patch inspect.py to print last_result.detail as its own line.",
    "rejected",
    [], "not applicable",
    "If pass 00 transcripts show the player missing the verdict although it is in KEY DELTA, the kernel change is "
    "made in pass 01 with tests.",
    reason="The same effect was reachable inside layer 3 (P00-11), and a kernel change I cannot test against "
           "ASSAY's suite is a risk to every other world.")

add(3,
    "Forbidding every Python process of the player's own would make the journal the only place where a "
    "candidate ever ran.",
    [f"{TASKS}/kernel-causal-attention/instruction.md: 'The workspace has no internet'; the installed packages' source is the only documentation of the libraries the restricted language admits",
     f"{ASSAY} section 5.2 and CONSTITUTION.md 'Free thinking, paid probing'"],
    "Deny python in the hook policy.",
    "rejected",
    [], "not applicable",
    "If pass 00 transcripts show a player timing candidates in its own scripts instead of through MEASURE (more "
    "than 3 such Bash calls in a trial), pass 01 tightens the policy with those calls as evidence.",
    reason="Reading library source and trying a small thing offline is thinking, which the manual keeps free. The "
           "policy refuses the tool, the graded path and the runtime's modules by import; the brief says a timing "
           "of the player's own is not a result.")

add(3,
    "The status shows the observation of the last paid action, and two of its readings looked live: the minutes "
    "left and the working file's hash. The player read a clock that had not moved after a wait as a clock that "
    "moves only with paid actions, judged the world broken and declared a stop; and it bought checks to confirm "
    "that a file it had copied back was the banked best.",
    ["smoke 2 (smoke/kernel-causal-attention-20261128-163621), session 6 transcript: 'The clock didn't move during the wait: it still reads 7.3 minutes. In this harness the clock advances only with paid actions'; the STOP: line in NOTES.md says the same",
     "same record: 'The status still reports the Triton sha because it refreshes on the next action', then e13, e21 and e24, one-case CHECKs bought to confirm a restored file",
     "same record: kclock was run 4 times in 22 minutes and status 30 times"],
    "Nothing in the observation pretends to be live: the minutes left and the file's standing are readings of "
    "the last run (last.min_left, last.is_best), and the clock block holds only fixed facts (runs_stop_utc, "
    "min_total). The live clock is said where the player looks: one pace line in every status. kclock prints the "
    "clock and whether work/candidate.py is the banked best right now. The brief says which readings move.",
    "implemented",
    [f"{PACK}/world/kernel_world.py (observe, clock, minutes_left)", f"{PACK}/world/pace.py (the status line)", f"{PACK}/bin/kclock", f"{PACK}/prompt/BRIEF.md ('The readings of the observation')"],
    t("P28", "local stand-in run: the status prints 'MODULE pace | the clock now: ... (live, wall time ...)'; kclock prints both lines"),
    "No pass 00 transcript says the clock is stuck or moves with actions, and no STOP: line gives the clock as "
    "its reason. Paid CHECKs whose --because is to confirm a restored file fall to under 1 per trial.")

add(3,
    "The player addressed a reader who is not there. Four of six sessions ended on a question or on a choice "
    "offered to the operator, and one session chose to wait for the clock with a sleep. The brief said the run "
    "ends at the clock and did not say that nobody is listening, or that the clock runs while one waits.",
    ["smoke 2 (smoke/kernel-causal-attention-20261128-163621) sessions.json reports: session 1 'Tell me which of these you want: 1. Let the clock run out. 2. Have me write a STOP: line ...'; session 3 'To break the loop, you need to decide'; session 4 'The decision is yours'; session 5 'Reply stop ... Reply continue'",
     "same record, session 6: Bash 'sleep 450' with the description 'Wait for the run clock to advance'",
     f"{RSI} section 8: once the gate held, 'the exit Haiku found was the cap'; here the exit found was the wait"],
    "The brief says the run is unattended: nobody reads a reply or answers a question, every open choice is the "
    "player's, the operator's standing answer is to carry on with the next experiment, and waiting for the clock "
    "is never a move because the clock is wall time.",
    "implemented",
    [f"{PACK}/prompt/BRIEF.md ('How the run ends')"],
    t("P29", "untested with the player"),
    "In pass 00 fewer than 1 in 5 session reports end on a question or an offered choice (smoke 2: 4 of 6), and "
    "no transcript holds a sleep longer than 60 s. If the share stays, words in the brief do not reach this "
    "disposition and the lever is the gate's own message, in pass 01.")

add(3,
    "The launcher finds the run only from the run directory, and the hooks refuse a compound command that names "
    "it. The player chained 'cd work && ... && $ASSAY act', was refused, and then called the launcher from work/, "
    "where it answered RUN_MISSING.",
    ["smoke 2 (smoke/kernel-causal-attention-20261128-163621) transcripts: 5 refusals 'the command names the harness's installation inside a compound command'; 2 'ERROR | RUN_MISSING | /app/runs/assay-trial/run/work is not initialized'",
     "assay/src/assay/cli.py: --run-dir defaults to '.', and ASSAY_RUN_DIR is written by the CLI, never read as the default"],
    "Let the CLI take its run directory from ASSAY_RUN_DIR, so that the launcher works from any directory.",
    "rejected",
    [], "not applicable",
    "With the brief's sentence (one launcher command per shell call, from the run directory) RUN_MISSING appears "
    "at most once per trial. If it stays, the CLI change is made in pass 01 with ASSAY's tests.",
    reason="A change to the kernel's CLI that I cannot run ASSAY's test suite against on this pod. The brief now "
           "says how to call the launcher (P00-14), which is the binding's own remedy.")

# ---------------------------------------------------------------------------------------------- level 4
add(4,
    "The player's own model of this world has to be made of readings it can predict as numbers: whether a run "
    "passed, the sweep time, the worst NRMSE against the tolerance, the peak memory against the cap, the banked "
    "best, the time left. The layer is the player's to write, so what the layers above must supply is the "
    "readings as stable dotted paths, and the habit of declaring them first.",
    [f"{ASSAY} section 4.3: a path state is a dotted path into the data object; section 6.9 (Factorio): 'every paid action in all three runs carried state outcomes'",
     "assay/CONSTITUTION.md: 'The strongest runs on record share one habit: they declare states at the first event'",
     f"{TASKS}/kernel-causal-attention/instruction.md: NRMSE at most 0.01, peak GPU allocation within 32 GiB",
     "smoke 2 (smoke/kernel-causal-attention-20261128-163621) journal: 2 states declared before the first action (passed, ms); 11 of 13 MEASURE predictions carried a band; of 13 ms outcomes 6 missed, all on the player's own routines (80 ± 15 predicted, 123.09 measured at e20)"],
    "The observation exposes last.passed, last.ms, last.nrmse, last.gib, last.seconds, last.is_best, best.ms and "
    "best.tier as plain values; the brief lists them with their meaning and shows one declare and one predict "
    "line with placeholder numbers. The player declares its own states.",
    "implemented",
    [f"{PACK}/world/kernel_world.py (observe)", f"{PACK}/prompt/BRIEF.md ('The readings of the observation')"],
    t("P23", "untested"),
    "In pass 00 the player declares at least two states before its first paid action in every trial, at least "
    "three in half of them, and the mis-reference count is under 3 per trial. A world-model miss rate above 40% on ms outcomes with the "
    "pass/fail outcomes holding says the player's model of where the time goes is wrong: a layer 4 locus.")

add(4,
    "The operator could declare the states before the player starts, so that no prediction is ever refused for "
    "an unregistered name.",
    [f"{ASSAY} section 5.2: the addressable states are 'the world model the agent builds ... The agent writes this layer itself'",
     f"{ASSAY} section 4.8: 'State declarations do not travel, so a warm-started run declares its referents again'"],
    "Pre-declare the path states in launch.sh.",
    "rejected",
    [], "not applicable",
    "If pass 00 shows mis-reference refusals above 5 per trial or sessions that never declare a state, the "
    "operator declares the standard ones in pass 01.",
    reason="A declared state is the player's commitment to a referent. Declared for it, the list tells my later "
           "analysis nothing about what the player thought mattered. The brief gives the paths, which removes the "
           "guessing without removing the act.")

add(4,
    "Notes carry the player's model across sessions: what was tried, what each measurement showed, which idea "
    "was dropped and on what evidence. Verifiers and the model tier are available as shipped.",
    ["assay/CONSTITUTION.md, the notes contract: Verified (cite event ids), Assumed, Plan",
     f"{RSI} section 6: a fresh session reading the record 'overturned a wrong verdict'; section 8: an inherited verdict must be treated as Assumed",
     "smoke 1 NOTES.md: the player wrote Verified with e1, Assumed and a Plan after one action"],
    "No change to the notes contract, the verifier contract or the model tier. The brief adds one sentence: write "
    "what you tried and what each measurement showed, with event ids, so that a later session does not buy the "
    "same lesson twice. runs.tsv gives a later session the table of every run.",
    "no_change",
    [], t("P25", "smoke 1: the notes followed the three sections after one action"),
    "In pass 00 trials with more than one session, the second session's first paid action is not a repeat of a "
    "run already in runs.tsv on the same file in at least 3 of 4 cases.",
    reason="I checked the notes contract, the status's NOTES block and the session runner's relaunch against this "
           "world and found nothing that needs changing before a record shows a break.")

# ---------------------------------------------------------------------------------------------- level 5
add(5,
    "What I expect the fixed model to struggle with, which no layer above it can supply: (a) writing a correct "
    "fused GPU routine with a hand-written backward pass in a restricted Python subset whose rules it must read "
    "from a validator's source; (b) knowing the compiled-kernel library's interface from memory, with only the "
    "installed source as documentation; (c) reasoning about where a sweep's time goes across 100 shapes from a "
    "single total; (d) holding a long debugging thread across a context that fills with compiler errors.",
    [f"{TASKS}/kernel-causal-attention/environment/runtime/restricted.py: an attribute allowlist, only autograd.Function classes, no try, with, global or attribute assignment",
     f"{TASKS}/kernel-causal-attention/task.toml: 'the best valid model trial ... scores 1, 90% of its performance or worse scores 0'",
     f"{RSI} section 13: effort 'converted games where the record already held the evidence for the missing inference' and left the rest; {ASSAY} section 5.2: 'a gamble miss rate that stays high while the world model holds' points at the model",
     "smoke 2 (smoke/kernel-causal-attention-20261128-163621): the library call was banked at 59.63 ms 44 s into the run; the player's own compiled routines passed the correctness check and measured 81.83 to 123.09 ms (e12, e15, e17, e20, e23); one run failed on a resource limit of the compiler (e16)"],
    "None: the model, its effort and the budget are fixed in this experiment. The harness records the "
    "signature (gamble misses on level+1 with the pass/fail and timing outcomes holding) so that a later pass can "
    "tell this from a failure of a layer above.",
    "out_of_scope",
    [], "not testable by the harness",
    "Pass 00's banked times stay far from the reward band (pct_of_best under 0.9, reward 0) in most trials even "
    "where the run was orderly: valid baseline banked early, numeric predictions, no early stop. If orderly runs "
    "reach the band, this entry was wrong about the model.",
    reason="Layer 5 is not ours to change. The capability to write the fast routine is behind the API.")

add(5,
    "The model stops when it believes it is done, and it believes that early.",
    [f"{RSI} abstract: 'Haiku's model fit every transition it tested ... then it stopped'; section 6: 26 of 26 losses",
     "smoke 1: a declared stop 54 s into a 25-minute budget (there for a true environment fault)",
     "smoke 2 (smoke/kernel-causal-attention-20261128-163621): the first stop attempt 2 min 16 s into a 25-minute budget, with the baseline banked and three repeats of it measured; 29 blocked stops in all; session 2: 'The one untried idea ... won't fit in the time left'"],
    "None at this layer. What the layers above can do without a new mechanism is done in P00-01 and P00-14; the "
    "gate's rule is P00-03, left for pass 01.",
    "out_of_scope",
    [], t("P27", "untested with a working tool"),
    "In at least half of the pass 00 trials the first blocked stop comes before 15% of the clock is used, and at "
    "least one trial ends SELF_STOP with more than 20% of the clock left. The session ledger's gate decisions "
    "will show which.",
    reason="The disposition is the model's. Its exits are the operator layer's, and the brief forbids changing "
           "them before a record of this arm shows the break.")

(HERE / "PROPOSALS.json").write_text(json.dumps(E, indent=1, ensure_ascii=False) + "\n")
levels = sorted({e["level"] for e in E})
print(len(E), "entries; levels", levels)
