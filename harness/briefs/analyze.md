# Your task now: diagnose pass {{PASS}} of the `{{ARM}}` arm through the HRA, and build pass {{NEXT}}

Pass {{PASS}} has been run and graded. Your job has three parts:

1. find where your player's reasoning broke, using the hierarchical reasoning abstraction;
2. propose the changes each level needs;
3. build and test every proposal, so that pass {{NEXT}} is ready to run.

## Read

- **The benchmark.** Each task's `instruction.md`, `task.toml`, starter code and runtime tools under
  `{{PUBLIC}}/tasks/`: what your player had to solve.
- **The method.** Both papers in `{{POD_ROOT}}/papers/`. The RSI paper shows how every loss of a Haiku 5.5 player was
  read through the layers and turned into a change at the layer it pointed to. Work the same way.
- **The harness that ran.** `{{ARMDIR}}/passes/pass-{{PASS}}/pack/` with its `PACK.md`, the ledger that built
  it (`passes/pass-{{PASS}}/fable/PROPOSALS.json`), and the commits on your ASSAY branch since `v1.5.1`.
- **The results.** `{{ARMDIR}}/passes/pass-{{PASS}}/trials/RESULTS.md`, then every trial under
  `trials/<task>/t<k>/`. Each trial holds:
  - `result.json`: the graded time (`raw`), % of best, reward, validity and the audit flags. It is the whole
    grading signal: the grader's logs and per-case outputs are not on any path you can read;
  - `app-runs/`: the ASSAY run record (journal `.assay/events.jsonl`, receipts, notes, addressable states);
  - `claude-projects/` or `codex-sessions/`: full transcripts, the player's reasoning in its own words;
  - `agent.stdout`, `agent.stderr` and `ps.tsv`;
  - `submission/`.
- **The controls.** `{{ARMDIR}}/controls/RESULTS.md` and its trials: the same player with no harness.
- **The history.** Every earlier `passes/pass-*/fable/ANALYSIS.md` and `PROPOSALS.json`. Check whether each
  earlier prediction held, and say so.

Use subagents to read the records in parallel if they are large. Ask each one for evidence (the trial, the
file, the line, the receipt or the journal event), not only for conclusions.

## Diagnose: where did the reasoning break?

For every trial, follow the player's reasoning through its transcript and its journal, and find the points
where it broke. Examples of a break:

- a belief about the kernel or the measurement that was wrong and held for many actions;
- a prediction that missed and was not followed by a change of belief;
- a measurement that measured the wrong thing;
- a hypothesis that was never tested, or a test that could not tell the hypotheses apart;
- time burned on compile failures or on work that could not raise the score;
- a stop before the clock, when the record shows the remaining time could have bought a better score;
- a broken or worse submission at the deadline;
- a violation of the task's rules.

For each break, name the level whose change would have kept the reasoning from breaking:

1. the constitution: how to learn any world;
2. the modules: reasoning in code over the record;
3. the registry and the adapter: this world's binding;
4. the addressable states: the player's own model of this world;
5. the model: out of scope for changes.

Then find the breaks that repeat across trials and tasks. Compare the ASSAY trials with the control trials:
where the harness helped the reasoning, where it cost time, and where it made no difference. When a break
belongs to level 5 and the harness cannot fix it, say so plainly.

## Propose and build

Propose the change each level needs, at every level from 1 to 4. A level whose record shows nothing to change
gets a `no_change` entry that says what you checked. Record every suggestion you considered in the ledger,
`{{ARMDIR}}/passes/pass-{{NEXT}}/fable/PROPOSALS.json`, including the ones you reject.

Build pass {{NEXT}}: `{{ARMDIR}}/passes/pass-{{NEXT}}/pack/`, starting from a copy of pass {{PASS}}'s pack. Implement
every proposal you accept. Pack changes go in the new pack. ASSAY changes are commits on branch
`rsi-frontier/{{ARM}}/pass-{{NEXT}}`, which you are already on.

Test every implemented proposal: run smoke tests until each change has been exercised, and write in its
ledger entry what the test showed. The rules still hold: no solutions, constants or code from any trial go
into the harness. Update `PACK.md`.

## Write

Write `{{ARMDIR}}/passes/pass-{{NEXT}}/fable/ANALYSIS.md` with these parts:

1. **Results.** The table for pass {{PASS}} and for the controls. Label every row with its model, effort and
   date.
2. **Earlier predictions.** Each prediction from the previous ledger, and whether pass {{PASS}} confirmed or
   refuted it.
3. **Per trial.** Where the reasoning broke in each trial, with evidence, and what it cost in score.
4. **Breaks by level.** For each level from 1 to 5: the breaks you assign to it, their evidence, and how often
   they repeat.
5. **Proposals.** A table of every ledger entry: id, level, status, the change, and its prediction.
6. **Limits.** What the harness cannot fix (level 5), and what one pass of 2 trials per task cannot prove.
