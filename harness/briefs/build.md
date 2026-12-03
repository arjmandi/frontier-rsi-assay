# Your task now: build pass 00 for the `{{ARM}}` arm

Build the ASSAY world pack that your arm's player, `{{MODEL}}` on `{{HOST}}` at effort `{{EFFORT}}`, will run
on this experiment's FrontierRSI tasks. Before you design anything:

- read each task's `instruction.md` and `task.toml`, its starter code and its runtime tools: this is the
  benchmark your player must solve;
- read both papers in `{{POD_ROOT}}/papers/`, and the ASSAY files listed above.

Design the pack through the HRA. For each of the layers 1 to 4, decide what that layer must carry so that
the player can reason its way through an open-ended, time-budgeted kernel optimization task: what it needs
to know, to measure, to predict and to keep. For layer 5, write down what you expect the model to struggle
with. Record each of these decisions in the ledger, `{{ARMDIR}}/passes/pass-00/fable/PROPOSALS.json`: one entry
per decision, with its level, what the layer must carry (`where_reasoning_broke`), your evidence from the
task files and the papers, and the change that implements it.

Deliver these in `{{ARMDIR}}/passes/pass-00/pack/`:

1. **`launch.sh`**: the contract above, working for every task in `{{PUBLIC}}/TASKS`.
2. **One world per task**, or one world shared by tasks that have the same shape. Each world has:
   - an adapter, the only way the player touches the world;
   - a registry with the actions, their typed parameters, the budget and the goal;
   - the player prompt.

   Use ASSAY's own way of building worlds: `skills/connect/SKILL.md`, `ONBOARDING.md`, the archetypes and the
   recipes. Decide what counts as a paid, predicted action and what is free. Decide what the goal and the end
   condition are for a task that has no target and ends at the clock. Decide how the player keeps a valid
   best submission at every moment.
3. **Harness changes at layer 1 (constitution) or layer 2 (modules)**, if this kind of world needs them,
   committed on branch `rsi-frontier/{{ARM}}/pass-00` of `{{ARMDIR}}/assay`. Keep them general: they must
   make sense for open-ended, time-budgeted optimization tasks, not only for these tasks.
4. **`PACK.md`**, as the rules describe, organized by layer.
5. **The ledger**, `fable/PROPOSALS.json`, as the rules describe, covering levels 1 to 5.

Then prove the pack works end to end. Run at least one smoke test of 20 to 25 minutes on one task (one run of a task's tool can take 10 minutes). Read
its record and its `smoke.json`, and confirm all of these:

- the player started under ASSAY with the right model and effort;
- it made predicted, graded actions, and the journal shows them;
- the session runner behaved as it ships;
- a valid submission was in `/app/submission` when the time ran out.

Fix what the smoke test shows and test again. Stop when a smoke test is clean. Do not optimize any kernel
yourself.

Finish with `{{ARMDIR}}/passes/pass-00/fable/BUILD-REPORT.md`, under one page:

- what you built, layer by layer;
- the smoke results;
- the known gaps;
- your guess at what will limit the player first, labelled as a guess.
