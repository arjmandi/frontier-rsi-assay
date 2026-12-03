# rsi-frontier

This folder runs recursive self-improvement (RSI) loops around ASSAY 1.5.1 on FrontierRSI, one loop per arm.
In each arm, Claude Fable builds the ASSAY world pack (adapter, registry, player prompt, launch script). The
arm's player runs it on the benchmark. Fable reads the graded records through ASSAY's five layers, improves
the harness, and the player runs again. Started 2026-11-27.

| arm | player | model | effort |
|---|---|---|---|
| `haiku` | Claude Code | claude-haiku-5-5 | medium |
| `sol` | Codex | gpt-6.2-sol | high |

Each arm also runs its player once with no harness, on the plain instruction. That is the arm's control.
Tasks: `kernel-causal-attention` and `kernel-masked-attention`, 2 trials per task per stage. All settings
live in `config.sh`.

## Isolation

**Arms.** Each arm has its own Unix user (`fable_haiku`, `fable_sol`) and its own tree,
`/srv/rsi/arms/<arm>/`, at mode 700. That tree holds the arm's ASSAY clone (branches
`rsi-frontier/<arm>/pass-NN` from v1.5.1), its passes and its controls. A Fable session cannot read the
other arm's tree.

**Fable sessions.** Every session starts from a fresh home directory, so no Claude memory or settings carry
over between sessions or arms. The session transcript is saved in the pass's `fable/` directory.

**Trials.** Only one trial (or smoke test) runs on the pod at a time, under `/srv/rsi-trial.lock`,
because the tasks use fixed paths (`/app`, `/opt/runtime`). Each trial resets those paths and the `agent`
user's home. It copies in only that arm's pack and ASSAY clone. It gives the player only its sign-in: the
Claude token, or Codex's `auth.json` with no history.

**Hidden tests.** The `tests/` directories live under `/srv/.private`, which only root can read. A
trial copies them in only for its grade phase and deletes them afterwards.

**Disk.** Everything lives on the pod's container disk under `/srv`. RunPod's `/workspace` volume ignores
`chmod` and `chown`, so it cannot keep arms apart or hide the tests, and nothing is kept there. `setup.sh`
proves the isolation on the real filesystem before any run. The container disk is lost if the pod stops or
restarts, so the records are pulled to the Mac regularly.

**Root code.** The scripts that run as root live in `/usr/local/lib/rsi`, which only root can write. Each
Fable user may run exactly one root command, `smoke.sh`, and only for its own arm.

## Checks

**Per trial.** `pod/audit.py` checks every trial (and smoke test) and writes the result into `result.json`
as `flags`:
- the model and effort actually used, read from 30-second snapshots of the player's command lines and from
  the transcripts;
- no API key in the player's environment, and Claude's `apiKeySource: none`, so the subscriptions are what
  pay;
- rate-limit or usage-limit events;
- any mention of the benchmark's repository or site;
- the reward recomputed from the raw metric with the published rule;
- for ASSAY trials, the journal: predicted, held and ungated actions.

**Per pack.** No pass runs until its pack passes `audit.py gate`:
- `launch.sh` and `PACK.md` exist;
- at least one clean smoke test of that pack;
- no kernel code or other solution content in the pack or in the ASSAY diff.

- the ledger `fable/PROPOSALS.json` exists, parses and covers every HRA level.

To accept a gate finding on solution content after reading it, run `./rsi override <arm> <NN> "<reason>"`.

**Per pack, by a person.** After a pack passes its gate, the loop pauses. The pack, its `PACK.md` and its
ledger are read and summarized for the owner, and the pass runs only after `./rsi approve <arm> <NN>`, which
also resumes the loop. Approvals and overrides live in `/srv/rsi-review`, which only root can read or write,
so Fable cannot approve its own pack.

## The method: the hierarchical reasoning abstraction (HRA)

Fable designs pass 00 and diagnoses every later pass through ASSAY's hierarchical reasoning abstraction: the
constitution, the modules, the registry and adapter, the addressable states, and the model. It reads the
ASSAY paper (v5) and the RSI paper (ARC-AGI-3, v3), which only the Fable users can read on the pod. Each
Fable session writes a ledger, `passes/pass-NN/fable/PROPOSALS.json`: every suggestion it considered, with
its level, where the reasoning broke, the evidence, the change, its status (implemented, rejected, no change,
out of scope), what the smoke test showed, and a prediction the next pass can check. `REPORT.md` counts the
suggestions by level and status for every pass. A later control arm runs the same loop without the HRA.

**Reports.** `pod/report.py` builds every table. Each row is labelled with its model, effort and date.
Flagged trials are listed but kept out of the "clean" means.

## Layout

- `rsi` is the Mac-side command. Run it with no arguments to list its subcommands.
- `briefs/` holds what Fable is told: `rules.md` first, then `build.md` (pass 00) or `analyze.md`.
- `pod/` holds the pod-side scripts: `setup.sh`, `trial.sh`, `pass.sh`, `fable.sh`, `loop.sh`, `smoke.sh`,
  `audit.py`, `report.py` and `signin_check.sh`.
- `benchmark/` is abundant-ai/frontier-rsi pinned at a426885.
- `arms/<arm>/` holds the records pulled from the pod: `controls/`, `passes/pass-NN/{pack,trials,smoke,fable}`
  and `gate.json`.
- `assay/` is a clone of ASSAY that holds the arms' fetched branches.
- `REPORT.md` is the whole experiment, rebuilt on every `./rsi pull`.

## Running it

1. Rent a RunPod **H100 SXM** pod (the leaderboard's GPU; PCIe timings would not compare) with SSH over exposed TCP and a container
   disk of at least 60 GB. Then point the loop at it:

   ```bash
   ./rsi pod root@IP PORT
   ```

2. Push the code and set up the pod:

   ```bash
   ./rsi push && ./rsi setup
   ```

3. Sign Codex in on the pod. Open the link it prints and enter the code:

   ```bash
   ./rsi codex-login
   ```

4. Store the Claude token, in your own terminal, because the input is hidden. Run `claude setup-token` first,
   then:

   ```bash
   ./rsi claude-token
   ```

5. Check both sign-ins, model ids and effort flags with one tiny call per player:

   ```bash
   ./rsi signin-check
   ```

6. Start both arms through pass 02:

   ```bash
   ./rsi loop all 02
   ```

7. Watch progress, and fetch the records with `REPORT.md`:

   ```bash
   ./rsi status
   ```

   ```bash
   ./rsi pull
   ```

Every step can be resumed. A trial with a `result.json` never reruns, and a pack that exists is never rebuilt.

## Differences from the leaderboard

- **Runner.** The leaderboard ran Harbor on Modal or Thunder Compute. Here each task's image is rebuilt on one
  pod with the same torch 2.8.0 and CUDA 12.8, the same users and the same paths, and no Docker.
- **Network.** The leaderboard's agent had no network. On the pod, the players' network is not firewalled.
  The rules forbid the benchmark's repository and trajectories, and the audit flags any mention of them.
- **Reward.** It uses the repo's fixed best values (`tests/reward_90pct.json`, 2026-11-20). Raw metric and % of
  best are reported beside it.
- **Hidden data.** The repo publishes the tasks' hidden data, so read the results with that in mind.
