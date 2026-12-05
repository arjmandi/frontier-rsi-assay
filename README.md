# Recursive self-improvement of ASSAY on FrontierRSI GPU kernels

The complete record of the experiment in the paper *Time Is Not Search: Harness Rewriting versus Time on Task
for a Frozen Small Model on GPU Kernels* (Arjmandi, 2026; [PDF](paper/time-is-not-search.pdf), LaTeX source in
`paper/`). An earlier draft was titled *Recursive Self-Improvement of a Reasoning Harness on FrontierRSI GPU
Kernels: Eight Passes of ASSAY with Claude Haiku 5.5*.

- **Player:** Claude Haiku 5.5, medium effort, in Claude Code, inside an ASSAY pack.
- **Builder:** Claude Fable 5.2, high effort. It built pass 00 from the task statements and ASSAY 1.5.1, then
  analyzed each pass's records through ASSAY's hierarchical reasoning abstraction and built the next pass.
- **Tasks:** FrontierRSI `gpu-kernels/kernel-causal-attention` and `gpu-kernels/kernel-masked-attention`
  ([abundant-ai/frontier-rsi](https://github.com/abundant-ai/frontier-rsi) at commit `a426885`), 2 trials per
  task per stage, 2 h each, one H100 SXM, graded by the benchmark's own tests.
- **Dates:** 2026-11-28 to 2026-12-01; the clock-nudged (in the paper, refusal-terminated) control ran on 2026-12-03 and the full-clock control on
  2026-12-04 and 05, each on another H100 SXM.

Results are in [FINAL-REPORT.md](FINAL-REPORT.md) (written summary) and [REPORT.md](REPORT.md) (generated
per-trial tables).

## What is here

| Path | Contents |
|---|---|
| `paper/` | The paper: `time-is-not-search.pdf` and its LaTeX source |
| `harness/` | The loop: `rsi` (driver), `config.sh`, `pod/` (setup, trial reset, run, grade, seal, audit, gate, report), `briefs/` (the builder's rules, build and analyze briefs), `SETUP.md` |
| `assay-changes/pass-NN/` | The builder's ASSAY commits for each pass, as a patch series over the previous pass (pass 00 over ASSAY `v1.5.1`) |
| `assay-changes/assay-rsi-frontier-haiku.bundle` | Git bundle of the eight branches `rsi-frontier/haiku/pass-00` to `pass-07` and tag `v1.5.1` |
| `records/haiku/controls/` | The instruction-only control trials |
| `records/haiku/clock-controls/` | The clock-nudged (refusal-terminated) control trials: the instruction alone, resumed with a fixed note that time remains whenever the player ended its turn (`harness/pod/clockrun.sh`) |
| `records/haiku/hold-controls/` | The full-clock control trials: the same note, never ended early, with a 5-minute wait after a refusal; four trials per task (`clockrun.sh` with `CLOCK_HOLD=1`, run under `harness/pod/watchdog.sh`) |
| `records/void-hold-attempts-2026-12-04/` | Why four earlier full-clock attempts were voided (cut by the subscription's usage limit) |
| `records/haiku/passes/pass-NN/` | `pack/` (what the player ran), `fable/` (analysis, ledger `PROPOSALS.json`, build report, ASSAY commit list), `gate.json`, `trials/` (notes, submission, `result.json`, audit) |
| `records/haiku/aborted/` | The voided pass 01 (built from grader output), two broken control runs, one killed pass 00 build |
| `records/approvals/` | The overseer agent's approval note for every pass |
| `records/logs/` | The loop logs from the pod |
| `records/VOID-sol-h100nvl.md` | Why the second (Codex) arm is void |
| `records/leaderboard/` | Every FrontierRSI leaderboard trial on the two kernel tasks, as read on 2026-12-03, for the paper's comparison |

Large files (transcripts, ASSAY journals, smoke runs, process snapshots) are not in git. They are in the
[v1.0 release](https://github.com/arjmandi/frontier-rsi-assay/releases/tag/v1.0), one archive per stage:

| Asset | Contents |
|---|---|
| `haiku-controls-and-aborted.tar.zst` | Controls and aborted runs, complete |
| `haiku-pass-00.tar.zst` ... `haiku-pass-07.tar.zst` | Each pass complete: player transcripts, `.assay/` journals with notes and receipts, builder transcripts (main session and sub-agents), smoke runs |
| `review-approvals-and-grader-output.tar.zst` | The root-only review tree: approvals and the sealed grader output of every trial |
| `void-sol-h100nvl.tar.zst` | The void second arm |
| `SHA256SUMS` | Checksums |

The clock-nudged control is in the [v1.1 release](https://github.com/arjmandi/frontier-rsi-assay/releases/tag/v1.1):

| Asset | Contents |
|---|---|
| `haiku-clock-controls.tar.zst` | The four clock-nudged trials complete (transcripts, process snapshots, submissions) and their sealed grader output |
| `SHA256SUMS` | Checksum |

The full-clock control is in the [v1.2 release](https://github.com/arjmandi/frontier-rsi-assay/releases/tag/v1.2):

| Asset | Contents |
|---|---|
| `haiku-hold-controls.tar.zst` | The eight full-clock trials complete, their sealed grader output, the pod logs and watchdog log, and the voided attempts |
| `SHA256SUMS` | Checksum |

Unpack with `zstd -dc FILE.tar.zst | tar -xf -`. To get the ASSAY branches:
`git clone https://github.com/arjmandi/assay && cd assay && git fetch ../assay-rsi-frontier-haiku.bundle 'refs/heads/rsi-frontier/*:refs/heads/rsi-frontier/*'`.

## Notes

- Key- and token-shaped strings were replaced by `[REDACTED]` before release; no `.env` file is included.
  Test fixtures contain dummy tokens such as `CLAUDE_CODE_OAUTH_TOKEN=dummy`.
- FrontierRSI's public tasks include their hidden evaluation data, and the benchmark says they can no longer
  serve as held-out tests. During the run the tests were readable only by root; the builder's only grading
  signal was each trial's `result.json`.
- ASSAY itself is at [arjmandi/assay](https://github.com/arjmandi/assay); the builder's branches exist only in
  this release.

## Licence

Code and patches: Apache License 2.0 (as ASSAY). Records, reports and analyses: CC BY 4.0.
