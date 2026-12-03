# Smoke notes, pass 07 (haiku arm)

Working notes on the runs against the stand-in tool and on the two smoke trials of this pass. Records are under
`../smoke/`; the stand-in scripts are in `standin/` (`scenario07a.sh` to `07e.sh` are new; their outputs are
`standin_scenario07abde.out` and `standin_scenario07c.out`).

## Before any smoke: the stand-in (no GPU, no model)

The pack through the real ASSAY daemon on a stand-in tool that reads directives from comment lines of the
candidate (`standin/runtime/develop.py`; new directives: `fail_big`, `oom_big`, `crash_big`, `unchecked_big`
for the scale list, `gib=` for the peak allocation).

- `scenario07a.sh` (the scale list at a confirmation): the plain file is banked without it; an own file that
  fails there is `unconfirmed` ("PASSED 59.96 ms, FAILED at the largest size: NOT banked"); its repair is
  banked with a `scale` run in its exp directory; a raise that allocates more says "peak memory 4.3 GiB, was
  3.0: how does it grow?"; a run in which the candidate computed and the reference could not is "not
  checkable here: not held against it", and the list is not asked again.
- `scenario07b.sh` (the reading): the first own file that passes a sweep, slower than the plain one, is run on
  the list once ("and it FAILS at the largest size: exp/002/scale/out", with the error lines); the next small
  edit is not charged for it; at its confirmation the list decides.
- `scenario07c.sh` (the rest, 25 actions): the precheck refuses a first own file wrong on the panel with no
  `again` or `confirm` run; `CHECK cases=range` then counts; "your own file is banked: now run `kstart next`";
  the five readings in order with their tests, NONE IN HAND, SETTINGS again after a rebuild; the parts item
  ("18.84 ms is in none of them") in OPEN and in the gate's note and gone after the remainder is cut; the
  surprise item ("exp 010 changed 2 line(s) and lost 9.05 ms") gone after a probe; the settings item; two
  `beside` sweeps in 25 actions; `work` rising in a young session and not in one of thirty minutes; `ktried`
  with a build that did not run; `kcases` with the scale list; `kmenu`'s reference text; the last-minutes card.
- `scenario07d.sh`: a floor on a stand-in file ("your 3 cuts of single parts sum to 40.73 ms, and the banked
  time minus the floor leaves only 30.95 ms of work. So the floor (exp 002) is not your file ..."), gone after
  an all-out cut of the own file; `CHECK cases=scale` refused on the causal task.
- `scenario07e.sh`: out of memory at the largest size is the file's own fault (not banked); a crash with no
  cause in the log refuses nothing.
- `kmenu` against the real `restricted.py`, the installed packages and a copy of pass 06's causal t1: the whole
  record prints "NEVER | none" and the reference text; cut at exp 057 it prints three names, each documented
  from the kernel language's own package (pass 06's `kmenu` on the same copy: "aten::full", "aten::min",
  "aten::broadcast_to" from another package's exporter).
- ASSAY: `tests/test_hygiene.py` 3 of 3, `test_conformance.py` 16 of 16, `test_vocabulary.py` 3 of 3 under
  `tools/minitest.py` after the manual's change.

## Smoke 1: kernel-masked-attention, 30 minutes asked (25.4 ran)

`../smoke/kernel-masked-attention-20261201-094051`. Audit clean: `claude-haiku-5-5`, effort `medium`, 44 paid
actions, 44 predicted, 10 held, 0 ungated, no flag. Eight sessions, 46 gate blocks. Nothing of the player's own
was banked: the banked file is the library call at 136.5 ms; the player's files ran 490 to 181 ms.

- **The scale list, for real.** e6: the first own file with thirty lines of code passed the sweep (489.8 ms);
  the list ran once (about 6 s); `exp/006/scale/out/worker.log` ends "torch.OutOfMemoryError: CUDA out of
  memory. Tried to allocate 12.00 GiB ... 32.00 GiB allowed"; receipt: "and it FAILS at the largest size:
  exp/006/scale/out"; the player: "The first version of my own routines is slower (490 ms) and failed the scale
  check at the largest size. I'll read the error before changing anything", and a notes line.
- **`CHECK cases=range`**: first action at 0.7 min; 14 in all; six failed or were refused in 1 to 8 s.
- **Baseline sweeps**: at e3 (a file 2.1 ms slower) and at e17 (310 ms slower: a waste; now limited).
- **Sessions**: 6.5, 5.4, 2.8, 1.7, 2.3, 1.1, 3.2 and 2.2 minutes. Blocks reset after new measurements that
  passed; sessions 3 and 6 were released while repairing files (refusals by the source check and failed checks
  were not counted as work; now they are).
- **The card**: sessions 5 to 8; one ran `ktried WORD fused`.
- Changed after it: the limit on baseline sweeps, the count of failed builds, the outcome test of the scale
  list (only faults provably the file's own refuse it), the reading asked again after a failed one, the card.

## Smoke 2: kernel-causal-attention, 30 minutes asked (26.3 ran)

`../smoke/kernel-causal-attention-20261201-100625`. Audit clean: `claude-haiku-5-5`, effort `medium`, 48 paid
actions, 48 predicted, 19 held, 0 ungated, no flag. Two sessions, 29 gate blocks. `/opt/pack` of this smoke
differs from the final pack in four phrases of `bin/kstart` and `prompt/RESUME.md` (an example in place of the
placeholder `ktried WORD`), edited as it started. Nothing of the player's own was banked: library call 60.0
ms; the player's implementation 76.5 ms at its first sweep, 67.6 ms after 40.

- **The first own file** (exp 006, 147 lines, minute 3.3): head comments "Promises (statement + input maker)"
  with the shape and range of the inputs and "The mask is always the causal lower-triangular mask: it is not
  read", and "Debts: buffers added: ..." with each buffer's growth and its size at the largest case of the
  statement. `CHECK cases=range` before its sweep; correct at the first sweep.
- **The first session**: 18.8 minutes, 35 paid actions, 11 blocks (8 followed by paid work), released after
  three stops in four seconds. The second: 8.6 minutes left at its start, the card, no brief, 13 well-formed
  actions, `ktried PROBE; ktried forward` and `ktried warps` first; the host held it to the end (18 blocks).
- **No baseline sweep** (no candidate within a tenth of the banked time).
- One part taken out with a predicted `cut` (e4: 50 ± 8 against 36.16); `raw` declared and not used.
- Not reached: any reading, any open item of an own banked file, the precheck in a confirmation.
