# Stand-in runs of the pass-04 pack (no GPU, no model)

`standin/drive.sh` starts the real ASSAY daemon on the pack against `standin/runtime/develop.py`, a stand-in for
the task's tool whose times are set by comment lines of the candidate (`# ms=`, `# noise=`, `# file_ms=` for a
custom case list such as the range panel, `# wrong` for a sweep that is timed and then fails its check).
`standin/scenario.sh` plays fourteen actions through it; `standin/launch_test.sh` runs `launch.sh` end to end
with `standin/bin/claude`, a scripted stand-in player. The stand-in's `restricted.py` carries three small groups
of made-up names in the form the task's file uses, for the coverage ledger.

Scenario, run of 2026-11-30 (/tmp/kw4-f, the final world script):

- a plain file (4 lines of code) banked at 60.05 ms; a 40-line file that ties it: `NEW BEST: your own file at
  parity (+0.01), banked`, note "it ties the plain file and replaces it: work on from it".
- two raises predicted as `gain = 0 ± 0.5`: the kernel grades both SURPRISE; the status then says "YOUR
  EXPECTATIONS: of the 5 raises of the best so far, 4 were candidates you had predicted to tie or to lose, or
  had predicted nothing about; 6 candidates carried a prediction whose band holds zero ...".
- two files that tie at +0.17 and +0.15 inside a band of 0.17: `TIE`, note "a tie: nothing banked; ties above
  zero combine (status, OPEN)"; the status lists them under OPEN as "2 candidates since the best moved came out
  ties with a gain above zero (exp 005 +0.17, exp 006 +0.15) ... put the ones that touch different lines into one
  file".
- a file 27 lines from every earlier one that loses by 0.85 ms: listed under OPEN as "1 construction(s) of 15
  changed lines or more were swept once ... never built on (the newest: exp 007 -0.85)". A second file two lines
  from it (runs.tsv `near` = 007): the item is gone.
- `MEASURE cases=range` on a file with a panel time of 4.22 against the banked best's 4.91: `RANGE 4.22 vs best
  4.91: gain +0.69, band ±0.147`, note "faster on the range: a tie on cases=all now banks it". The same file on
  `cases=all` ties (-0.01): `NEW BEST by range: sweep tie -0.01, panel 4.22<4.98`.
- a raise of +1.99 ms whose panel is 6.6% slower: banked, note "but slower on the range panel: 4.5 vs 4.22 ms",
  and the status's OPEN names it. A raise of +1.98 ms whose panel is 100% slower: `PASSED 43.99 ms, far slower on
  the range: NOT banked`, rank `unconfirmed`, five lines of `last.error` (each under 130 characters), `work`
  unchanged.
- a probe with two RESULT lines: `probe.v1 = 1.5`, `probe.v2 = 2.5` beside the named readings, a prediction of
  `v1` graded; a probe that exits 3: `probe` holds `ok: false` and no readings.
- `hold.json`: `work` 6 after six bankings; the note is 1,411 characters and reads "... Next, in this order: (1)
  whatever you have named and not measured ...; (2) 1 construction(s) lost by little on one sweep and were never
  built on ...; (3) if you can name nothing, a list made by enumeration and written in work/, which is work and
  not the end of the turn: `kmenu` (9 admitted names no file of this run ever used); ...".
- `kmenu`: three groups, "9 of 9 never used"; `kcases`: the fields with their counts, "NEVER | these never vary
  in the built-in list: heads=8", TIED lines, the panel case by case; `kstart`; `ktried`.

`launch.sh` end to end, runs of 2026-11-30:

- /tmp/kw4-l (clock 800 s, two scripted sessions): the runner was called with `--to-clock --hold-file
  --last-start-seconds 480`. Session 1 stopped with 9.1 minutes on the runner's clock: three blocks, then
  `released after 3 blocks with no work between them`. Session 2 ran `kstart` (the short instruction), the
  status, `kmenu --count`, `kcases`, and stopped with 7.7 minutes left, inside the window: eight blocks, none
  released, each beginning "... No fresh session follows this one: what the clock still holds is bought by you,
  here, or by nobody." The run ended TIME_EXHAUSTED when the scripted player gave up; `finalize` put the banked
  best at the graded path; the journal's audit was CLEAN.
- /tmp/kw4-q (clock 300 s, the final launch.sh): `--grace-seconds 40` reached the runner and the launch record
  (`'last_start': 480.0, 'grace': 40.0`); audit CLEAN.

ASSAY's tests under the stand-in for pytest (`tools/minitest.py`), after the last commit:
`tests/test_eval_session.py` 21 of 21 (one new: `test_the_runs_last_session_is_held_to_the_clock`, which also
covers `grace`), `test_hygiene.py` 3, `test_conformance.py` 16, `test_vocabulary.py` 3, `test_gate_off.py` 3,
`test_cli_help.py` 1.

Added after the smokes, the final pack (runs of 2026-11-30, /tmp/kw4-y, /tmp/kw4-t, /tmp/kw4-z, /tmp/kw4-x):

- `standin/own.sh`: a plain file banked at 60 ms, then versions of a 62-line file at 280, 260, 240, 96 and 85
  ms. The status says "YOUR OWN VERSION: its fastest sweep is exp 006 at 85.05 ms (the first was 280.04 ms; 5
  versions swept), 25.06 ms behind the banked time"; the gate's note says "Your own implementation is in the
  record: its fastest version is exp 006 at 85.05 ms (down from 280.04 ms at its first sweep, over 5 versions)
  ... its measure is its own earlier sweep, not the library's time". A sixth version at parity: `NEW BEST: your
  own file at parity (+0.08), banked`, and the note changes to its second form.
- Four versions at 680, 650, 620 and 590 ms against a banked 60: the note (1,278 characters) ends "After 4
  versions it is still more than 2 times the banked time: a gap of that size belongs to the kind of routine
  the file is built from, not to a setting. `kmenu` lists what the task's language admits and this run never
  used, group by group ...".
- A file marked `# wrong`: `FAILED the check; timed 30.0 ms, +29.97 vs the best`, notes "timed, then failed its
  check: the time of a wrong file" and "no result; the price of a part if you took one out".
- The scenario again on the shipped pack: every path ran. The stand-in's noise differs from run to run, and in
  this one a near-tie was banked on its second look (+0.15 above a band of 0.12) and the file that was faster on
  the range fell 0.15 ms below the banked best after its confirmation, outside a band of 0.138, and was not
  banked by range (`TIE after confirmation`), which is the rule. `launch.sh` as shipped, end to end:
  `--last-start-seconds 240 --grace-seconds 75`, audit CLEAN.
