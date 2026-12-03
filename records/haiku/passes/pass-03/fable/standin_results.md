# Stand-in runs of the pass-03 pack (no GPU, no model)

`standin/drive.sh` starts the real ASSAY daemon on the pack against `standin/runtime/develop.py`, a stand-in for
the task's tool whose times are set by comment lines of the candidate (`# ms=`, `# noise=`, `# file_ms=` for a
custom case list such as the range panel, `# wrong` for a sweep that is timed and then fails its check).
`standin/launch_test.sh` runs `launch.sh` end to end with `standin/bin/claude`, a scripted stand-in player.

Run of 2026-11-29 (/tmp/kw3-a, ten actions through the daemon):

- first banking 59.95 ms; a second file at 50 ms: `NEW BEST 50.05 ms: gain +9.91 > band 0.173, confirmed`.
- a file marked `# wrong` at 30 ms: `FAILED the check; timed 30.05 ms, +20.06 vs the best`, `last.raw_ms = 30.05`,
  `last.cut_ms = 20.06`, note "a wrong file's time: a reading for a part taken out"; not ranked, `trail.cuts` 0 -> 1,
  and `ktried` shows "failed the check, timed 30.05 ms (+20.06 against the banked best: a part taken out)".
- a file 0.2 ms faster (inside the band, above half of it): swept twice and the banked best beside it in the
  same action (2 s), `NEW BEST 49.75 ms: gain +0.27 > band 0.125, confirmed`, note "the banked best was swept
  beside it: 49.9 ms".
- a file that ties on the sweep (-0.04) with a panel time of 3.0 against 3.97 ms: `NEW BEST by range: sweep tie
  -0.04, panel 3.0<3.97`, note "equal on the built-in sweep, faster on the range panel"; `improvements` and
  `work` rose by one.
- a file that ties (-0.10) with an equal panel: `TIE`, note "a tie: nothing banked. PROFILE splits it; MEASURE
  narrows it"; nothing banked.
- a slower file split by length: `PROFILE by length vs best: wins 1, loses 3, of 4` (the won group +0.44 ms, above
  its band); by head_dim: `wins 0, loses 1, of 2`, the +0.13 ms group reported "inside the noise".
- `hold.json`: `work` 4 after four bankings (no rise for the slower candidate, the tie or the two profiles); the
  note as in PACK.md, with "Your own predictions of gain have held 3 of 6 times in this run".
- the status's MODULE line: the clock, THE RECORD with the yield by size ("at most 3 changed lines: 3 of 5 raised
  the best, last at minute 0.4; 4 to 14 lines: 0 of 1"), NOT YET MEASURED with three items.

Run of 2026-11-29 (/tmp/kw3-l, `launch.sh` end to end, a clock of 760 s, three scripted sessions):

- the runner was called with `--to-clock --hold-file --last-start-seconds 420`.
- session 1 banked twice, then answered three blocks with a losing candidate and a PROFILE of it: no work, and
  the fourth stop was `released after 3 blocks with no work between them` (pass 02 would have kept it for the
  candidate, had it been 15 lines, and for its split).
- session 2 ran `kstart` (session 2 of this run; under ten minutes left, so the short instruction), the status
  with the RESUME CHECK, `ktried`; after one block it banked a new best, which reset the count of blocks, and
  was released three blocks later.
- `finalize` put the banked best at the graded path; the journal's audit was CLEAN.

ASSAY's tests under the stand-in for pytest (`tools/minitest.py`): `tests/test_eval_session.py` 20 of 20 (one
new: `--last-start-seconds`), `test_hygiene.py` 3, `test_conformance.py` 16, `test_vocabulary.py` 3,
`test_gate_off.py` 3, `test_cli_help.py` 1.
