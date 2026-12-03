# Smoke notes, pass 06 (haiku arm)

Working notes on the runs against the stand-in tool and on the smoke trials of this pass. Records are under
`../smoke/`; the stand-in scripts are in `standin/` (`scenario06.sh` is new, its output is
`standin_scenario06.out`).

## Before any smoke: the stand-in (no GPU, no model)

`standin/scenario06.sh` drives the pass-06 pack through the real ASSAY daemon on a stand-in tool. The stand-in
language file holds one group of seven names, two of them number types. What it showed, in order:

1. A plain file, an own file of two routines, one raise. The status's OPEN: (1) "no routine of your own file
   has been taken out yet, so where its time goes is a guess ..." (the new `account` item), (2) "`kmenu` lists 2
   name(s) of the task's language under NEVER ...". The gate's note: step (1) named and unmeasured, steps (2)
   and (3) those two items, step (4) "the reading in hand: run `kstart` ...". No price line, no range item.
2. `kmenu`: "NEVER | 2 name(s) ..." with one line a name, "(number types never used, not counted: int8
   float64)". (On the stand-in the names have no package, so the line says "not found in the packages the
   banked file imports"; against the real runtime and the pass-05 records it prints the installed package's own
   first paragraph and file:line for every name, e.g. 16 names at minute 14 of a masked trial, 3 at the end of
   a causal one.)
3. `kstart`: "none yet: this is the first session ..."; `kstart next`: LINE BY LINE; `kstart next` again: "LINE
   BY LINE (IN HAND, NOT DONE: no written list yet: a file in work/ with one line for every line of the
   costliest routine's loops (the newest file there holds 0 line(s)))".
4. A timed wrong file with `ch passed = False; ch cut = 30 ± 8`: "result matched the prediction" (the eighth
   state grades), and the account item is gone from OPEN.
5. A seven-line list written and three candidates swept: `kstart next` hands THE NAMES NEVER TRIED; again: "IN
   HAND, NOT DONE: `kmenu` still lists 2 name(s) under NEVER". Two names measured (one sweep each): `kmenu
   --count` says `"open": 0`, and `kstart next` hands ANOTHER WAY TO DO THE LARGEST PART; again: "NOT DONE: no
   written answers yet".
6. Three answers written and a build of 20 changed lines swept (it lost by 0.66): `kstart next` hands REOPEN,
   and OPEN names the first build.
7. A raise of 4.94 ms, then a file two lines from the new best that ties: `last.note` "2 line(s) from the NEW
   best and a tie: not these lines", `last.note2` "exp 011's +4.94 is in what the two files share".
8. Two more raises: OPEN (1) "the parts of your file were last taken out at exp 004, 3 raises of the best ago".
9. Eleven small candidates, no raise: "SMALL CHANGES HAVE STOPPED PAYING: of your last 10 candidates 10 changed
   3 lines or fewer and none raised the best ...". After 22: the first build of step 6 is no longer named
   ("aged out"), and `kstart next` hands SETTINGS, BY A GRID because REOPEN was held through more than twelve
   candidates (passed over).

`kstart` was also run on a scratch copy of pass 05's causal t1 at its minute 14 (the real `restricted.py`, the
real files): LINE BY LINE handed, held, worked after a list and five rows; THE NAMES NEVER TRIED handed with 16
names open, held at 9 open ("`kmenu` still lists 9 name(s) under NEVER"); a fresh session's plain `kstart`
printed the same reading in hand; under twelve minutes, THE LAST MINUTES. `launch.sh` ran end to end on the
stand-in with the scripted player (five sessions, finalize, audit CLEAN, 386 s before the deadline). ASSAY:
`tests/test_hygiene.py` 3 of 3, `test_conformance.py` 16 of 16, `test_vocabulary.py` 3 of 3 under
`tools/minitest.py` after the manual's change.

## Smoke 1: kernel-masked-attention, 30 minutes asked (24.7 ran), the final pack

`../smoke/kernel-masked-attention-20261201-005146`. Audit clean: `claude-haiku-5-5`, effort `medium`, 39 paid
actions, 39 predicted, 26 held, 0 ungated, no flag. Six sessions, 29 gate blocks. Nothing of the player's own
was banked: the banked file is the library call at 136.5 ms and the player's files ended at 302 ms (digest in
`digests/smoke1/`).

What it showed:

- **The eighth state.** All eight states declared in the first 20 seconds; e4: `ch passed = False; ch cut = 120
  ± 25` for the attention taken out of the plain file, graded held (cut 128.24 ms, floor 8.27 ms). The first
  predicted cut in this arm's record.
- **The brief cost no clock.** First paid action at 0.5 min. Before its first file the player read the
  reference operation, the language file and the tool's input maker (`practice_inputs.py`, minute 0.4): the
  brief's new sentence names it. It wrote no list of the statement's promises.
- **A session of the last minutes reads nothing.** Sessions 5 and 6 started with 10.1 and 6.8 minutes on the
  clock, got THE LAST MINUTES (the new text) from `kstart` and read neither the brief nor the manual; sessions
  2 to 4 read both.
- **The world script, the module and the ledger with the real tool**: 39 actions, the trail with `account:
  null` and `menu: 0` while the banked file is plain, no error; `kmenu` seven times and `kstart` ten times with
  no error; the gate's note in its plain-file form, which at minute 8.3 sent the player from library-level
  drafts to the task's language; finalize and a clean ASSAY audit.
- **What it could not show.** As in every smoke of passes 04 and 05, a clock of under half an hour shapes the
  player: first stop at minute 4.0 ("I have about 22 minutes of the clock left, and I have not found a change
  that beats it"), drafts at the library level (649 to 302 ms over thirteen versions), a first compiled routine
  only at minute 9.7, and five sessions released within two to three minutes each. So no reading was handed
  (`lenses.json` was never written), `kmenu` printed no NEVER list, and the open items, the SMALL CHANGES line
  and the tie note were not reached by the real player. Those ran on the stand-in and on copies of pass-05
  records only. A second smoke was not bought: the three smokes of pass 05 and those of pass 04 under the same clock
  ended the same way, and the graded first sessions of five passes banked their own implementation within 4
  to 16 minutes of a two-hour clock.
