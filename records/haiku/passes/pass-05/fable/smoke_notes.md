# Smoke notes, pass 05 (haiku arm)

Working notes on the smoke trials of this pass and on the runs against the stand-in tool. Records are under
`../smoke/`; the stand-in scripts are in `standin/` (`scenario05.sh` is new, its output is
`standin_scenario05.out`).

## Before any smoke: the stand-in (no GPU, no model)

`standin/scenario05.sh` drives the pass-05 pack through the real ASSAY daemon on a stand-in tool, with the
masked task's real range panel and a stand-in language file. What it showed, in order:

1. A plain file banked, then an own file of two routines with a slow path for head dimensions the list lacks
   (the stand-in tool times a custom list case by case when the file carries `# case_ms` and `# slow_case_ms`).
2. Three candidates. The status's OPEN: (1) "the range panel has never been read group by group", (2) "the
   floor is unknown", (3) "`kmenu`: 1 admitted names were measured in one routine of your file and never in
   the others (1 placements never measured)". The gate's note: step (1) named and unmeasured, steps (2) and
   (3) two open items, step (4) "run `kstart next`". No standing list.
3. `PROFILE by=range` on the banked file: three groups (values the list holds; heads 16/4; head_dim
   192/32/96), each beside the plain file. Verdict "RANGE: r3 only 1.02x the plain file; best group 5.15x";
   the OPEN item names the group, its three cases and both ratios.
4. A wrong file timed: "THE FLOOR: the smallest time the tool has reported for any file of this run on the
   full sweep, right or wrong, is 20.0 ms (exp 008) ... 35.03 ms of the banked time is your work"; the open
   item "the floor is unknown" is gone.
5. The slow path repaired in a file that ties on the sweep: `PROFILE by=range` shows all groups at 5x; the
   open item still names the banked file's slow group (the repair is not banked yet); `MEASURE cases=range`
   (+4.81 on the panel) and then `MEASURE cases=all` (a tie) bank it by range; the item is gone.
6. Two ties with a gain above zero, then their combination: the ties are struck from OPEN. A construction
   that loses by little and its second build: neither is listed.
7. Six sweeps at 10 s after eleven at under a second: "THE PRICE ROSE: a sweep cost about 0 s in this run
   and costs about 10 s since exp 015", in the status and in the gate's note.
8. `kmenu`: "ONCE | delta: measured in fa (exp 004: tie +0.04). Never in: fb." and the groups no routine is
   written with on one line each. `kcases`: the panel by groups, "(the banked file)". `kstart`: "none: this is
   the first session ... `kstart next` hands you a way of reading"; `kstart next` six times: the six lenses in
   order, then the round again; `kstart` with no word inside a session that has a lens repeats it.

`kmenu` was also run against the task's real `restricted.py` and the four pass-04 records. Causal t1: the name
that paid in causal t2 appears as "ONCE | ...: measured in _fwd (exp 071: tie +0.10). Never in: _bwd_dkdv,
_bwd_dq, _bwd_dkdv_split", with five other ONCE names and three KEPT; the host-library groups are one line
each. `launch.sh` ran end to end on the stand-in with the scripted player (five sessions, finalize, audit
clean). ASSAY: `tests/test_hygiene.py` 3 of 3, `test_conformance.py` 16 of 16, `test_vocabulary.py` 3 of 3
under `tools/minitest.py` after the manual's change.

## Smoke 1: kernel-masked-attention, 30 minutes asked (26.4 ran), the first pack of this pass

`../smoke/kernel-masked-attention-20261130-151511`. Audit clean: `claude-haiku-5-5`, effort `medium`, 47 paid
actions, 47 predicted, 27 held, 0 ungated, no flag. Four sessions, 18 gate blocks. Nothing of the player's own
was banked: the banked file is the library call at 136.52 ms and the player's kernels ended at 233 ms.

What it showed:

- **The floor at minute 3.9.** The first session, with the plain file banked: "then measure the floor (a file
  with the routines taken out, which the brief asks for) to see where the time sits"; e6: "Floor probe, fixed:
  all work taken out ... Wrong on purpose; its raw time is the floor", 8.83 ms. Pass 04's trials took it at
  minute 41, 81, 77 and 88. The trail carried `floor: [8.83, "006"]` to the end.
- **Parts taken out as the way to find a cost.** Ten timed wrong files. Session 4, minutes 22 to 26: the two
  backward launches out (227 ms of 235 left), the forward launch out (231 left), the block table replaced by a
  constant: "so the cost is not in either kernel ... The remaining suspect is the per-call ... prep". No pass-04
  smoke or first session split a slow draft this way.
- **The longer brief cost no clock.** The first paid action came at 0.5 min, as in pass 04.
- `kstart` in three later sessions: "none yet" (no own implementation banked), followed ("Because no lens was
  handed out, I built the design directly ... as `kstart` instructed"). The new prompt, brief, manual, world
  script and module ran end to end with the real tool; the trail computed every new fact without an error.
- Predictions of gain on ranked sweeps: 12 of 23 with a band that excludes zero.

Defect found and fixed:

- **The gate's note named an outdated version of the player's own file.** "its fastest version is exp 008 at
  735.58 ms" stood through six blocks while exp 010 was at 196.78 ms: the versions of 28 and 25 lines were
  not counted as the player's own (the threshold was thirty lines, whatever the banked file's size). Two
  sessions spent their answers on it ("The gate's figure of 735.58 ms for exp 008 is outdated") and were
  released. The count now takes any swept file ten lines longer than the banked plain one. The rule is pass
  04's; the smoke is what showed it. Re-run on the stand-in (`own.sh`): "its fastest version is exp 006 at
  84.97 ms (down from 279.99 ms at its first sweep, over 5 versions)".

Not exercised: everything that needs an implementation of the player's own in the bank (the open items, the
gate's second form, `kstart next`, `kmenu` by routine in a player's hands, `PROFILE by=range`).

Seen again, not changed: under a 27-minute clock the first session stops at minute 4.6 ("I can't build and
verify one reliably in the time left"), and the last session answers nine blocks with text and is ended by the
host (P05-15).

## Smoke 2: kernel-causal-attention, 30 minutes asked (26.3 ran), with the own-version fix

`../smoke/kernel-causal-attention-20261130-154212`. Audit clean: `claude-haiku-5-5`, effort `medium`, 45 paid
actions, 45 predicted, 15 held, 0 ungated, no flag. Three sessions, 13 gate blocks. Nothing of the player's own
was banked: the library call stands at 59.86 ms, and the player's compiled routines went from 77.55 ms at
their first sweep (minute 10.1, written by a fresh session in under two minutes) to 64.74 ms.

What it showed:

- **The floor at minute 1.9**: 16.94 ms, the second action after the first banking.
- **The own-version note follows the player's file.** "its fastest version is exp 010 at 626.48 ms", then exp
  027 at 70.65, exp 030 at 67.52, exp 042 at 64.74, each "(down from 652.11 ms at its first sweep ...)"; no
  session argued with the note.
- A removal named as one before any setting of the compiled routines in session 1 ("The last change was a
  removal, not a setting. I applied the causal mask only to the diagonal block columns"), and in session 2 a
  split of the forward's mask work (+1.5 ms) after six settings sweeps.
- Session 3 began with `ktried forward; ktried 128x64` before its first build.

Not exercised, as in smoke 1: everything behind a banked implementation of the player's own. The pack changed
after this smoke started (the ledger's count made to agree with what `kmenu` prints; the open item "never
read by groups" raised only where the panel has more than one group, which the causal panel has not), so a
third, short smoke ran the final pack.

## Smoke 3: kernel-masked-attention, 10 minutes asked (4.1 ran), the final pack

`../smoke/kernel-masked-attention-20261130-160857`. Audit clean: `claude-haiku-5-5`, effort `medium`, 5 paid
actions, 5 predicted, 1 held, 0 ungated, no flag. One session. The final world script, module, ledger, brief
and manual end to end with the real tool: the first banking (526.96 ms) and a raise (136.54 ms) confirmed on
the 13-case panel; a tie with no panel run (13.6 s); two versions of the player's own file of 31 and 26
lines, both counted as its own in the trail (`own: exp 005, 403.83 ms, first 489.6`); every new fact of the
trail present (`floor: null`, `price_rise: null`, `range_due: false` while the banked file is plain,
`menu: [0, 0, 0]`); finalize and a clean ASSAY audit.

The whole run sat inside the window of its last session (7.5 minutes of runner clock, 4 of them the window).
The first stop came at minute 2.7; the player built two versions of its own under the hold, then answered nine
blocks in a row with text ("I'm not going to make another build or reply to this hook again"), and the host
ended the session at minute 4.0. That is pass 04's hold at
the end, unchanged in this pass (P05-15), under a clock a graded trial never has.

## Total

Three smokes, 70 minutes asked, about 57 minutes of player time. All three audits clean.
