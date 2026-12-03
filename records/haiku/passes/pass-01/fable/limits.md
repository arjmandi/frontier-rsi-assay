## 6. Limits

**What the harness cannot fix (level 5).**

- The wish to stop. The model judged its work finished early in 8 of 8 trials, harness and control alike. The
  harness does not change that wish. It decides what the wish turns into: pass 01 removes every text that
  offers an exit, keeps a session that works, and starts a reader without the conclusion when one will not.
  The first smoke of this pass shows both halves: the player tried to stop at 3.2 minutes, and the run went on
  to its clock.
- The designs. What the model knows about fast routines of this kind, and how large a redesign it can write
  and debug inside two hours, is behind the API. Pass 00 could not measure where that ends, because every
  trial stopped while its experiments were still paying. If pass-01 trials spend the whole clock with orderly
  records and still sit near 84% of best, that is the limit, and it is the model's.
- The transfer from the public sweep to the graded one. On the masked task a local gain of 41% was a graded
  gain of 19%. The harness may not learn the graded cases, and I have not tried to. It can make the player's
  evidence wider (a second seed, a range panel, a split of the sweep into parts); it cannot make the public
  sweep rank files as the grader does.
- The cause of an invalid grade. It comes with no reason. The confirmation narrows what can go unseen; it
  cannot show that masked t1's file would have failed it, since that file was never run on anything but one
  sweep and I may not run it myself outside a smoke.

**What one pass of two trials per task cannot prove.**

- Four trials and four controls. The harness's lead in percent of best (82.2 against 72.7; 84.3 on one valid
  trial against 61.6) is eight numbers. The two control trials of one task differ from each other by 12 and 13
  points, which is the size of the lead. Reward is 0 for all eight, so the experiment's own metric does not
  yet separate anything.
- One invalid grade in four is one event. It is evidence that a banking rule resting on one sample is exposed,
  not a rate.
- Every count in this analysis ("3 of 4 trials") is a count over four runs of one model at one effort on two
  tasks of one family. The breaks at the stop repeat the RSI paper's finding for the same model on another
  benchmark, which is the stronger reason to trust them than their frequency here.
- The analysis and the next pass share the tasks. The changes name no task and hold nothing from a trial, but
  they were chosen by reading these two tasks' records, and pass 01 is scored on the same two. A change that
  helps here because of how these tasks' public sweeps are built is not thereby a better harness.
- No ablation. Pass 01 changes the gate, the runner, the manual, the module, the banking rule and two actions
  at once. If it moves, the pass cannot say which change moved it; the ledger's predictions are written so
  that each mechanism can at least be seen to have fired or not.
- The smokes of this pass ran 15 and 25 minutes. They exercise the mechanisms; they say little about a
  two-hour run. In both pass-00 and pass-01 smokes the player, seeing a short clock, declined to start a large
  build, which a two-hour clock did not make it do in pass 00.
- What pass 01 risks. The closed interpreter and the paid probe change how the player explores; the first
  smoke shows it probing readily and building late. The hold keeps a session that buys actions without
  progress for up to thirty of them. If either costs more than it gives, the records of pass 01 will show it
  in the journal (probes without a measured candidate; long holds without a new best), and the ledger says
  what would follow.
