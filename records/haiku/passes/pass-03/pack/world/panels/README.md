# panels: the range panel of each task

One small case list per task, used only by the confirmation that runs before a file becomes the banked best
(`kernel_world.py`, `act_tool`). It is the task's own tool on these cases, timed: its correctness check decides
whether the file is confirmed, and its time is a reading (`last.panel_ms`, `best.panel_ms`) that ranks nothing.
When the timed run of the panel fails, the untimed check (`--correctness-only`) of the same cases decides.

Where the values come from: every one is a boundary that the task's public statement names for its supported
input range, or that boundary's neighbour by one (a length that leaves a partial tile, which the statement
mentions), combined into shapes the built-in case list does not hold. For the masked task, whose statement
gives no range for batch and heads, the panel also holds a few small values of both, which the task's public
case validator accepts. Nothing here comes from a graded run, and nothing here is a setting of a solution: the
panel says only "a file is not banked until it is also correct on these shapes".

Pass 03 added three cases to the masked panel with head dimensions other than the two of the built-in list.
The masked statement gives no range for the head dimension ("block width varies separately from head
dimension"), the public case validator admits any positive value, and in pass 02 two players found by their
own case lists that their files failed or fell back to a much slower path at such a dimension. A file that is
wrong there is not banked, and a file that only ties on the built-in sweep and is clearly faster on the panel
is (NEW BEST by range): the panel's time breaks ties and ranks nothing else.

A task with no file here is confirmed by the second seed alone.
