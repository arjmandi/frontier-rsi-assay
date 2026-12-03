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

A task with no file here is confirmed by the second seed alone.
