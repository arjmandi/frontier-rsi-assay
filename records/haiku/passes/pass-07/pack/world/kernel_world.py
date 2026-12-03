#!/usr/bin/env python3
"""The world script of the kernel-bench pack: a timed optimization task as a world.

The command-world engine (worktree mode) runs this file for every observation
and every paid action. The player edits `work/candidate.py` in its run
directory, freely. A paid action hands that file, as it stands, to the task's
own development tool and reports what the tool said:

    CHECK   cases=SPEC seconds=N    the tool's untimed correctness check
    MEASURE cases=SPEC seconds=N    the tool's timed sweep
    PROFILE by=FIELD seconds=N      the timed sweep of the built-in cases, split
                                    into groups by one field of the case list:
                                    where the sweep's time is, and for a file that
                                    is not the banked best, each group beside the
                                    banked best's
    PROBE   script=NAME.py seconds=N  a script of the player's own in work/, run
                                    under the task's interpreter and kept in the
                                    record: the one way to run code on the GPU
                                    that is not the tool

    python3 kernel_world.py setup    --workdir W --state S
    python3 kernel_world.py observe  --workdir W --state S
    python3 kernel_world.py act NAME --workdir W --state S     parameters on stdin
    python3 kernel_world.py finalize --workdir W --state S     launch.sh, at the end

The task's tool always reads the graded file, so a paid action puts the
candidate there for the length of the tool run and then puts the banked best
back, whatever happened. The banked best is this script's to keep, under the
state directory, where the player's hooks refuse a write:

    tier 3  passed a timed sweep of every built-in case, and its confirmation:
            the same sweep at a second seed and the task's range panel
            (its time is the mean of its sweeps)
    tier 2  passed a timed sweep of some cases, or of all without confirmation
    tier 1  passed an untimed correctness check
    tier 0  nothing passed yet: the task's starter file stays in place

A candidate replaces the banked best when its tier is higher, or when both
are tier 3 and it is faster by more than the noise of the comparison, or ties
on the sweep and is clearly faster on the range panel; below tier 3 the
newest pass of the same tier replaces the older one. Nothing this
script does reads or writes the task's runtime, and every check is the task's
own.

The rank is a comparison of like with like, with its noise. Every full sweep
of a file is a sample of that file's time, kept by seed, and a file's time is
the mean of its samples. Two sweeps of one file differ: the spread is read
from this run's own repeated sweeps. A candidate's gain over the banked best
is the difference of their means at the same seed, and the band of that
comparison is the spread divided by the square root of the number of sweeps
of the less-measured file. A gain above the band is a gain: the file is
confirmed and, if the gain still stands on both seeds, banked. A gain inside
the band is a TIE: neither a gain nor a loss, and nothing is banked. A second
sweep of a tied file narrows the band, and the banked best is then swept
beside it in the same action; a first sweep that lands in the upper half of
the band gets that second look at once. A tie is also run on the range panel:
equal on one sample of the statement's range and clearly faster on another is
a better file, and it is confirmed and banked (NEW BEST by range).

The tool times a sweep before it checks it. A MEASURE of a file that fails
its check still reports the tool's time (`last.raw_ms`, and `last.cut_ms`
against the banked best for a full sweep): the price of a part taken out,
under the tool's own protocol. Such a run is never ranked.

What the Stop gate counts as work is a raise of the banked best, and nothing
else. The note of a hold is built from the record: the stretch since the best
moved, what each size of change has paid in this run, and the measurements of
the banked file that the record does not hold. A sweep of the banked best itself adds a sample
to it, so its time is a mean and not its luckiest draw.

The confirmation exists because one sweep at one seed is one sample of the
inputs the task's statement supports. A file that would become the banked
best is first run on a second sample (the same cases at another seed) and on
the range panel (panels/<task>.json: a few cases at the boundaries the
statement names, in shapes the built-in list does not hold). Only a file that
passes all three is banked, and the mean of the two sweep times ranks it, so
that one lucky measurement does not. A file whose worst NRMSE over the three
runs leaves less than HEADROOM of the task's tolerance free is not banked
either: its error moves by more than that from one sample to the next.

The clock: actions run only before DEADLINE_EPOCH minus KW_RESERVE_SECONDS,
and a tool run is cut to end by then, so the last minutes of the trial belong
to launch.sh and the banked best is in place when the trial is killed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SUBMISSION = Path(os.environ.get("KW_SUBMISSION", "/app/submission/candidate.py"))
CONTRACT = Path(os.environ.get("KW_CONTRACT", "/app/contract.json"))
RUNTIME = Path(os.environ.get("KW_RUNTIME", "/opt/runtime"))
TOOL = Path(os.environ.get("KW_TOOL", str(RUNTIME / "develop.py")))
TASK_PYTHON = os.environ.get("KW_TASK_PYTHON", "/opt/conda/bin/python")
RESERVE = float(os.environ.get("KW_RESERVE_SECONDS", "150"))
TASK = os.environ.get("TASK_NAME", "task")
CANDIDATE = "candidate.py"
MIN_TOOL_SECONDS = 20
ERROR_LINES = 6        # the receipt shows 48 lines of the observation; the error gets six of them
ERROR_WIDTH = 185      # and a line of it is cut at 200 characters
VERDICT_WIDTH = 58     # a changed key's value is shown up to 60 characters
DETAIL_WIDTH = 195
MAX_SOURCE_BYTES = 256 * 1024
SPREAD_FLOOR = 0.005       # the spread of one sweep is never read as less than this share of the banked time
SPREAD_START = 0.008       # and, before two sweeps of one file exist, it is taken as this share
SPREAD_QUANTILE = 0.8      # the spread is this quantile of the differences between two sweeps of one file
SPREAD_PAIRS = 12          # over the newest pairs of this many: the spread follows the construction as it changes
TINY_EDIT = 3              # changed lines against the banked best: at most this many is a change of a setting
LARGE_EDIT = 15            # and this many or more is a change of the construction
NOVEL_FILES = 40           # a candidate's novelty is its distance to the nearest of this many files swept before it
PLAIN_LINES = 30           # a banked file with fewer lines of code than this is a call into a library, not an implementation
TIE_RESOLVE = 0.5          # a first sweep whose gain is above this share of the band is swept again in the same action
PANEL_EDGE = 0.03          # the least share by which two times of the range panel must differ to count as a difference
PANEL_SPREADS = 3.0        # and never less than this many times the run's relative spread of one sweep
PANEL_VETO = 0.10          # a gain on the sweep is not banked when the range panel is slower by more than this share
PANEL_VETO_GAINS = 2.0     # and by more than this many times the relative gain on the sweep
LEAN_SHARE = 0.3           # a tie whose gain is above this share of its band is a lean: worth combining with others
ORPHAN_LOSS = 0.05         # a construction that lost by less than this share of the banked time, swept once, never built on
OPEN_SHOWN = 3             # the newest of each kind of open item that the trail names
OPEN_SAID = 2              # how many open items the Stop gate's note names at once (they rotate with the record)
PRICE_WINDOW = 8           # the price of a sweep is read from this many plain sweeps in a row
PRICE_RISE = 2.0           # the price rose when the newest window costs this many times the cheapest one
PRICE_SECONDS = 12.0       # and at least this many seconds more (pass 05: at 1.5 times over five sweeps the line
                           # fired in three trials on nothing but which routine the newest candidates had edited)
ORPHAN_AGE = 20            # a first build that lost by little is named while this many candidates were swept since
ACCOUNT_RAISES = 3         # the parts were last taken out this many raises of the best ago: the account is of an older file
SPLIT_EDIT = 3             # a tie this few lines from the banked best, soon after a raise, says which lines did not win
SPLIT_SWEEPS = 8           # "soon": within this many candidates of the raise
SPLIT_BANDS = 4.0          # and the raise was at least this many bands
RANGE_FLAT = 1.5           # a group of the range panel on which the file is under this many times faster than the plain file
RANGE_LEAD = 2.0           # while another group is at least this many times faster: the file has a slow path there
# (A group that is merely behind the best group is not named: small cases are made of what is paid once per
# call, and gain less than long ones for that reason and not because of a path.)
OWN_VERSIONS = 4           # this many versions of the player's own file swept while the banked file is a plain one,
OWN_FAR = 2.0              # all still more than this many times the banked time: the gap is the construction's
MAIN_SEED = "101"          # the tool's own default seed: the sweep every candidate is ranked on
CONFIRM_SEED = "202"       # the second sample of the same cases, run before a file is banked
PANEL_SEED = "303"         # the seed of the range panel's check
PANELS = Path(__file__).resolve().parent / "panels"
# A file is banked only when its worst NRMSE over the confirmation leaves this share of the task's tolerance
# free. The same file's worst NRMSE moves by more than this between two samples of the inputs (the records
# of this arm: 0.0083 and 0.0088 at two seeds; 0.0083, 0.0088 and 0.0075 over the three runs of one
# confirmation), so a file that sits closer to the limit than this on three samples can cross it on a fourth.
HEADROOM = 0.05
BASE_WINDOW = 4            # a file's time is the mean of its newest sweeps, this many a seed: the machine drifts
BASE_STALE = 8             # the banked best is swept again beside a candidate when this many were swept since its last sweep
BASE_NEAR = 0.10           # and the candidate is within this share of the banked time
BASE_FEW = 3               # or while it has fewer sweeps than this at the main seed (two sweeps chosen for being low)
KEEP_MINUTES = 20.0        # a session younger than this is kept while it buys new measurements, raise or no raise
PARTS_OVER = 1.2           # the cuts of the parts sum to more than this share of the work above the floor: the floor is not one
PARTS_UNDER = 0.75         # or to less than this share: a remainder that no cut has priced
SURPRISE_BANDS = 5.0       # an edit of a few lines that lost this many bands,
SURPRISE_SHARE = 0.03      # and this share of the banked time, shows a line the speed hangs on
SURPRISE_AGE = 12          # named while this many candidates were swept since
MEMORY_RISE = 0.10         # a banked file whose peak allocation is this share above the one it replaces says so
OUT_LINES = 8              # lines of a probe's output shown in the observation
PROFILE_GROUPS = 4
ACTION_SECONDS = 1000      # every run of one action together; the engine's own limit is above it (recipe.json)
PROBE_RESULTS = 12
PROBE_ALIASES = 4          # the first readings of a probe, also kept as probe.v1 ... in printed order
RESULT_LINE = re.compile(r"^RESULT\s+([A-Za-z][A-Za-z0-9_.-]{0,47})\s*[=:]\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*\w*\s*$")
SCRIPT_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,60}\.py$")
SPEC = re.compile(
    r"^(?:(?P<all>all)|(?P<range>range)|(?P<scale>scale)|count:(?P<count>\d{1,3})|idx:(?P<idx>\d{1,3}(?:,\d{1,3}){0,99})"
    r"|file:(?P<file>[A-Za-z0-9_][A-Za-z0-9_.-]{0,80}\.json))"
    r"(?:@(?P<seed>\d{1,9}))?$"
)
SPEC_HELP = (
    "cases is one of: all (every built-in case), range (the range panel, range_cases.json, with the banked best "
    "timed beside your file), scale (the largest size, scale_cases.json, where the task has one), count:N (N evenly spaced built-in cases), idx:I,J,K (built-in cases by index), "
    "file:NAME.json (your own case list in work/); add @SEED to change the tensor seed (default 101), as in count:10@7"
)


# --- small helpers ---------------------------------------------------------------


def now() -> float:
    return time.time()


def deadline() -> float | None:
    raw = os.environ.get("DEADLINE_EPOCH", "")
    try:
        return float(raw)
    except ValueError:
        return None


def hard_end() -> float | None:
    end = deadline()
    return None if end is None else end - RESERVE


def sha_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:10]


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    os.replace(temporary, path)


def write_bytes(path: Path, data: bytes) -> None:
    """Whole file, renamed into place: a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def rounded(value: Any, digits: int) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return round(float(value), digits)


class Places:
    def __init__(self, workdir: Path, state: Path) -> None:
        self.workdir = workdir.resolve()
        self.state = state.resolve()
        self.run = self.workdir.parent
        self.experiments = self.run / "exp"
        self.mirror = self.run / "best"
        self.ledger = self.state / "ledger.json"
        self.starter = self.state / "starter.py"
        self.best = self.state / "best.py"
        self.started = self.state / "started_at"
        # What the Stop gate reads while it holds a session (the session runner's --hold-file).
        self.hold = Path(os.environ.get("KW_HOLD_FILE") or (self.state / "hold.json"))


def load_ledger(places: Places) -> dict[str, Any]:
    ledger = read_json(places.ledger)
    if not isinstance(ledger, dict):
        ledger = {}
    ledger.setdefault("runs", [])
    ledger.setdefault("best", {"tier": 0, "ms": None, "sha": None, "exp": None, "nrmse": None, "gib": None})
    ledger.setdefault("improvements", 0)
    ledger.setdefault("last", {
        "exp": None, "run": None, "status": "none", "passed": None, "ms": None, "nrmse": None, "gib": None,
        "seconds": None, "verdict": "nothing has run yet", "error": None, "min_left": minutes_left(),
        "is_best": False, "gain": None, "band": None, "rank": None, "confirmed": None, "edit": None,
        "panel_ms": None, "note": None, "note2": None, "again": None, "novel": None, "raw_ms": None, "cut_ms": None,
    })
    ledger.setdefault("profile", None)
    ledger.setdefault("probe", None)
    ledger.setdefault("price", {"sweep_s": None, "bank_s": None})
    ledger.setdefault("samples", {})     # sha -> seed -> the times of its full sweeps
    ledger.setdefault("pairs", [])       # the relative differences between two sweeps of one file at one seed
    ledger.setdefault("profiles", {})    # "sha|field" -> the group times of a split
    ledger.setdefault("work", 0)         # what the Stop gate counts as work under a hold
    ledger.setdefault("panel", None)     # the range panel's time for the banked best and for the one before it
    ledger.setdefault("ranged", {})      # sha -> a file's time on the range panel beside the banked best's (cases=range)
    return ledger


# --- the rank: samples, spread, gain and band -----------------------------------------------------------


def short_notes(notes: list[str]) -> dict[str, str | None]:
    """What the script has to say about a run in words, as two readings, `last.note` and `last.note2`: the
    receipt shows a changed value up to sixty characters, so each is short enough to be read whole there."""
    lines = [line[:VERDICT_WIDTH] for line in notes][:2] + [None, None]
    return {"note": lines[0], "note2": lines[1]}


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def add_sample(ledger: dict[str, Any], sha: str | None, seed: str, ms: float | None) -> None:
    if sha and isinstance(ms, (int, float)):
        values = ledger["samples"].setdefault(sha, {}).setdefault(seed, [])
        if values and values[-1] + ms > 0:
            # Two sweeps of one file at one seed: a pair the spread is read from, kept in the order made.
            ledger["pairs"].append(round(abs(values[-1] - ms) / ((values[-1] + ms) / 2), 6))
        values.append(float(ms))


def file_time(ledger: dict[str, Any], sha: str | None) -> float | None:
    """A file's time: the mean over the seeds of the mean of its sweeps at each."""
    by_seed = ledger["samples"].get(sha or "", {})
    means = [mean(values[-BASE_WINDOW:]) for values in by_seed.values() if values]
    return round(mean(means), 2) if means else None


def sweeps_of(ledger: dict[str, Any], sha: str | None) -> int:
    return sum(len(values) for values in ledger["samples"].get(sha or "", {}).values())


def spread_of(ledger: dict[str, Any]) -> float | None:
    """The spread of one sweep, from this run's own record: a high quantile of
    the relative differences between two sweeps of the same file at the same
    seed, over the newest SPREAD_PAIRS such pairs, times the banked time. Two
    seeds are two samples of the inputs and differ by more than noise, so a
    pair across seeds is not counted. Every banked file is swept twice at the
    main seed, so the pairs exist from the first banking on and follow the
    construction as it changes. Never less than a small share of the banked time."""
    reference = file_time(ledger, ledger["best"].get("sha")) or ledger["best"].get("ms")
    if not isinstance(reference, (int, float)):
        return None
    pairs = list(ledger["pairs"][-SPREAD_PAIRS:])
    if not pairs:
        return round(SPREAD_START * reference, 3)
    pairs.sort()
    chosen = pairs[min(len(pairs) - 1, int(SPREAD_QUANTILE * len(pairs)))]
    return round(max(chosen, SPREAD_FLOOR) * reference, 3)


def standing(ledger: dict[str, Any], sha: str | None, seeds: tuple[str, ...]) -> tuple[float | None, float | None]:
    """(gain, band) of a file against the banked best, like with like: the
    difference of their mean times at each seed both were swept at, and the
    spread over the root of the number of sweeps of the less-measured file."""
    held = ledger["samples"].get(ledger["best"].get("sha") or "", {})
    mine = ledger["samples"].get(sha or "", {})
    gains: list[float] = []
    sweeps = 0
    for seed in seeds:
        if held.get(seed) and mine.get(seed):
            # The newest sweeps of each: a mean over the whole run compares a candidate of this minute with
            # the machine of an hour ago, and the two sweeps a file was banked on were chosen for being low
            # (pass 06: one banked file's later sweeps ran 0.3 to 0.5 ms above its banking mean for 45
            # minutes; another was banked on an outlier and five ties were then ranked SLOWER against it).
            theirs, own = held[seed][-BASE_WINDOW:], mine[seed][-BASE_WINDOW:]
            gains.append(mean(theirs) - mean(own))
            sweeps += min(len(theirs), len(own))
    spread = spread_of(ledger)
    if not gains or spread is None:
        return None, None
    return round(mean(gains), 3), round(spread / (sweeps ** 0.5), 3)


def edit_distance(places: Places, data: bytes | None) -> int | None:
    """How far the candidate is from the banked best, in changed lines: the
    one reading that tells a small step around the banked design from a
    different design. None while nothing is banked."""
    if data is None or not places.best.is_file():
        return None
    return lines_changed(places.best.read_text(errors="replace").splitlines(),
                         data.decode(errors="replace").splitlines())


def lines_changed(old: list[str], new: list[str]) -> int:
    import difflib
    changed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return changed


def novelty(places: Places, ledger: dict[str, Any], data: bytes | None, sha: str | None) -> tuple[int | None, str | None]:
    """How far a file is from the nearest file this run has already swept in
    full, in changed lines (the banked best among them), and which file that
    is. A candidate that differs from the banked best by a hundred lines and
    from an earlier candidate by two is a setting of that candidate, not a
    new construction: it was built on it. (None, None) while nothing was
    swept. The newest NOVEL_FILES files are compared."""
    if data is None:
        return None, None
    new = data.decode(errors="replace").splitlines()
    seen: list[str] = []
    for run in reversed(ledger["runs"]):
        if run.get("rank") and run.get("exp") and run.get("sha") != sha and run["exp"] not in seen:
            seen.append(run["exp"])
        if len(seen) >= NOVEL_FILES:
            break
    nearest: int | None = None
    parent: str | None = None
    for exp in seen:
        try:
            old = (places.experiments / exp / CANDIDATE).read_text(errors="replace").splitlines()
        except OSError:
            continue
        distance = lines_changed(old, new)
        if nearest is None or distance < nearest:
            nearest, parent = distance, exp
        if nearest == 0:
            break
    return nearest, parent


def restore_submission(places: Places) -> str:
    """Put the banked best (else the task's starter) at the graded path."""
    source = places.best if places.best.is_file() else places.starter
    if not source.is_file():
        return "nothing to restore"
    data = source.read_bytes()
    try:
        if SUBMISSION.is_file() and SUBMISSION.read_bytes() == data:
            return "in place"
        write_bytes(SUBMISSION, data)
    except OSError as error:
        return f"restore failed: {error}"
    return "restored"


def refresh_mirror(places: Places) -> None:
    """A copy of the banked best the player can read and copy from. The copy
    under the state directory is the one that counts."""
    try:
        places.mirror.mkdir(exist_ok=True)
        target = places.mirror / CANDIDATE
        if places.best.is_file():
            if not target.is_file() or target.read_bytes() != places.best.read_bytes():
                write_bytes(target, places.best.read_bytes())
        elif target.exists():
            target.unlink()
    except OSError:
        pass


# --- the trail since the banked best last moved, and what the Stop gate is told ------------------------------


def median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def trail(ledger: dict[str, Any], fields: list[str] | None = None, coverage: dict[str, int] | None = None) -> dict[str, Any] | None:
    """What the record shows, as counts and as names: the stretch since the
    banked best last moved, and what the record holds that is named and not
    measured. Read by the pace module for the status and by `hold_note` for
    the Stop gate. Nothing in it is a clock reading that goes stale: minutes
    are minutes of the run. Nothing in it is a judgement of an idea: every
    item is a fact a count can establish.

    - `leans`: candidates since the best moved that came out ties with a gain
      well above zero. One sweep cannot tell such a gain from noise; several
      of them in one file can pass the band if they are real.
    - `orphans`: constructions that were swept once, lost by little and were
      never built on: one untuned build of an idea each.
    - `write_min`: how long this run's larger candidates took to write, from
      the action before them to their own sweep.
    - `menu`: how many names the task's language admits that no file of the
      run ever used (world/menu.py).
    - `panel_worse`: the banked file is slower on the range panel than the
      file it replaced."""
    runs = ledger["runs"]
    if int(ledger["best"].get("tier") or 0) < 3:
        return None
    moved = max((index for index, run in enumerate(runs) if run.get("rank") in ("first", "best")), default=None)
    if moved is None:
        return None
    stretch = runs[moved + 1:]
    others = [run for run in stretch if run.get("rank") in ("tie", "slower", "unconfirmed")]
    fresh = [run for run in others if not run.get("same_as")]
    facts: dict[str, Any] = {
        "since_exp": runs[moved].get("exp"),
        "moved_min": runs[moved].get("min"),
        "actions": len(stretch),
        "candidates": len(fresh),
        "ties": sum(1 for run in fresh if run.get("rank") == "tie"),
        "again": sum(1 for run in others if run.get("same_as")),
    }
    # The leans: per file, its newest verdict since the best moved; a tie whose gain is a fair share of its band.
    newest: dict[str, dict[str, Any]] = {}
    for run in others:
        if run.get("sha"):
            newest[run["sha"]] = run
    # A lean is struck once a later candidate was built on it: its combination was measured (pass 04: the
    # gate named two ties "to combine" in 29 messages after their combination had been swept twice).
    parents = {run.get("near") for run in runs if run.get("near")}
    leans = [run for run in newest.values() if run.get("rank") == "tie" and isinstance(run.get("gain"), (int, float))
             and isinstance(run.get("band"), (int, float)) and run["gain"] >= LEAN_SHARE * run["band"] > 0
             and run.get("exp") not in parents]
    facts["leans"] = [f"exp {run['exp']} {run['gain']:+.2f}" for run in leans[-OPEN_SHOWN - 1:]] if len(leans) >= 2 else []
    # The orphans: a first sweep of a file far from every file before it, which lost by little (or tied), and
    # which no later candidate was built on.
    ranked = [run for run in runs if run.get("rank") in ("best", "tie", "slower", "unconfirmed") and not run.get("same_as")]
    # Built on: any later candidate whose nearest earlier file it is, however far (a rebuild of a construction
    # is itself a construction). And a candidate whose own nearest file was such a construction is its second
    # build, not a new first build: it is never listed (pass 04: the list fed itself with the player's own
    # rebuilds and named files that had been rebuilt twice or were already inside the banked file).
    built_on = {run.get("near") for run in ranked if run.get("near")}
    first_builds: set[str] = set()
    orphans = []
    for run in ranked:
        gain, ms = run.get("gain"), run.get("ms")
        if run.get("rank") not in ("tie", "slower") or (run.get("novel") or 0) < LARGE_EDIT:
            continue
        if not isinstance(gain, (int, float)) or not isinstance(ms, (int, float)) or ms + gain <= 0:
            continue
        if run.get("near") in first_builds:
            continue
        first_builds.add(str(run.get("exp")))
        # Named only while it is recent: an item no action of the player can clear is read as noise (pass 05:
        # one first build stood in 21 to 31 gate messages of a trial after later builds of it had been swept,
        # because a later build is not always nearest to its first).
        since_it = sum(1 for later in ranked[ranked.index(run) + 1:])
        if gain > -ORPHAN_LOSS * (ms + gain) and run.get("exp") not in built_on and since_it <= ORPHAN_AGE:
            orphans.append(f"exp {run['exp']} {gain:+.2f}")
    facts["orphans"] = orphans[-OPEN_SHOWN:]
    facts["orphan_count"] = len(orphans)
    # How long a larger candidate took: from the end of the action before it (builds of it that failed are
    # part of writing it) to the start of its own sweep.
    took: list[float] = []
    for index, run in enumerate(runs):
        if run.get("rank") not in ("best", "tie", "slower", "unconfirmed") or run.get("same_as"):
            continue
        if (run.get("novel") or 0) < LARGE_EDIT or not isinstance(run.get("at"), (int, float)):
            continue
        before = index - 1
        while before >= 0 and runs[before].get("status") in ("failed", "source_rejected") and runs[before].get("raw_ms") is None:
            before -= 1
        if before >= 0 and isinstance(runs[before].get("at"), (int, float)):
            minutes = (run["at"] - float(run.get("seconds") or 0.0) - runs[before]["at"]) / 60.0
            if 0 <= minutes <= 60:
                took.append(minutes)
    facts["write_min"] = [round(median(took), 1), len(took)] if len(took) >= 2 else None
    # While the banked file is a plain one: the player's own version, when it has swept one that is long
    # enough to be an implementation and has not yet passed the plain file. Its fastest sweep, its first, and
    # how many versions of it were swept: a first build is compared with a first build.
    facts["own"] = None
    if plain(ledger) and (ledger["best"].get("lines") or 0) < PLAIN_LINES:
        # An own version: a swept file clearly longer than the banked plain one (pass 05, first smoke: versions
        # of 28 and 25 lines beside a banked file of 5 were not counted, and the note kept naming an older,
        # slower version of 36 lines as "its fastest").
        own_lines = min(PLAIN_LINES, int(ledger["best"].get("lines") or 0) + 10)
        mine = [run for run in ranked if isinstance(run.get("lines"), int) and run["lines"] >= own_lines
                and isinstance(run.get("ms"), (int, float)) and run.get("rank") in ("tie", "slower", "unconfirmed")]
        if mine:
            fastest = min(mine, key=lambda run: run["ms"])
            facts["own"] = {"exp": fastest["exp"], "ms": fastest["ms"], "first_ms": mine[0]["ms"], "swept": len(mine)}
    # The coverage ledger's count: the names of the groups the banked file's routines are written with that no
    # measured file held, number types aside (world/menu.py, `open_names`). It can only fall. Pass 05 carried
    # the by-routine counts here ("N routine placements never measured"): they rose as they were served.
    facts["menu"] = int(coverage.get("open") or 0) if coverage else None
    # The floor: the smallest time the tool has reported for any file of this run on the full sweep, right or
    # wrong. A file with every routine taken out gives it; a file with one routine out gives a bound above it.
    # (A wrong file of the first minutes counts too: pass 05's first smoke took the floor at minute 3.9, on the
    # plain file, because the brief asks for it early. The status says "if that file had all of your routines
    # taken out", since code cannot know what a wrong file left in.)
    cuts = [run for run in runs if run.get("action") == "MEASURE" and str(run.get("cases") or "").startswith("all")
            and isinstance(run.get("raw_ms"), (int, float))]
    lowest = min(cuts, key=lambda run: run["raw_ms"], default=None)
    facts["floor"] = [lowest["raw_ms"], lowest["exp"]] if lowest else None
    # The account's age: how many times the banked best was raised since a part was last taken out (a timed
    # wrong file on the full sweep). The cuts are of the file that was banked then; three raises later the
    # largest part may be another (pass 05: the first cuts of the player's own file at minute 76 in one trial;
    # "the largest part" a remainder on a wrong floor for 51 minutes in another; and the structural raises of
    # the pass, 1.3 to 3.1 ms each, all followed a cut).
    last_cut = max((index for index, run in enumerate(runs) if run in cuts), default=None)
    own_from = next((index for index, run in enumerate(runs) if run.get("rank") in ("first", "best")
                     and isinstance(run.get("lines"), int) and run["lines"] >= PLAIN_LINES), None)
    facts["account"] = None
    if own_from is not None:
        start = max(own_from, last_cut if last_cut is not None else own_from)
        raises = sum(1 for run in runs[start + 1:] if run.get("rank") == "best")
        own_cut = last_cut is not None and last_cut > own_from
        if (own_cut and raises >= ACCOUNT_RAISES) or (not own_cut and (raises >= 1 or len(fresh) >= 3)):
            facts["account"] = [raises, runs[last_cut].get("exp") if own_cut else None]
    # The parts against the whole. The work is the banked time minus the floor; the cuts of single parts,
    # taken on the file as it has been over the last few raises, should add up to about that. When they sum
    # to far more, the floor is not the player's file with its routines out (pass 06: a floor taken on a
    # stand-in file stood 9.7 ms too high for 106 minutes, the notes filed the mismatch as "cuts are upper
    # bounds, not shares", and every status repeated the wrong number). When they sum to far less, there is
    # a remainder no cut has priced: what runs once per call outside the routines. In both masked trials of
    # pass 06 that remainder was the largest part (17 and 22 ms), it was in no account, and the readings sent
    # 19 to 25 candidates to "the routine with the largest cut" while the next gains sat in it.
    facts["parts"] = None
    best_ms = ledger["best"].get("ms")
    raised = [index for index, run in enumerate(runs) if run.get("rank") in ("first", "best")]
    if lowest and isinstance(best_ms, (int, float)) and own_from is not None and not plain(ledger):
        work = float(best_ms) - float(lowest["raw_ms"])
        window = runs[raised[-ACCOUNT_RAISES] + 1:] if len(raised) >= ACCOUNT_RAISES else runs[own_from + 1:]
        seen_cut: dict[str, float] = {}
        for run in window:
            if run in cuts and isinstance(run.get("cut_ms"), (int, float)) and run.get("sha"):
                seen_cut[run["sha"]] = float(run["cut_ms"])
        single = [value for value in seen_cut.values() if 0 < value < 0.85 * work]
        if work > 0 and len(single) >= 2:
            total = sum(single)
            if total > PARTS_OVER * work:
                facts["parts"] = ["over", round(total, 2), round(work, 2), lowest["exp"], len(single)]
            elif total < PARTS_UNDER * work:
                facts["parts"] = ["under", round(total, 2), round(work, 2), round(work - total, 2), len(single)]
    # A surprise left unread: the newest candidate since the best moved that changed a few lines and lost
    # several bands, with no probe and no part taken out after it. A one-line edit that costs milliseconds
    # has shown a line the routine's speed hangs on (pass 06: seven such results of 2 to 24 ms in one trial,
    # six steps of about 0.9 ms in another, each reverted with a cause under Assumed and none probed).
    facts["surprise"] = None
    for index in range(len(stretch) - 1, -1, -1):
        run = stretch[index]
        if run.get("rank") != "slower" or run.get("same_as") or not isinstance(run.get("gain"), (int, float)):
            continue
        if not isinstance(run.get("edit"), int) or not 0 < run["edit"] <= TINY_EDIT:
            continue
        band_then = run.get("band") if isinstance(run.get("band"), (int, float)) else 0.0
        if -run["gain"] < max(SURPRISE_BANDS * band_then, SURPRISE_SHARE * float(best_ms or 0.0)):
            continue
        later = stretch[index + 1:]
        looked = any(item.get("action") == "PROBE" and item.get("status") == "passed" for item in later) \
            or any(item in cuts for item in later)
        swept_since = sum(1 for item in later if item.get("rank") in ("tie", "slower", "unconfirmed") and not item.get("same_as"))
        if not looked and swept_since <= SURPRISE_AGE:
            facts["surprise"] = [run.get("exp"), round(-run["gain"], 2), run["edit"]]
        break
    # Settings of an older structure: the banked file was rebuilt (a raise of LARGE_EDIT changed lines or
    # more) and no probe has run since. Settings fit a construction (pass 06: one pipeline setting kept from
    # a probe of the file before a rebuild was worth 1.47 ms twenty minutes later; grids by probe bought 5 ms
    # in another trial and single sweeps of one value nothing).
    facts["grid"] = None
    last_probe = max((index for index, run in enumerate(runs) if run.get("action") == "PROBE" and run.get("status") == "passed"),
                     default=-1)
    rebuilt = [run for run in runs[last_probe + 1:] if run.get("rank") == "best" and (run.get("edit") or 0) >= LARGE_EDIT]
    if rebuilt and not plain(ledger) and len(fresh) >= 4:
        facts["grid"] = [rebuilt[-1].get("exp"), len(rebuilt)]
    # The price of a sweep, from plain sweeps (a tie or a loss, nothing swept twice): the cheapest window of
    # them this run has seen and the newest. A banked file that makes each sweep dearer taxes every later
    # experiment (pass 04: one banked file took a sweep from 20 s to 56 s, 16 of the last 62 minutes, unseen).
    plain_sweeps = [run for run in runs if run.get("rank") in ("tie", "slower") and not run.get("same_as")
                    and isinstance(run.get("sweep_s"), (int, float))]
    facts["price_rise"] = None
    if len(plain_sweeps) >= 2 * PRICE_WINDOW:
        costs = [float(run["sweep_s"]) for run in plain_sweeps]
        windows = [median(costs[at:at + PRICE_WINDOW]) for at in range(len(costs) - PRICE_WINDOW + 1)]
        cheapest, newest_cost = min(windows[:-1]), windows[-1]
        if newest_cost >= PRICE_RISE * cheapest and newest_cost - cheapest >= PRICE_SECONDS:
            since = next((run for run in plain_sweeps if float(run["sweep_s"]) >= 0.5 * (cheapest + newest_cost)
                          and all(float(later["sweep_s"]) >= 0.5 * (cheapest + newest_cost)
                                  for later in plain_sweeps[plain_sweeps.index(run):])), plain_sweeps[-1])
            facts["price_rise"] = [round(cheapest, 0), round(newest_cost, 0), since.get("exp")]
    # The range panel read group by group beside the plain file (PROFILE by=range): the groups on which the
    # file is no faster than the plain file, or far behind its own best group, and whether the reading is of
    # the banked file.
    # The reading that counts is the banked file's own. When the banked file has none, the newest reading of
    # any file stands in, and says so: a file without the slow path that is not banked has repaired nothing.
    readings = ledger.get("ranges") or {}
    own_reading = readings.get(str(ledger["best"].get("sha")))
    held_range = own_reading or ledger.get("range") or None
    facts["range"] = None
    if held_range and held_range.get("parts"):
        ratios = [part for part in held_range["parts"] if isinstance(part.get("speedup"), (int, float))]
        if ratios:
            lead = max(part["speedup"] for part in ratios)
            lag = [part for part in ratios if part["speedup"] < RANGE_FLAT and lead >= RANGE_LEAD]
            earlier = [reading for reading in readings.values() if reading.get("lagged")]
            facts["range"] = {"exp": held_range.get("exp"), "lead": lead,
                              "lag": [[part["label"], part["cases"], part["speedup"]] for part in lag],
                              "of_best": bool(own_reading),
                              "repaired_unbanked": bool(not own_reading and not lag and earlier)}
    # Due only where the panel falls into more than one group: where the built-in list varies every field,
    # the reading by groups is the panel's total and says nothing new.
    facts["range_due"] = (bool(panel_file()) and not plain(ledger) and not held_range
                          and int(ledger.get("range_groups") or 0) >= 2)
    panel = ledger.get("panel") or {}
    now_ms, before_ms = panel.get("ms"), panel.get("before_ms")
    facts["panel_worse"] = ([now_ms, before_ms] if isinstance(now_ms, (int, float)) and isinstance(before_ms, (int, float))
                            and now_ms > (1 + panel_edge(ledger)) * before_ms else None)
    return facts


def panel_edge(ledger: dict[str, Any]) -> float:
    """The least share by which two times of the range panel must differ to count: a fixed floor, and never
    less than a few times the run's own relative spread of one sweep."""
    spread = spread_of(ledger)
    reference = file_time(ledger, ledger["best"].get("sha")) or ledger["best"].get("ms")
    relative = (spread / reference) if spread and isinstance(reference, (int, float)) and reference > 0 else SPREAD_START
    return round(max(PANEL_EDGE, PANEL_SPREADS * relative), 4)


def expectations(places: Places) -> dict[str, int]:
    """The player's record of expectations, as the kernel graded it, read from the journal (the newest action
    is not in it yet). Of the full sweeps of new candidates: how many predictions of `gain` named a sign (a
    band that excludes zero) and how many of those held; how many named none. Of the raises of the banked best
    after the first banking: how many the player had predicted to gain, and how many it had predicted to tie
    or to lose, or had predicted nothing about. A prediction whose band holds zero is graded as held whichever
    way the sweep goes, so it is not counted as an expectation that held."""
    counts = {"signed": 0, "signed_held": 0, "unsigned": 0, "raises": 0, "unforeseen": 0}
    try:
        lines = (places.run / ".assay" / "events.jsonl").read_text().splitlines()
    except OSError:
        return counts
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or not event.get("counts_action"):
            continue
        data = event.get("observation") or {}
        data = data.get("data", data) if isinstance(data, dict) else {}
        last = data.get("last") or {}
        rank = last.get("rank")
        if rank not in ("best", "tie", "slower", "unconfirmed"):
            continue
        sign = 0
        held = False
        centre = None
        for item in event.get("grade") or []:
            name = str(item.get("channel") or item.get("state") or "") if isinstance(item, dict) else ""
            value = item.get("value") if isinstance(item, dict) else None
            if "gain" in name and isinstance(value, (int, float)) and not isinstance(value, bool):
                tol = item.get("tol") if isinstance(item.get("tol"), (int, float)) else 0.0
                sign = 1 if value - tol > 0 else -1 if value + tol < 0 else 0
                held = bool(item.get("ok"))
                centre = float(value)
                break
        if rank == "best":
            # Unforeseen: the number the player wrote was zero or below, or it wrote none. A positive centre
            # with a wide band was a predicted gain (pass 04 counted those as "predicted to tie or to lose",
            # and three readers found the sentence false of its player).
            counts["raises"] += 1
            # (Pass 06: "12 of 12 raises ... or not at all" was eleven times a prediction of `ms` in place of
            # `gain`: a form, not an expectation. A raise with no prediction of gain is not counted.)
            counts["unforeseen"] += 1 if centre is not None and centre <= 0 else 0
        if last.get("again"):
            continue
        if sign:
            counts["signed"] += 1
            counts["signed_held"] += 1 if held else 0
        else:
            counts["unsigned"] += 1
    return counts


def code_lines(data: bytes | None) -> int | None:
    """Lines of code of a file: not blank, not a comment."""
    if data is None:
        return None
    return sum(1 for line in data.decode(errors="replace").splitlines() if line.strip() and not line.strip().startswith("#"))


def plain(ledger: dict[str, Any]) -> bool:
    """Whether the banked file is still a plain first file: nothing of the player's own has been banked. The
    first banking is one by definition; so is any banked file too short to be an implementation."""
    lines = ledger["best"].get("lines")
    return int(ledger.get("improvements") or 0) <= 1 or (isinstance(lines, int) and lines < PLAIN_LINES)


def split_note(ledger: dict[str, Any], edit: Any, gain: Any, band: Any) -> list[str] | None:
    """A candidate a few lines from the banked best that ties it, soon after a raise of several bands: what the
    two files differ in is worth less than the band, so the raise is in what they share. Said in the verdict's
    note, because the comparison is with the NEW banked file and a player that predicted against the old one
    reads the tie backwards (pass 05: a file without one of two new lines tied the new best at 44.30 against
    44.41 ms; the notes then named that line as the one that had won 3.99 ms, and five later placements
    carried the wrong line to the other routines)."""
    if not isinstance(edit, int) or not 0 < edit <= SPLIT_EDIT or not isinstance(band, (int, float)) or band <= 0:
        return None
    runs = ledger["runs"]
    raised = max((index for index, run in enumerate(runs) if run.get("rank") == "best"), default=None)
    if raised is None:
        return None
    won, was = runs[raised].get("gain"), runs[raised].get("band")
    since = sum(1 for run in runs[raised + 1:] if run.get("rank") in ("tie", "slower"))
    if not isinstance(won, (int, float)) or not isinstance(was, (int, float)) or won < SPLIT_BANDS * max(was, 1e-9):
        return None
    if since > SPLIT_SWEEPS:
        return None
    return [f"{edit} line(s) from the NEW best and a tie: not these lines",
            f"exp {runs[raised].get('exp')}'s +{won:.2f} is in what the two files share"]


def expectation_words(seen: dict[str, int]) -> str:
    """The record of expectations in one sentence, said only when it has something to say: raises the player
    did not expect, or signed predictions that held no more often than they missed."""
    raises, unforeseen = int(seen.get("raises") or 0), int(seen.get("unforeseen") or 0)
    signed, held = int(seen.get("signed") or 0), int(seen.get("signed_held") or 0)
    parts = []
    if raises >= 2 and unforeseen >= 1:
        parts.append(f"of the {raises} raises of the best so far, {unforeseen} were candidates whose gain you had "
                     "predicted at zero or below")
    if signed >= 4 and held * 2 <= signed:
        parts.append(f"of your {signed} predictions of gain that named a sign, {held} held")
    if not parts:
        return ""
    return ("Your expectations in this run: " + "; ".join(parts) + ". 'Low prior', 'I expect a tie', 'no mechanism "
            "I can point to' and 'too small' are those same predictions: they close nothing here.")


def open_items(facts: dict[str, Any]) -> list[str]:
    """What the record holds that is named and not measured, each a fact a count established and what one
    would buy to settle it, in the short form the Stop gate's note uses (the status says the same items at
    length, world/pace.py). Every item is one that an action of the player's clears, and every count is one
    that falls when it is served. Pass 05 named five that were neither: the by-routine placements (the count
    rose as it was worked: 24, 39, 57 in one trial), the range panel "slower than the file it replaced" (23
    notes of one trial, on a panel that is one group), a file "with no slow group" that was the banked file's
    own predecessor, a first build that had long been rebuilt, and a rise of the price of a sweep that was
    which routine the newest candidates had edited. The range items are gone with the reading that fed them:
    both masked files of pass 05 ended with no slow group and were graded no better for it."""
    items: list[str] = []
    parts = facts.get("parts")
    if parts and parts[0] == "over":
        items.append(
            f"your {parts[4]} cuts of single parts sum to {parts[1]} ms, and the banked time minus the floor leaves "
            f"only {parts[2]} ms of work: the floor (exp {parts[3]}) is not your file with all of its routines out, "
            "or two cuts removed the same work. Take every routine of the banked file out at once, and nothing "
            "else: that sweep is the floor, and the account starts from it")
    elif parts and parts[0] == "under":
        items.append(
            f"your {parts[4]} cuts of single parts sum to {parts[1]} ms of the {parts[2]} ms of work above the floor: "
            f"{parts[3]} ms is in none of them. That remainder is a part like the others, and here it is not the "
            "smallest: what runs once per call outside your routines (setup, small launches, library calls, copies). "
            "Take it out too (a copy that skips it), predict the cut, and read it line by line before the next "
            "edit of a routine")
    account = facts.get("account")
    if account and not parts:
        raises, cut_exp = account
        items.append(
            (f"the parts of your file were last taken out at exp {cut_exp}, {raises} raises of the best ago: the "
             "account is of an older file" if cut_exp else
             "no routine of your own file has been taken out yet, so where its time goes is a guess")
            + ". On a copy of the banked file: all routines out at once (the floor), then each routine out once "
            "(`last.cut_ms`, seconds each). The parts should add up to the banked time minus the floor; what is "
            "left over is a part too")
    surprise = facts.get("surprise")
    if surprise:
        items.append(
            f"exp {surprise[0]} changed {surprise[2]} line(s) and lost {surprise[1]} ms, and nothing has looked at why: "
            "that line is one the routine's speed hangs on. One PROBE of that routine with the line and without "
            "it, or the part taken out both ways, before the next edit; a revert and a cause under Assumed "
            "learn nothing from it")
    grid = facts.get("grid")
    if grid:
        items.append(
            f"the banked file was rebuilt at exp {grid[0]} and no PROBE has run since: its settings were chosen for "
            "the file before. One PROBE that times a grid over two settings of the rebuilt routine on the three "
            "shapes that hold most of the sweep (`kcases`), run twice; MEASURE only a cell that wins on two shapes")
    if facts.get("leans"):
        items.append(
            f"{len(facts['leans'])} candidates since the best moved tied with a gain above zero "
            f"({', '.join(facts['leans'])}) and no file was built on them: put the ones that touch different lines "
            "into one file and MEASURE it once, or MEASURE one of them again (a file's band narrows with every "
            "sweep of it)")
    if facts.get("orphans"):
        count = int(facts.get("orphan_count") or len(facts["orphans"]))
        items.append(
            f"{count} first build(s) of a construction lost by little and no later file was built on them (newest: "
            f"{', '.join(facts['orphans'])}): a second build changes what the first one's loss pointed at, it "
            "is not the same build again")
    return items


def hold_note(ledger: dict[str, Any], seen: dict[str, int] | None = None) -> str:
    """What the Stop gate says while it holds a session: the record's own
    facts, and what the minutes left are for. It names no number of blocks,
    nothing that ends a session, no kind of candidate to write, and no clock
    reading (the gate prints the live clock itself). It has two forms. While
    the banked file is a plain one: write your own. After that, always the
    same order of things: what you have named and not measured is measured,
    whatever you expect of it; what the record itself names as open comes
    next; and when both are empty the next step is a list made by
    enumeration, which is work and not the end of a turn. Pass 03's third
    form ("do not invent one to have one") is gone: it was quoted back as
    the reason to stop in every trial. Pass 04's standing list ("every
    setting of every part, two at a time; ...") is gone too: it was
    answered with 16 to 21 single sweeps of one setting a trial, none of
    which raised the best, and the list is now a lens that `kstart next`
    hands out. Pass 05's last step ("run `kstart next`: it hands you a way of
    reading that this run has not used yet") was taken as the answer to a
    block: 18 to 31 hand-outs a trial, the whole rotation four to six times,
    one to four candidates a reading. A reading is now in hand until the
    record shows it was worked (bin/kstart), and the note says so. The price
    line is gone from the note (it fired on nothing in three trials and was
    in 15 to 26 notes of each)."""
    facts = ledger.get("trail")
    best = ledger["best"]
    if not facts:
        return ("Nothing confirmed is banked yet: the first thing to buy is a full sweep of a plain correct file "
                "(MEASURE cases=all).")
    sweep_s = (ledger.get("price") or {}).get("sweep_s")
    price = f"{float(sweep_s):.0f} s" if sweep_s else "seconds"
    wrote = facts.get("write_min")
    pace = (f"; your {wrote[1]} candidates of {LARGE_EDIT} changed lines or more took a median of {wrote[0]} min each "
            "from the action before to their own sweep, and that, not an estimate, is the price of a build"
            if wrote else "; writing a candidate is a minute or two, and a failed build leaves the banked best where it is")
    parts = [
        f"The record, read by code: the banked best is {best.get('ms')} ms (exp {facts['since_exp']}, banked at "
        f"minute {facts.get('moved_min')} of the run); new candidates swept since then: {facts['candidates']}. "
        f"A full sweep costs {price} here{pace}."
    ]
    if plain(ledger):
        lines = best.get("lines")
        size = f"{lines} lines of code" if isinstance(lines, int) else "a few lines"
        own = facts.get("own")
        if own and isinstance(best.get("ms"), (int, float)):
            # The player has an implementation of its own in the record and it has not passed the plain file
            # yet: the note is about that version, measured against its own first sweep.
            behind = round(own["ms"] - best["ms"], 2)
            came = (f" (down from {own['first_ms']} ms at its first sweep, over {own['swept']} versions)"
                    if own["swept"] > 1 and own["first_ms"] > own["ms"] else "")
            parts.append(
                f"The banked file is {size}, calls into library routines. Your own implementation is in the record: "
                f"its fastest version is exp {own['exp']} at {own['ms']} ms{came}, {behind} ms behind the banked "
                "time. That is the file to work on, and its measure is its own earlier sweep, not the library's "
                "time: it is banked the moment it ties or passes the banked file. Remove before you tune: read its "
                "most expensive loop line by line for work that is not needed there (and what runs once per call), "
                "then its settings, two at a time. A variant of the library calls, or a measurement in place of "
                "the next version of your own file, is not an answer to this message."
            )
            if own["swept"] >= OWN_VERSIONS and own["ms"] > OWN_FAR * best["ms"]:
                # Several versions and still far behind: the distance is the construction's, not a setting's.
                parts.append(
                    f"After {own['swept']} versions it is still more than {OWN_FAR:g} times the banked time: a gap "
                    "of that size belongs to the kind of routine the file is built from, not to a setting. `kmenu` "
                    "lists what the task's language admits and this run never used, group by group: read what "
                    "those groups are for, and write the forward and the backward at that level."
                )
            return " ".join(parts)
        parts.append(
            f"The banked file is {size}: calls into library routines, not yet the routines of your own that the "
            "statement asks you to implement (the forward and the backward, written by you). The next thing to do "
            "is to write that design into work/candidate.py now and MEASURE it. A measurement, a split, a probe "
            "or one more variant of the library calls in place of that build is not an answer to this message. A "
            "first version of your own that loses is not a verdict: read its most expensive loop line by line for "
            "work that is not needed there, before you touch a setting."
        )
        return " ".join(parts)
    steps = [
        "whatever you have named and not measured (in your last message, in the notes' Plan, in a list in "
        "work/), whatever you expect of it: build it and MEASURE it; only its sweep in `ktried` closes it"
    ]
    # The open items the record names: two at a time, turning with the record so that one that cannot be
    # settled does not stand in front of the others for the rest of the run. Each is cleared by an action.
    opened = open_items(facts)
    if opened:
        turn = (int(facts.get("candidates") or 0) // 4) % len(opened)
        steps += (opened[turn:] + opened[:turn])[:OPEN_SAID]
    steps.append(
        "`kstart`: it names the reading in hand, if one is, and what the record still lacks for it; when it "
        "names none, the status's OPEN line and the notes' Plan are the list")
    parts.append("Next, in this order: " + "; ".join(f"({number}) {step}" for number, step in enumerate(steps, 1)) + ".")
    return " ".join(parts)


def write_hold(places: Places, ledger: dict[str, Any]) -> None:
    """The file the Stop gate reads under a hold: a count of work that rises
    only when the banked best is raised, and the note above."""
    try:
        write_json(places.hold, {"work": int(ledger.get("work") or 0),
                                 "note": hold_note(ledger, expectations(places))})
    except OSError:
        pass


# --- setup and observe --------------------------------------------------------------


def setup(places: Places) -> None:
    places.state.mkdir(parents=True, exist_ok=True)
    places.experiments.mkdir(parents=True, exist_ok=True)
    if not places.starter.is_file() and SUBMISSION.is_file():
        shutil.copyfile(SUBMISSION, places.starter)
    if not places.started.is_file():
        places.started.write_text(f"{now():.0f}\n")
    cases = builtin_cases()
    if cases is not None:
        write_json(places.run / "builtin_cases.json", [{"index": index, **case} for index, case in enumerate(cases)])
    # The range panel is no secret: the player reads it beside the built-in list (`kcases`), times its own
    # file on it (`MEASURE cases=range`) and may copy cases from it into lists of its own.
    panel = read_json(panel_file()) if panel_file() is not None else None
    if isinstance(panel, list):
        write_json(places.run / "range_cases.json", panel)
    scale = read_json(scale_file()) if scale_file() is not None else None
    if isinstance(scale, list):
        write_json(places.run / "scale_cases.json", scale)
    refresh_mirror(places)
    ledger = load_ledger(places)
    write_runs(places, ledger)
    write_hold(places, ledger)


def builtin_cases() -> list[dict[str, Any]] | None:
    """The task's built-in case list, as its own tool selects from it: asked of
    the tool's own module, never rebuilt here."""
    code = (
        "import json,sys\n"
        "from pathlib import Path\n"
        "try:\n"
        "    from practice_cases import default_cases\n"
        "    cases = default_cases()\n"
        "except Exception:\n"
        "    from practice_cases import read_cases\n"
        "    contract = json.loads(Path(sys.argv[1]).read_text())\n"
        "    cases = read_cases(Path(sys.argv[1]).with_name('practice_cases.json'), contract['operation'])\n"
        "print(json.dumps(list(cases)))\n"
    )
    try:
        done = subprocess.run(
            [TASK_PYTHON, "-c", code, str(CONTRACT)], capture_output=True, text=True, timeout=120,
            env=tool_environment(), cwd=str(RUNTIME), check=False,
        )
        cases = json.loads(done.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return cases if isinstance(cases, list) else None


def minutes_left() -> float | None:
    end = hard_end()
    return None if end is None else round(max(0.0, end - now()) / 60, 1)


def clock(places: Places) -> dict[str, Any]:
    """The clock's fixed facts: when runs stop, and how long the run is. They
    never go stale, so they are the only clock readings of the observation
    outside `last` (which is dated by its run)."""
    end = hard_end()
    try:
        started = float(places.started.read_text().strip())
    except (OSError, ValueError):
        started = now()
    if end is None:
        return {"runs_stop_utc": None, "min_total": None}
    return {
        "runs_stop_utc": time.strftime("%H:%M:%S", time.gmtime(end)),
        "min_total": round(max(0.0, end - started) / 60, 1),
    }


def observe(places: Places) -> dict[str, Any]:
    """The observation. The receipt shows 48 lines of it and 60 characters of
    a changed value, so it stays small: the banked best, the last run with its
    verdict and its error, and the clock's fixed facts. Status shows the
    observation of the last paid action, so nothing in it pretends to be live:
    the minutes left and the file's hash are readings of the last run
    (`last.min_left`, `last.is_best`). The live clock is the pace module's
    line in the status, and the command kclock. The whole history is the file
    runs.tsv in the run directory."""
    ledger = load_ledger(places)
    observation = {
        "best": ledger["best"],
        "clock": clock(places),
        "improvements": int(ledger["improvements"]),
        "last": ledger["last"],
        "price": ledger["price"],
    }
    # The status shows 48 lines of the observation, so what the player does not predict against is kept to
    # one line: the spread beside the prices, the range panel's times beside the banked best, and the trail
    # since the best moved as one line of JSON, which the pace module reads and says in words.
    observation["price"] = {**ledger["price"], "spread_ms": spread_of(ledger)}
    if int(ledger["best"].get("tier") or 0) == 3:
        observation["best"] = {**ledger["best"], "sweeps": sweeps_of(ledger, ledger["best"].get("sha")),
                               "plain": plain(ledger),
                               "panel_ms": (ledger.get("panel") or {}).get("ms"),
                               "panel_before": (ledger.get("panel") or {}).get("before_ms")}
    if ledger.get("trail"):
        observation["trail"] = json.dumps({**ledger["trail"], "expect": ledger.get("expect") or {}},
                                          sort_keys=True, separators=(",", ":"))
    # The split of the sweep and the readings of the newest probe stay in the
    # observation once they exist, dated by their run.
    # Each is dated: a split or a reading taken before the banked best last changed is of an older file, and
    # it says so in its first line (pass 03: a split from minute 12 stood in the status as "the newest
    # profile" for a hundred minutes, and the readings of an older probe were read as a failed probe's).
    banked_exp = str(ledger["best"].get("exp") or "")
    for key in ("profile", "probe", "range"):
        held = ledger.get(key)
        if not held:
            continue
        if key == "range":
            held = {name: held.get(name) for name in ("exp", "total_ms", "plain_exp", "low", "high", "lines")}
        taken = str(held.get("exp") or "")
        if banked_exp and taken and taken < banked_exp and int(ledger["best"].get("tier") or 0) == 3:
            held = {"of": f"exp {taken}: OLDER than the banked best (exp {banked_exp}); not a reading of it", **held}
        observation[key] = held
    return observation


RUN_COLUMNS = ("exp", "min", "action", "cases", "sha", "status", "ms", "ms2", "gain", "band", "rank", "same_as", "near", "nrmse", "gib",
               "seconds", "edit", "novel", "lines", "banked", "raw_ms", "note")


def write_runs(places: Places, ledger: dict[str, Any]) -> None:
    """Every run so far as one table the player can read: runs.tsv."""
    lines = ["\t".join(RUN_COLUMNS)]
    for run in ledger["runs"]:
        lines.append("\t".join("" if run.get(key) is None else str(run.get(key)) for key in RUN_COLUMNS))
    try:
        (places.run / "runs.tsv").write_text("\n".join(lines) + "\n")
    except OSError:
        pass


# --- the paid actions ------------------------------------------------------------------


VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "task-python"
_VENDOR_NEEDED: bool | None = None


def vendor_needed() -> bool:
    """Whether the task's interpreter lacks `packaging`, which the tool's own
    imports need (vendor/README.md). Asked of that interpreter, once a process."""
    global _VENDOR_NEEDED
    if _VENDOR_NEEDED is None:
        try:
            done = subprocess.run(
                [TASK_PYTHON, "-c", "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('packaging') else 7)"],
                capture_output=True, timeout=60, check=False, env={"PATH": os.environ.get("PATH", "")},
            )
            _VENDOR_NEEDED = done.returncode == 7
        except (OSError, subprocess.TimeoutExpired):
            _VENDOR_NEEDED = False
    return _VENDOR_NEEDED


def tool_environment() -> dict[str, str]:
    env = dict(os.environ)
    # The task's own module path, and after it the vendored `packaging`, only
    # when the task's interpreter has none of its own.
    env["PYTHONPATH"] = str(RUNTIME) + (os.pathsep + str(VENDOR) if VENDOR.is_dir() and vendor_needed() else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    for name in ("ASSAY", "ASSAY_PYTHON", "ASSAY_OWNER_TOKEN_FILE", "PYTHONPYCACHEPREFIX", "CLAUDE_CODE_OAUTH_TOKEN"):
        env.pop(name, None)
    return env


def static_check(candidate: Path) -> str | None:
    """The task's own source check, run before anything is spent on the GPU:
    None when the file passes, else the validator's one-line reason."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "import ast\n"
        "from restricted import validate\n"
        "try:\n"
        "    validate(Path(sys.argv[1]).read_text(), ['run'])\n"
        "except SyntaxError as error:\n"
        "    print(f'SyntaxError: {error.msg} (line {error.lineno})'); sys.exit(3)\n"
        "except Exception as error:\n"
        "    print(f'{type(error).__name__}: {error}'); sys.exit(3)\n"
        "print('ok')\n"
    )
    try:
        done = subprocess.run(
            [TASK_PYTHON, "-c", code, str(candidate)], capture_output=True, text=True, timeout=120,
            env=tool_environment(), cwd=str(candidate.parent), check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"the source check did not run: {error}"
    if done.returncode == 0:
        return None
    lines = [line for line in (done.stdout + done.stderr).strip().splitlines() if line.strip()]
    return (lines[-1] if lines else f"the source check exited {done.returncode}")[:400]


def run_tool(argv: list[str], cwd: Path, seconds: float) -> tuple[int | None, str]:
    """The task's tool, in its own process group, killed whole when it runs
    past its own budget plus a grace."""
    with (cwd / "tool.stdout").open("w") as out:
        process = subprocess.Popen(
            argv, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
            env=tool_environment(), start_new_session=True,
        )
        try:
            code: int | None = process.wait(timeout=seconds + 45)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            process.wait()
    try:
        text = (cwd / "tool.stdout").read_text(errors="replace")
    except OSError:
        text = ""
    return code, text


def error_lines(out: Path, tool_text: str, first: str | None = None) -> list[str]:
    """What failed, from the tool's own logs: the last lines of the first log
    that says something, under the first failing case when the report names one."""
    found: list[str] = []
    for name, text in (("check.log", None), ("worker.log", None), ("tool", tool_text)):
        if text is None:
            try:
                text = (out / name).read_text(errors="replace")
            except OSError:
                continue
        lines = [line.rstrip() for line in text.strip().splitlines()
                 if line.strip() and not line.lstrip().startswith('{"event"')]
        if lines:
            found = [f"[{name}]"] + lines[-(ERROR_LINES - 1 - (1 if first else 0)):]
            break
    if first:
        found = [first] + found
    if not found:
        found = ["the tool wrote no log"]
    return [line[:ERROR_WIDTH] for line in found][:ERROR_LINES + 1]


def correctness(out: Path) -> tuple[float | None, int | None, str | None]:
    """(worst NRMSE over every case and output, failing case count, first failure) from the tool's report."""
    report = read_json(out / "correctness.json")
    cases = report.get("cases") if isinstance(report, dict) else None
    if not isinstance(cases, list):
        return None, None, None
    worst: float | None = None
    failed = 0
    first: str | None = None
    for case in cases:
        if not isinstance(case, dict):
            continue
        # The tasks' tools name the per-output errors `nrmse` or `nrmse_vs_reference`.
        errors: dict[str, Any] = {}
        for key, value in case.items():
            if str(key).startswith("nrmse") and isinstance(value, dict):
                errors.update(value)
        for value in errors.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                worst = float(value) if worst is None else max(worst, float(value))
        if case.get("passed") is False:
            failed += 1
            if first is None:
                shape = case.get("case")
                first = f"case {case.get('index')} {json.dumps(shape, sort_keys=True) if shape else ''}: {case.get('error')}; nrmse {json.dumps(errors)}"
    return worst, failed, first


def record(places: Places, ledger: dict[str, Any], entry: dict[str, Any], action: str, spec: str, sha: str | None,
           banked: bool, note: str | None = None) -> None:
    ledger["last"] = entry
    try:
        minute = round((now() - float(places.started.read_text().strip())) / 60, 1)
    except (OSError, ValueError):
        minute = None
    ledger["runs"].append({
        "exp": entry["exp"], "min": minute, "at": round(now(), 1), "action": action, "cases": spec, "sha": sha,
        "status": entry["status"], "ms": entry["ms"], "ms2": entry.get("ms2"), "gain": entry.get("gain"),
        "rank": entry.get("rank"), "same_as": entry.get("same_as"), "nrmse": entry["nrmse"], "gib": entry["gib"],
        "seconds": entry["seconds"], "edit": entry.get("edit"), "novel": entry.get("novel"),
        "banked": banked, "raw_ms": entry.get("raw_ms"), "band": entry.get("band"), "near": entry.get("near"),
        "lines": entry.get("lines"), "note": note, "sweep_s": entry.get("sweep_s"), "cut_ms": entry.get("cut_ms"),
    })
    # What the Stop gate counts as work (hold.json). A raise of the banked best always. And, while the
    # session is young, every new measurement: a session is not ended in the middle of its work for want of
    # a raise. Pass 06 counted raises alone, and on a plateau every session was released after its third
    # stop: sessions of two to nine minutes from the first release on (ten to fourteen a trial), each
    # re-reading 70 thousand characters, relearning the commands and losing why the last build had lost
    # (one stored-intermediate design was rebuilt three times and one tile width five times by sessions that
    # could not see the first). Three stops in a row with nothing bought between them still end a session.
    # A new measurement: a run of a file, a selection or a script that this run had not made before. A build
    # that failed or was refused by the source check is one too (the first smoke of this pass released two
    # sessions in the middle of repairing a file, because only runs that passed were counted); the same file
    # sent again to the same action is not, and neither is an action the world refused before any run.
    made = {(run.get("action"), run.get("cases"), run.get("sha")) for run in ledger["runs"][:-1]}
    fresh_work = (entry.get("status") in ("passed", "failed", "unconfirmed", "source_rejected", "timed_out")
                  and (action == "PROBE" or (action, spec, sha) not in made))
    age = session_minutes(places)
    if fresh_work and age is not None and age < KEEP_MINUTES and not banked_raise(entry):
        ledger["work"] = int(ledger.get("work") or 0) + 1
    entry.pop("same_as", None)
    entry.pop("near", None)
    entry.pop("lines", None)
    entry.pop("sweep_s", None)
    if "range_groups" not in ledger:
        try:
            panel_path = panel_file()
            ledger["range_groups"] = len(range_groups(read_json(places.run / "builtin_cases.json") or [],
                                                      read_json(panel_path) or [])) if panel_path else 0
        except Exception:
            ledger["range_groups"] = 0
    ledger["trail"] = trail(ledger, case_fields(places), coverage_count(places))
    ledger["expect"] = expectations(places)
    write_json(places.ledger, ledger)
    write_runs(places, ledger)
    write_hold(places, ledger)


def banked_raise(entry: dict[str, Any]) -> bool:
    """Whether this action raised the banked best (its work was counted where it was banked)."""
    return entry.get("rank") in ("best", "first") and bool(entry.get("is_best"))


def session_minutes(places: Places) -> float | None:
    """How long the running session has run: since the newest ended session of the runner's ledger ended,
    else since the run began. None when neither can be read."""
    started: float | None = None
    place = os.environ.get("KW_SESSIONS_DIR")
    if place:
        value = read_json(Path(place) / "sessions.json")
        if isinstance(value, list) and value and isinstance(value[-1], dict):
            stamp = value[-1].get("ended")
            try:
                from datetime import datetime
                started = datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
            except (TypeError, ValueError):
                started = None
    if started is None:
        try:
            started = float(places.started.read_text().strip())
        except (OSError, ValueError):
            return None
    return max(0.0, now() - started) / 60.0


def coverage_count(places: Places) -> dict[str, int] | None:
    """The coverage ledger's count (world/menu.py): names the task's language admits that no file of the run
    used. None when the module or the task's language file cannot be read: the trail then says nothing of it."""
    try:
        import menu
        return menu.count(places.run, RUNTIME)
    except Exception:
        return None


def case_fields(places: Places) -> list[str]:
    """The numeric fields of the built-in case list: what PROFILE can split the sweep by."""
    cases = read_json(places.run / "builtin_cases.json")
    if not isinstance(cases, list) or not cases or not isinstance(cases[0], dict):
        return []
    return sorted(
        key for key in cases[0]
        if key not in ("index", "seed") and all(isinstance(case.get(key), (int, float)) and not isinstance(case.get(key), bool) for case in cases)
    )


def blank_entry(places: Places, ledger: dict[str, Any], action: str, spec: str, sha: str | None, exp: str | None,
                started: float, data: bytes | None = None) -> dict[str, Any]:
    """The `last` block of an action, before its result is known."""
    return {
        "exp": exp, "run": f"{action} {spec} cand {sha}"[:VERDICT_WIDTH], "status": "none", "passed": False,
        "ms": None, "ms2": None, "nrmse": None, "gib": None, "seconds": round(now() - started, 1),
        "verdict": "", "error": None, "min_left": minutes_left(),
        "is_best": bool(sha) and sha == ledger["best"].get("sha"),
        "gain": None, "band": None, "rank": None, "confirmed": None, "edit": edit_distance(places, data),
        "panel_ms": None, "note": None, "note2": None, "again": None, "novel": None, "raw_ms": None, "cut_ms": None,
    }


def refuse(places: Places, ledger: dict[str, Any], action: str, spec: str, sha: str | None, status: str,
           verdict: str, lines: list[str], started: float, exp: str | None = None) -> dict[str, Any]:
    entry = blank_entry(places, ledger, action, spec, sha, exp, started)
    entry.update(status=status, verdict=verdict[:VERDICT_WIDTH],
                 error=[line[:ERROR_WIDTH] for line in lines][:ERROR_LINES + 1])
    record(places, ledger, entry, action, spec, sha, False)
    return {"status": "refused", "detail": f"{action} {spec}: {verdict}: {' '.join(lines)}"[:DETAIL_WIDTH]}


def seconds_left(started: float | None = None) -> float | None:
    """The seconds in which a tool run may still end: what the clock leaves,
    and, inside an action that began at `started`, what the action's own
    limit leaves. None with no clock and no action."""
    end = hard_end()
    limits = []
    if end is not None:
        limits.append(end - now() - 15)
    if started is not None:
        limits.append(ACTION_SECONDS - (now() - started) - 30)
    return min(limits) if limits else None


def new_experiment(places: Places, data: bytes) -> tuple[str, Path]:
    number = len(list(places.experiments.glob("[0-9][0-9][0-9]"))) + 1
    exp = f"{number:03d}"
    directory = places.experiments / exp
    directory.mkdir(parents=True)
    write_bytes(directory / CANDIDATE, data)
    return exp, directory


def sweep(directory: Path, selection: list[str], seed: str, seconds: float, timed: bool) -> dict[str, Any]:
    """One run of the task's tool on the file at the graded path, in its own
    directory: what the tool said, as readings. The caller has put the
    candidate at the graded path and takes it away again."""
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "out"
    argv = [TASK_PYTHON, str(TOOL), "--seconds", f"{seconds:.0f}", "--seed", seed, "--out", str(out), *selection]
    if not timed:
        argv.append("--correctness-only")
    began = now()
    code, tool_text = run_tool(argv, directory, seconds)
    summary = read_json(out / "summary.json")
    if not isinstance(summary, dict):
        summary = {}
    for leftover in out.glob("*.safetensors") if out.is_dir() else []:
        try:
            leftover.unlink()
        except OSError:
            pass
    worst, failed_cases, first_failure = correctness(out)
    passed = code == 0 and summary.get("correctness_passed") is True and summary.get("all_requested_completed") is True
    timed_out = code is None or bool(summary.get("timed_out"))
    peak = summary.get("peak_allocated_bytes")
    if passed:
        error = None
    elif timed_out:
        error = [f"the tool's budget of {seconds:.0f} s ran out before it finished; nothing was measured"]
        error += error_lines(out, tool_text)[: ERROR_LINES - 1]
    else:
        error = error_lines(out, tool_text, first_failure)
    return {
        "passed": passed, "timed_out": timed_out and not passed,
        "ms": rounded(summary.get("sweep_ms"), 2) if passed and timed else None,
        # The tool times the sweep before it checks it: the time of a run that failed its check is a reading
        # of what that (wrong) file costs, never a result.
        "raw_ms": rounded(summary.get("sweep_ms"), 2) if timed and not passed and not (code is None or summary.get("timed_out")) else None,
        "gib": round(peak / 1024**3, 2) if isinstance(peak, (int, float)) and not isinstance(peak, bool) else None,
        "nrmse": worst, "failed_cases": failed_cases, "count": summary.get("case_count"),
        "error": error, "seconds": round(now() - began, 1),
    }


def tolerance() -> float | None:
    """The task's NRMSE limit: the task's own environment variable, else the
    runtime's policy file. None when neither can be read."""
    raw: Any = os.environ.get("KERNEL_NRMSE_TOLERANCE")
    if raw is None:
        policy = read_json(RUNTIME / "numerical_policy.json")
        raw = policy.get("KERNEL_NRMSE_TOLERANCE") if isinstance(policy, dict) else None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if 0 < value < 1 else None


def panel_file() -> Path | None:
    """The task's range panel: a second sample of the range the task's
    statement supports, made of what the built-in list does not hold. A task
    without one is confirmed by the second seed alone."""
    path = PANELS / f"{TASK}.json"
    return path if path.is_file() else None


def scale_file() -> Path | None:
    """The task's scale list: one or two cases at the joint corner of the statement's range (the longest
    length together with more batches and heads than any case the built-in list or the panel holds). A file
    of the player's own is checked on it, untimed, before it is banked: what a construction allocates and
    how wide its indices must be are laws of the input's size, and no case of a list whose largest input is
    its most common one can show where such a law breaks. A task whose built-in list already holds its
    joint corner has no scale list."""
    path = PANELS / f"{TASK}.scale.json"
    return path if path.is_file() else None


SCALE_OWN_FAULTS = ("out of memory", "outofmemory", "memory cap", "device-side assert", "illegal memory access",
                    "cuda error", "nonfinite", "index out of", "out of bounds")
SCALE_SECONDS = 90.0       # a scale run that takes longer than this is not asked again in the run


def scale_outcome(result: dict[str, Any], out: Path) -> str:
    """How an untimed run of the scale list ended: 'passed'; 'failed'; or 'unchecked'. It is 'failed' only
    when the failure is the candidate's own beyond doubt: the tool's report says its outputs are wrong, or
    its own process ran out of the statement's memory or broke on the device. Anything else (the reference
    could not be evaluated beside it, a timeout, a failure with no cause in the logs) is 'unchecked' and
    refuses nothing: a check that the tool cannot make must never be what keeps a file from being banked."""
    if result.get("passed"):
        return "passed"
    report = read_json(out / "correctness.json")
    if isinstance(report, dict) and report.get("correctness_passed") is False:
        return "failed"
    if result.get("timed_out") or (out / "execution.json").is_file():
        return "unchecked"
    try:
        said = (out / "worker.log").read_text(errors="replace").lower()
    except OSError:
        said = ""
    return "failed" if any(word in said for word in SCALE_OWN_FAULTS) else "unchecked"


def act_tool(places: Places, action: str, params: dict[str, Any]) -> dict[str, Any]:
    """CHECK and MEASURE: the task's tool on the working file."""
    started = now()
    ledger = load_ledger(places)
    spec = str(params.get("cases", "")).strip()
    wanted = int(params.get("seconds", 0) or 0)
    candidate = places.workdir / CANDIDATE
    data = candidate.read_bytes() if candidate.is_file() else None
    sha = sha_of(data) if data is not None else None

    match = SPEC.match(spec)
    if not match:
        return refuse(places, ledger, action, spec, sha, "bad_cases", "REFUSED: cases is not a case selection",
                      [SPEC_HELP], started)
    left = seconds_left()
    if left is not None and left < MIN_TOOL_SECONDS:
        return refuse(places, ledger, action, spec, sha, "clock_over", "REFUSED: the clock is over",
                      ["no time is left for another tool run; the banked best is what will be graded"], started)
    if data is None:
        return refuse(places, ledger, action, spec, sha, "no_candidate", "REFUSED: no work/candidate.py",
                      ["work/candidate.py is not there"], started)
    if len(data) > MAX_SOURCE_BYTES:
        return refuse(places, ledger, action, spec, sha, "source_rejected", "REFUSED: source too large",
                      ["the source exceeds 256 KiB"], started)
    if match.group("file") and not (places.workdir / match.group("file")).is_file():
        return refuse(places, ledger, action, spec, sha, "bad_cases", "REFUSED: the case file is not there",
                      [f"work/{match.group('file')} is not there"], started)
    scaled = bool(match.group("scale"))
    if scaled and scale_file() is None:
        return refuse(places, ledger, action, spec, sha, "bad_cases", "REFUSED: this task has no scale list",
                      ["the built-in list of this task already holds the largest size the statement supports"], started)
    ranged = bool(match.group("range"))
    if ranged and panel_file() is None:
        return refuse(places, ledger, action, spec, sha, "bad_cases", "REFUSED: this task has no range panel",
                      ["there is no range panel for this task: time a case list of your own (cases=file:NAME.json)"], started)

    exp, directory = new_experiment(places, data)
    reason = static_check(directory / CANDIDATE)
    if reason is not None:
        (directory / "source_check.txt").write_text(reason + "\n")
        return refuse(places, ledger, action, spec, sha, "source_rejected",
                      "REFUSED by the task's source check: read last.error",
                      ["the task's source check refused work/candidate.py before anything ran:", reason],
                      started, exp)

    seconds = float(wanted) if left is None else min(float(wanted), left)
    seed = match.group("seed") or (PANEL_SEED if ranged or scaled else MAIN_SEED)
    selection: list[str] = []
    if scaled:
        shutil.copyfile(scale_file() or "", directory / "cases.json")
        selection = ["--cases", str(directory / "cases.json")]
    elif ranged:
        shutil.copyfile(panel_file() or "", directory / "cases.json")
        selection = ["--cases", str(directory / "cases.json")]
    elif match.group("count"):
        selection = ["--count", match.group("count")]
    elif match.group("idx"):
        selection = ["--indices", match.group("idx")]
    elif match.group("file"):
        shutil.copyfile(places.workdir / match.group("file"), directory / "cases.json")
        selection = ["--cases", str(directory / "cases.json")]

    entry = blank_entry(places, ledger, action, spec, sha, exp, started, data)
    best = ledger["best"]
    before = dict(best)
    held = int(best.get("tier") or 0) == 3
    is_best = held and sha == best.get("sha")
    # The earlier full sweeps of this very file: a repeat is a sample, and the player is told it is one.
    earlier = [run["exp"] for run in ledger["runs"]
               if run.get("sha") == sha and run.get("rank") and run.get("ms") is not None]
    novel, parent = novelty(places, ledger, data, sha) if not earlier else (0, earlier[0])
    contract = read_json(CONTRACT, {})
    second: dict[str, Any] | None = None
    panel: dict[str, Any] | None = None
    beside: dict[str, Any] | None = None
    again: dict[str, Any] | None = None
    scale: dict[str, Any] | None = None       # the untimed check at the joint corner of the statement's range
    scale_state: str | None = None
    scale_due = False
    precheck_failed = False  # the range panel's untimed check refused a first own file before its confirmation
    scale_first = False      # the scale list ran as a reading on a file that was not being confirmed
    stands = True            # whether a provisional gain still stands after the second sweep at the main seed
    retry: dict[str, Any] | None = None       # the second sweep of a first sweep that landed near the band's edge
    by_range = False         # a tie on the sweep that is faster on the range panel than the banked best
    by_own = False           # an implementation of the player's own that ties the plain file it would replace
    range_loss: tuple[float, float] | None = None   # a gain refused for a gross loss on the range panel
    range_best: dict[str, Any] | None = None  # cases=range: the banked best timed on the panel beside the file
    edge = panel_edge(ledger)
    known = (ledger.get("ranged") or {}).get(sha or "") or {}
    faster_known = (
        known.get("best_sha") == best.get("sha") and isinstance(known.get("ms"), (int, float))
        and isinstance(known.get("best_ms"), (int, float)) and known["best_ms"] - known["ms"] > edge * known["best_ms"]
    )
    best_panel_ms: float | None = None
    restored = "in place"
    full = provisional = False
    gain: float | None = None
    band: float | None = None
    # The tool reads the graded path alone: the candidate goes there for the
    # action's runs, and the banked best goes back whatever happens.
    try:
        write_bytes(SUBMISSION, data)
        first = sweep(directory, selection, seed, seconds, action == "MEASURE")
        if ranged and action == "MEASURE" and first["passed"] and first["ms"] is not None and held and not is_best \
                and places.best.is_file() and seconds_left(started) >= MIN_TOOL_SECONDS:
            # cases=range: the banked best is timed on the same panel in the same action, so that the two
            # times are of the same minute. A reading: it ranks nothing by itself. A file that then ties on
            # the built-in sweep and was faster here is banked there (NEW BEST by range).
            write_bytes(SUBMISSION, places.best.read_bytes())
            (directory / "range-best").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory / "cases.json", directory / "range-best" / "cases.json")
            range_best = sweep(directory / "range-best", ["--cases", str(directory / "range-best" / "cases.json")],
                               seed, min(seconds, seconds_left(started)), True)
            write_bytes(SUBMISSION, data)
            if range_best["passed"] and range_best["ms"] is not None and sha:
                ledger.setdefault("ranged", {})[sha] = {"ms": first["ms"], "best_ms": range_best["ms"],
                                                        "best_sha": best.get("sha"), "exp": exp}
        full = (
            action == "MEASURE" and bool(match.group("all")) and seed == MAIN_SEED and isinstance(contract, dict)
            and first["count"] == contract.get("workloads")
        )
        if first["passed"] and full and first["ms"] is not None:
            add_sample(ledger, sha, MAIN_SEED, first["ms"])
            if not held:
                provisional = True
            elif is_best:
                earlier_main = (ledger["samples"].get(sha) or {}).get(MAIN_SEED) or []
                if len(earlier_main) > 1:
                    gain = round(mean(earlier_main[:-1]) - first["ms"], 3)
            else:
                gain, band = standing(ledger, sha, (MAIN_SEED,))
                tied = gain is not None and band is not None and abs(gain) <= band
                near = tied and not earlier and gain > TIE_RESOLVE * band
                remaining = seconds_left(started)
                if near and remaining >= MIN_TOOL_SECONDS:
                    # A first sweep in the upper part of the band: one sweep cannot tell it from a gain, so
                    # the file is swept once more here, and then the banked best beside it.
                    retry = sweep(directory / "retry", [], MAIN_SEED, min(seconds, remaining), True)
                    if retry["passed"] and retry["ms"] is not None:
                        add_sample(ledger, sha, MAIN_SEED, retry["ms"])
                    remaining = seconds_left(started)
                held_main = (ledger["samples"].get(best.get("sha") or "") or {}).get(MAIN_SEED) or []
                swept_since = len(ledger["runs"]) - int(ledger.get("base_at") or 0)
                # Only for a candidate near the banked time: a file that lost by a tenth is judged the same
                # whatever the banked file's next sweep says.
                stale = (gain is not None and band is not None and gain <= band and bool(held_main)
                         and abs(gain) <= BASE_NEAR * mean(held_main)
                         and (len(held_main) < BASE_FEW or swept_since >= BASE_STALE))
                if ((tied and (earlier or near)) or stale) and places.best.is_file() and remaining >= MIN_TOOL_SECONDS:
                    # A tied file measured again: the banked best is swept beside it, so that both
                    # means gain a sample from the same minute and the band narrows.
                    write_bytes(SUBMISSION, places.best.read_bytes())
                    beside = sweep(directory / "beside", [], MAIN_SEED, min(seconds, remaining), True)
                    write_bytes(SUBMISSION, data)
                    if beside["passed"] and beside["ms"] is not None:
                        add_sample(ledger, best.get("sha"), MAIN_SEED, beside["ms"])
                        ledger["base_at"] = len(ledger["runs"])
                        gain, band = standing(ledger, sha, (MAIN_SEED,))
                provisional = gain is not None and band is not None and gain > band
                tied = gain is not None and band is not None and abs(gain) <= band
                panel_path = panel_file()
                held_panel = (ledger.get("panel") or {}).get("ms")
                remaining = seconds_left(started)
                if (tied and plain(ledger) and (best.get("lines") or 0) < PLAIN_LINES
                        and (code_lines(data) or 0) >= PLAIN_LINES):
                    # The banked file is a call into a library and this one is an implementation that ties
                    # it. The work goes on from the implementation either way, so it is the file to hold:
                    # at parity it is confirmed and banked (pass 03: a player whose own file tied the plain
                    # one could bank nothing of its own, and built a hybrid around the library call to have
                    # something banked).
                    by_own = provisional = True
                if (tied and not by_own and faster_known
                        and panel_path is not None
                        and isinstance(held_panel, (int, float)) and remaining >= MIN_TOOL_SECONDS):
                    # A tie on the built-in sweep is one sample of the statement's range. The range panel is
                    # another: a file that ties here and is faster there, beyond the noise of the panel, is
                    # the better file, and it is confirmed and banked like a gain. The banked best's panel
                    # is timed again beside it. Asked only of a file that `MEASURE cases=range` already
                    # showed faster there: the panel costs a run of the tool, and in pass 04 the panel run
                    # on every larger tie (about ten seconds each) decided nothing in four trials.
                    (directory / "panel").mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(panel_path, directory / "panel" / "cases.json")
                    panel = sweep(directory / "panel", ["--cases", str(directory / "panel" / "cases.json")],
                                  PANEL_SEED, min(seconds, remaining), True)
                    remaining = seconds_left(started)
                    if (panel["passed"] and panel["ms"] is not None and panel["ms"] < (1 - edge) * held_panel
                            and places.best.is_file() and remaining >= MIN_TOOL_SECONDS):
                        write_bytes(SUBMISSION, places.best.read_bytes())
                        (directory / "panel-best").mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(panel_path, directory / "panel-best" / "cases.json")
                        fresh = sweep(directory / "panel-best", ["--cases", str(directory / "panel-best" / "cases.json")],
                                      PANEL_SEED, min(seconds, remaining), True)
                        write_bytes(SUBMISSION, data)
                        best_panel_ms = min(held_panel, fresh["ms"]) if fresh["passed"] and fresh["ms"] is not None else held_panel
                        if panel["ms"] < (1 - edge) * best_panel_ms:
                            by_range = provisional = True
        # A full sweep that would become the banked best is confirmed first: the same sweep once more (one
        # draw below the banked time is not yet a gain, and the pair is what the spread is read from), then
        # the same cases at a second seed, then the range panel, timed.
        panel_path = panel_file()
        remaining = seconds_left(started)
        if (provisional and panel_path is not None and not by_range and (code_lines(data) or 0) >= PLAIN_LINES
                and not ledger.get("panel_ok") and remaining >= MIN_TOOL_SECONDS):
            # Until a file of the player's own has passed the range panel once, the panel's untimed check
            # comes first: a first own file that is wrong on a shape the built-in list lacks is refused in
            # seconds, not after two more full sweeps (pass 06: five first files of one trial were refused
            # by the panel at the end of their confirmations, 273 s in all).
            (directory / "precheck").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(panel_path, directory / "precheck" / "cases.json")
            pre = sweep(directory / "precheck", ["--cases", str(directory / "precheck" / "cases.json")],
                        PANEL_SEED, min(seconds, remaining), False)
            if not pre["passed"]:
                panel, precheck_failed = pre, True
        if provisional and not precheck_failed:
            remaining = seconds_left(started)
            if remaining >= MIN_TOOL_SECONDS:
                again = sweep(directory / "again", [], MAIN_SEED, min(seconds, remaining), True)
                if again["passed"] and again["ms"] is not None:
                    add_sample(ledger, sha, MAIN_SEED, again["ms"])
                    if held:
                        gain, band = standing(ledger, sha, (MAIN_SEED,))
                        stands = gain is not None and band is not None and (
                            gain > band or ((by_range or by_own) and gain >= -band))
            remaining = seconds_left(started)
            if again is not None and again["passed"] and stands and remaining >= MIN_TOOL_SECONDS:
                second = sweep(directory / "confirm", [], CONFIRM_SEED, min(seconds, remaining), True)
                if second["passed"] and second["ms"] is not None:
                    add_sample(ledger, sha, CONFIRM_SEED, second["ms"])
            panel_path = panel_file()
            remaining = seconds_left(started)
            if by_range:
                pass        # the panel of this file was timed above, and it passed
            elif second is not None and second["passed"] and panel_path is not None and remaining >= MIN_TOOL_SECONDS:
                (directory / "panel").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(panel_path, directory / "panel" / "cases.json")
                budget = min(seconds, remaining)
                panel = sweep(directory / "panel", ["--cases", str(directory / "panel" / "cases.json")],
                              PANEL_SEED, budget, True)
                remaining = seconds_left(started)
                if not panel["passed"] and remaining >= MIN_TOOL_SECONDS:
                    # The panel decides validity, and its time is only a reading: when the timed run of it
                    # fails, the untimed check of the same cases has the last word.
                    recheck = sweep(directory / "panel-check", ["--cases", str(directory / "panel" / "cases.json")],
                                    PANEL_SEED, min(seconds, remaining), False)
                    if recheck["passed"]:
                        panel = recheck
            # The scale list: a file of the player's own that passed everything above is run once, untimed,
            # on the largest joint size the statement supports. A plain file (a call into the library) is
            # not asked: it is the valid result of the first minutes and it adds no buffer of its own.
            scale_path = scale_file()
            scale_due = (scale_path is not None and (code_lines(data) or 0) >= PLAIN_LINES
                         and not ledger.get("scale_off")
                         and second is not None and second["passed"] and (panel is None or panel["passed"]))
            remaining = seconds_left(started)
            if scale_due and scale_path is not None and remaining >= MIN_TOOL_SECONDS:
                (directory / "scale").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(scale_path, directory / "scale" / "cases.json")
                scale = sweep(directory / "scale", ["--cases", str(directory / "scale" / "cases.json")],
                              PANEL_SEED, min(seconds, remaining), False)
                scale_state = scale_outcome(scale, directory / "scale" / "out")
                if scale_state == "unchecked" or (scale_state == "passed" and scale["seconds"] > SCALE_SECONDS):
                    # The tool could not evaluate the reference at this size, or took too long over it: the
                    # list is not asked again in this run, so that no later banking pays for it.
                    ledger["scale_off"] = True
        # The first full sweep that a file of the player's own passes, whatever its rank: the scale list once,
        # as a reading. A design that cannot hold the largest input is cheapest to change before an hour of
        # work stands on it (pass 06: a buffer that grows with batch, heads and the square of the length was
        # banked at minute 67 of a trial that was then graded invalid, and no case of that run was larger
        # than the built-in list's largest).
        scale_path = scale_file()
        remaining = seconds_left(started)
        # Asked again while the newest reading failed: of a file that is another construction (LARGE_EDIT
        # changed lines against the nearest file swept before it), so that a repair is seen when it is made
        # and a row of small edits of a failing file is not charged for it each time.
        scale_again = ledger.get("scale_seen") and ledger.get("scale_state") == "failed" and (novel or 0) >= LARGE_EDIT
        if (scale is None and scale_path is not None and first["passed"] and full and first["ms"] is not None
                and (code_lines(data) or 0) >= PLAIN_LINES and not ledger.get("scale_off")
                and (not ledger.get("scale_seen") or scale_again) and remaining >= MIN_TOOL_SECONDS):
            (directory / "scale").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(scale_path, directory / "scale" / "cases.json")
            scale = sweep(directory / "scale", ["--cases", str(directory / "scale" / "cases.json")],
                          PANEL_SEED, min(seconds, remaining), False)
            scale_state = scale_outcome(scale, directory / "scale" / "out")
            scale_first = True
            if scale_state == "unchecked" or (scale_state == "passed" and scale["seconds"] > SCALE_SECONDS):
                ledger["scale_off"] = True
        if scale is not None:
            ledger["scale_seen"] = exp
            ledger["scale_state"] = scale_state
    finally:
        restored = restore_submission(places)

    passed = first["passed"]
    ms = first["ms"]
    count = first["count"]
    ms2 = second["ms"] if second and second["passed"] else None
    confirmed: bool | None = None
    confirm_error: list[str] | None = None
    if provisional and again is not None and again["passed"] and not stands:
        provisional = False      # the second sweep took the gain back inside the band: a tie, not a failure
    if provisional:
        if precheck_failed and panel is not None:
            confirmed = False
            confirm_error = [f"the file FAILED the range panel's check, cases inside the statement's range that the "
                             f"built-in list does not hold (exp/{exp}/precheck/cases.json, logs exp/{exp}/precheck/out):"]
            confirm_error += (panel["error"] or [])[: ERROR_LINES - 2]
            confirm_error += ["`CHECK cases=range` runs this check alone, in seconds: use it before the next MEASURE."]
        elif again is not None and not again["passed"]:
            confirmed = False
            confirm_error = [f"the same file FAILED when it was swept a second time (logs exp/{exp}/again/out):"]
            confirm_error += (again["error"] or [])[: ERROR_LINES - 1]
        elif second is None:
            confirmed, confirm_error = False, ["no time was left to confirm this sweep at a second seed"]
        elif not second["passed"]:
            confirmed = False
            confirm_error = [f"the same file FAILED the full sweep at seed {CONFIRM_SEED} (logs exp/{exp}/confirm/out):"]
            confirm_error += (second["error"] or [])[: ERROR_LINES - 1]
        elif panel is not None and not panel["passed"]:
            confirmed = False
            confirm_error = [f"the same file FAILED the range panel, cases inside the statement's range that the "
                             f"built-in list does not hold (exp/{exp}/panel/cases.json, logs exp/{exp}/panel/out):"]
            confirm_error += (panel["error"] or [])[: ERROR_LINES - 1]
        elif panel is None and panel_file() is not None:
            confirmed, confirm_error = False, ["no time was left to check the range panel"]
        elif scale_due and scale is None:
            confirmed, confirm_error = False, ["no time was left to check the file at the largest size (scale_cases.json)"]
        elif scale_state == "failed" and scale is not None:
            confirmed = False
            confirm_error = [f"the same file FAILED at the largest size the statement supports (scale_cases.json: the "
                             f"longest length with more batches and heads than the built-in list holds; logs exp/{exp}/scale/out)."]
            confirm_error += [
                "Something this file allocates or indexes grows with batch, heads and length faster than the cases "
                "you measured show: a buffer past the statement's memory limit, an index past its type, a size assumed."]
            confirm_error += (scale["error"] or [])[: ERROR_LINES - 2]
        else:
            confirmed = True
            # A gain on the built-in sweep that is a gross loss on the range panel is a gain on one corner of
            # the range the statement supports, paid for everywhere else. It is not banked: the loss has to be
            # more than a tenth of the banked file's panel time and more than twice the relative gain on the
            # sweep, so a small or noisy difference on the panel refuses nothing (it is named in the status).
            held_panel_ms = (ledger.get("panel") or {}).get("ms")
            reference = file_time(ledger, best.get("sha")) or best.get("ms")
            if (held and not by_range and panel is not None and panel["passed"] and panel["ms"] is not None
                    and isinstance(held_panel_ms, (int, float)) and held_panel_ms > 0
                    and isinstance(reference, (int, float)) and reference > 0 and gain is not None):
                loss = panel["ms"] / held_panel_ms - 1.0
                if loss > max(PANEL_VETO, PANEL_VETO_GAINS * max(0.0, gain) / reference):
                    confirmed = False
                    range_loss = (panel["ms"], held_panel_ms)
                    confirm_error = [
                        f"the file gains {gain:+.2f} ms on the built-in sweep and is {100 * loss:.0f}% slower on the "
                        f"range panel ({panel['ms']} against {held_panel_ms} ms for the banked best).",
                        "The built-in list is one sample of the range the statement supports, and its largest cases "
                        "decide its total (`kcases`).",
                        "The panel (range_cases.json) is another sample of that range. A file that wins one and loses "
                        "the other by far more is not banked.",
                        "Find which inputs got slower and make the change apply only where it gains, by a property "
                        "of the input and not by an exact shape.",
                        "`MEASURE cases=range` times a file on the panel beside the banked best; then MEASURE "
                        "cases=all again.",
                    ]
    worst = max([value for value in (first["nrmse"], second and second["nrmse"], panel and panel["nrmse"],
                                     scale and scale_state == "passed" and scale["nrmse"])
                 if isinstance(value, (int, float)) and not isinstance(value, bool)], default=None)
    limit = tolerance()
    if confirmed and worst is not None and limit is not None and worst > (1 - HEADROOM) * limit:
        # Correct on three samples, and too close to the limit to be trusted on a fourth.
        confirmed = False
        confirm_error = [
            f"the worst NRMSE over the confirmation is {worst:.5f} and the task's limit is {limit:g}: less than "
            f"{HEADROOM:.0%} of the limit is left.",
            "The same file's NRMSE moves by more than that between two samples of the inputs, so on inputs you "
            "have not seen this file can cross the limit, and a file over the limit scores nothing.",
            "Give it numerical headroom (last.nrmse at or below "
            f"{(1 - HEADROOM) * limit:g}) and measure again; the banked best is unchanged.",
        ]

    # The rank. A confirmed candidate is compared again on both seeds: its gain has to stand there too.
    tier = 0 if not passed else 3 if (full and confirmed) else 2 if action == "MEASURE" else 1
    banked = new_best = False
    rank: str | None = None
    if passed and full and ms is not None:
        if not held:
            rank = "first" if confirmed else "unconfirmed"
        elif is_best:
            rank = "repeat"
        elif confirmed:
            gain, band = standing(ledger, sha, (MAIN_SEED, CONFIRM_SEED))
            if gain is not None and band is not None and gain > band:
                rank, by_range, by_own = "best", False, False
            elif (by_range or by_own) and gain is not None and band is not None and gain >= -band:
                rank = "best"
            else:
                rank, by_range, by_own = "tie", False, False
        elif provisional:
            rank = "unconfirmed"
        else:
            rank = "tie" if gain is not None and band is not None and abs(gain) <= band else "slower"
    if passed:
        if tier > int(best.get("tier") or 0):
            banked = new_best = True
        elif tier == int(best.get("tier") or 0):
            if tier < 3:
                banked = True
            elif rank == "best":
                banked = new_best = True
    gib = max([value for value in (first["gib"], second and second["gib"]) if isinstance(value, (int, float))],
              default=None)
    panel_ms = panel["ms"] if panel and panel["passed"] else None
    if banked:
        write_bytes(places.best, data)
        ledger["best"] = {"tier": tier, "ms": file_time(ledger, sha) if tier == 3 else None, "sha": sha, "exp": exp,
                          "nrmse": rounded(worst, 5), "gib": gib, "lines": code_lines(data)}
        if tier == 3:
            ledger["panel"] = {"ms": panel_ms, "before_ms": (ledger.get("panel") or {}).get("ms")}
            ledger["base_at"] = len(ledger["runs"])
            if panel is not None and panel["passed"] and (code_lines(data) or 0) >= PLAIN_LINES:
                ledger["panel_ok"] = True
        if new_best:
            ledger["improvements"] = int(ledger["improvements"]) + 1
            ledger["work"] = int(ledger["work"]) + 1
        restored = restore_submission(places)
    elif held:
        # The banked best's time is the mean of its sweeps: a repeat, or a sweep beside a tied file, moves it.
        ledger["best"]["ms"] = file_time(ledger, best.get("sha")) or best.get("ms")
    refresh_mirror(places)
    # What a candidate is compared with: the banked best's mean at the seed the candidate was swept at.
    main = (ledger["samples"].get(ledger["best"].get("sha") or "") or {}).get(MAIN_SEED) or []
    held_ms = ledger["best"].get("ms") if held else None
    like_ms = round(mean(main), 2) if held and main else held_ms

    # The verdict: short enough to be read whole where the receipt shows the
    # changed keys, and saying what the run did to the banked best.
    error = first["error"]
    notes: list[str] = []
    raw_ms: float | None = None
    cut_ms: float | None = None
    shown = "?" if gain is None else f"{gain:+.2f}"
    if passed and full:
        if rank == "unconfirmed":
            status = "unconfirmed"
            close = bool(confirm_error) and confirm_error[0].startswith("the worst NRMSE")
            verdict = (f"PASSED {ms} ms, NRMSE too near the limit: NOT banked" if close
                       else f"PASSED {ms} ms, far slower on the range: NOT banked" if range_loss
                       else f"PASSED {ms} ms, FAILED the range panel: NOT banked" if panel is not None and not panel["passed"]
                       else f"PASSED {ms} ms, FAILED at the largest size: NOT banked" if scale_state == "failed" and not scale_first
                       else f"PASSED {ms} ms but FAILED confirmation: NOT banked")
            if panel is not None and not panel["passed"]:
                notes.append("wrong on the range panel: last.error; CHECK cases=range")
            if scale_state == "failed" and not scale_first:
                notes.append("wrong or over the limit at the largest size: last.error")
            if range_loss:
                notes.append(f"range panel {range_loss[0]} vs {range_loss[1]} ms: read last.error")
            error = confirm_error
        elif rank == "first":
            status = "passed"
            verdict = f"PASSED: first full sweep banked, {ledger['best']['ms']} ms, confirmed"
        elif rank == "best" and by_range:
            status = "passed"
            verdict = f"NEW BEST by range: sweep tie {shown}, panel {panel_ms}<{best_panel_ms}"
            notes.append("equal on the built-in sweep, faster on the range panel")
        elif rank == "best" and by_own:
            status = "passed"
            verdict = f"NEW BEST: your own file at parity ({shown}), banked"
            notes.append("it ties the plain file and replaces it: work on from it")
        elif rank == "best":
            status = "passed"
            verdict = f"NEW BEST {ledger['best']['ms']} ms: gain {shown} > band {band}, confirmed"
        elif rank == "repeat":
            status = "passed"
            verdict = f"REPEAT of the banked best: {ms}; its mean is now {held_ms}"
            notes.append(f"its time is the mean of its {sweeps_of(ledger, sha)} sweeps: a repeat can move it")
        elif rank == "tie":
            status = "passed"
            if again is not None and again["passed"] and not confirmed:
                notes.append(f"swept twice: {ms} and {again['ms']}; the gain did not hold")
            elif retry is not None and retry["passed"]:
                notes.append(f"near the band, so swept twice: {ms} and {retry['ms']}")
            verdict = (f"TIE after confirmation: gain {shown}, band ±{band}" if confirmed
                       else f"TIE {ms} vs {like_ms}: gain {shown} inside band ±{band}")
            notes.append("a tie: nothing banked; ties above zero combine (status, OPEN)" if (gain or 0) > 0 else
                         "a tie: nothing banked, nothing refuted")
            split = split_note(ledger, entry.get("edit"), gain, band)
            if split:
                notes[:0] = split       # the two notes a receipt shows: this reading comes before the generic one
        else:
            status = "passed"
            verdict = f"SLOWER {ms} vs {like_ms}: gain {shown}, band ±{band}"
        if rank in ("tie", "slower") and panel is not None and not panel["passed"]:
            notes.insert(0, f"and it FAILS the range panel: exp/{exp}/panel/out")
        if beside is not None:
            notes.append(f"the banked best was swept beside it: {beside['ms']} ms"
                         if beside["passed"] else "the sweep of the banked best beside it failed")
        if earlier and rank != "repeat":
            notes.append(f"same file as exp {earlier[-1]}: mean {file_time(ledger, sha)} over {sweeps_of(ledger, sha)} sweeps")
        previous = (ledger.get("panel") or {}).get("before_ms")
        if banked and held and panel_ms is not None and previous and panel_ms > (1 + edge) * previous:
            notes.insert(0, f"but slower on the range panel: {panel_ms} vs {previous} ms")
        if banked and new_best and (before.get("lines") or 0) < PLAIN_LINES <= (code_lines(data) or 0):
            # The first implementation of the player's own is banked: the first reading is due now, not at
            # the first stop (pass 06: `kstart` was first run at minute 15 to 27, after the gate's first block).
            notes.append("your own file is banked: now run `kstart next`")
        was_gib = before.get("gib")
        if (banked and held and isinstance(gib, (int, float)) and isinstance(was_gib, (int, float))
                and (before.get("lines") or 0) >= PLAIN_LINES and gib > (1 + MEMORY_RISE) * was_gib):
            # The file allocates more than the one it replaces. The limit is the statement's, for a sweep the
            # graders choose: the note asks for the law of the new buffer, which no measured case shows.
            notes.insert(0, f"peak memory {gib} GiB, was {was_gib}: how does it grow?")
        if scale_state == "unchecked" and (banked or scale_first):
            notes.append("largest size not checkable here: not held against it")
        elif scale_first and scale_state == "failed":
            notes.insert(0, f"and it FAILS at the largest size: exp/{exp}/scale/out")
        elif scale_first and scale_state == "passed":
            notes.append("it also holds at the largest size (scale_cases.json)")
    elif passed and action == "MEASURE" and ranged:
        status = "passed"
        if range_best is not None and range_best["passed"] and range_best["ms"] is not None:
            gain = round(range_best["ms"] - ms, 3)
            band = round(edge * range_best["ms"], 3)
            verdict = f"RANGE {ms} vs best {range_best['ms']}: gain {gain:+.2f}, band ±{band}"
            notes.append("faster on the range: a tie on cases=all now banks it" if gain > band else
                         "slower on the range panel than the banked best" if gain < -band else
                         "inside the band on the range panel: no difference there")
            notes.append("the range panel, not ranked: range_cases.json")
        else:
            verdict = f"RANGE panel {ms} ms on {count} case(s): not ranked"
            notes.append("the banked best's own time on the range panel" if is_best else
                         "no banked best was timed beside it")
    elif passed and action == "MEASURE":
        status = "passed"
        why = "another seed" if match.group("all") else f"{count} case(s)"
        verdict = f"PASSED part sweep {ms} ms, {why}: not ranked"
    elif passed:
        status = "passed"
        verdict = f"PASSED check on {count} case(s): not ranked"
        if ranged and (code_lines(data) or 0) >= PLAIN_LINES:
            ledger["panel_ok"] = True
    elif first["timed_out"]:
        status = "timed_out"
        verdict = f"TIMED OUT after {seconds:.0f} s: nothing measured"
    elif first.get("raw_ms") is not None:
        status = "failed"
        raw_ms = first["raw_ms"]
        if full and like_ms is not None:
            cut_ms = round(like_ms - raw_ms, 2)
            verdict = f"FAILED the check; timed {raw_ms} ms, {cut_ms:+.2f} vs the best"
        else:
            verdict = f"FAILED the check; timed {raw_ms} ms on {count} case(s)"
        notes.append("timed, then failed its check: the time of a wrong file")
        notes.append("no result; the price of a part if you took one out")
    else:
        status = "failed"
        verdict = "FAILED: read last.error" + (f" ({first['failed_cases']} case(s) wrong)" if first["failed_cases"] else "")
    if scale_first and scale_state == "failed" and passed and error is None and scale is not None:
        error = ([f"this file passed the sweep and FAILED at the largest size the statement supports "
                  f"(scale_cases.json; logs exp/{exp}/scale/out): it cannot be banked as it is."]
                 + (scale["error"] or [])[: ERROR_LINES - 1])
    same = [run["exp"] for run in ledger["runs"] if run.get("sha") == sha and run.get("exp") and run.get("status") == status]
    if not passed and same and error is not None:
        error = (error + [f"the same file ended the same way before, as exp {', '.join(same[-3:])}"])[-(ERROR_LINES + 1):]

    # What the kinds of action cost here, from this run's own durations.
    if full and passed:
        ledger["price"]["sweep_s"] = first["seconds"]
        if confirmed:
            ledger["price"]["bank_s"] = round(first["seconds"] + (again["seconds"] if again else 0.0) + second["seconds"]
                                              + (panel["seconds"] if panel else 0.0)
                                              + (scale["seconds"] if scale else 0.0), 1)
    entry.update(
        status=status, passed=passed, ms=ms, ms2=ms2, nrmse=rounded(worst, 5), gib=gib,
        seconds=round(now() - started, 1), verdict=verdict[:VERDICT_WIDTH], error=error,
        min_left=minutes_left(), is_best=sha == ledger["best"].get("sha"),
        gain=None if gain is None else round(gain, 2), band=band, rank=rank, confirmed=confirmed,
        panel_ms=panel_ms if not (ranged and passed) else ms, **short_notes(notes),
        same_as=earlier[0] if earlier else None, again=bool(earlier) if rank else None,
        novel=novel if rank else None, near=parent if rank else None, raw_ms=raw_ms, cut_ms=cut_ms,
        lines=code_lines(data) if rank else None,
        sweep_s=first["seconds"] if full and passed and retry is None and again is None and beside is None else None,
    )
    record(places, ledger, entry, action, spec, sha, banked)

    words = [f"{action} {spec} exp {exp} cand {sha}: {verdict}"]
    if passed and worst is not None:
        words.append(f"nrmse {worst:.5f}")
    if passed and gib is not None:
        words.append(f"{gib} GiB")
    if status in ("failed", "timed_out", "unconfirmed"):
        words.append(f"logs exp/{exp}")
    time_left = minutes_left()
    words.append(f"took {entry['seconds']:.0f} s" + (f", {time_left} min left" if time_left is not None else ""))
    if restored.startswith("restore failed"):
        words.append(restored)
    return {"status": "ok", "detail": "; ".join(words)[:DETAIL_WIDTH]}


def groups_by(cases: list[dict[str, Any]], field: str) -> list[tuple[str, list[int]]]:
    """The built-in cases split by one field: a group per value when the
    field has few values, else consecutive ranges of its values holding
    about the same number of cases each."""
    values = sorted({case[field] for case in cases})
    if len(values) <= PROFILE_GROUPS:
        chunks = [[value] for value in values]
    else:
        chunks, current, held = [], [], 0
        target = len(cases) / PROFILE_GROUPS
        for position, value in enumerate(values):
            current.append(value)
            held += sum(1 for case in cases if case[field] == value)
            groups_left = PROFILE_GROUPS - len(chunks) - 1
            values_left = len(values) - position - 1
            if (held >= target and groups_left > 0) or values_left == groups_left:
                if groups_left > 0:
                    chunks.append(current)
                    current, held = [], 0
        if current:
            chunks.append(current)
    groups = []
    for chunk in chunks:
        indices = [index for index, case in enumerate(cases) if case[field] in chunk]
        label = f"{field} {chunk[0]}" if len(chunk) == 1 else f"{field} {chunk[0]}..{chunk[-1]}"
        groups.append((label, indices))
    return groups


def range_groups(cases: list[dict[str, Any]], panel: list[dict[str, Any]]) -> list[tuple[str, list[int]]]:
    """The range panel's cases in groups, by what each holds that the built-in list never does. A field of
    the built-in list with one or two values is an axis the list barely samples: a panel case with another
    value of it is grouped under that field (the field with more values in the list first). The cases left
    over are sizes and combinations of values the list does hold. At most PROFILE_GROUPS groups: the smallest
    are merged into the last."""
    if not cases or not panel:
        return []
    fields = [key for key in cases[0] if key not in ("index", "seed")]
    held = {field: {case.get(field) for case in cases} for field in fields}
    narrow = sorted((field for field in fields if len(held[field]) <= 2), key=lambda field: (-len(held[field]), field))
    groups: dict[str, list[int]] = {}
    order: list[str] = []
    for index, case in enumerate(panel):
        off = next((field for field in narrow if case.get(field) not in held[field]), None)
        label = f"{off} not in the built-in list" if off else "values the built-in list holds, other sizes"
        if label not in groups:
            groups[label] = []
            order.append(label)
        groups[label].append(index)
    for label in order:
        field = label.split(" ", 1)[0]
        if field in narrow:
            values = sorted({panel[index].get(field) for index in groups[label]}, key=str)
            groups[f"{field} {'/'.join(str(value) for value in values)} (not in the built-in list)"] = groups.pop(label)
    named = sorted(groups.items(), key=lambda item: item[1][0])
    while len(named) > PROFILE_GROUPS:
        named.sort(key=lambda item: len(item[1]))
        (label_a, a), (label_b, b) = named[0], named[1]
        named = [(f"{label_a}; {label_b}", sorted(a + b))] + named[2:]
        named.sort(key=lambda item: item[1][0])
    return named


def plain_reference(places: Places, ledger: dict[str, Any]) -> tuple[str | None, bytes | None]:
    """The plain file of this run: the newest banked file short enough to be a call into a library, else the
    first file banked. What an implementation of the player's own is faster than."""
    banked = [run for run in ledger["runs"] if run.get("banked") and run.get("rank") in ("first", "best") and run.get("exp")]
    short = [run for run in banked if isinstance(run.get("lines"), int) and run["lines"] < PLAIN_LINES]
    chosen = (short or banked or [None])[-1 if short else 0]
    if not chosen:
        return None, None
    try:
        return str(chosen["exp"]), (places.experiments / str(chosen["exp"]) / CANDIDATE).read_bytes()
    except OSError:
        return None, None


def act_range(places: Places, params: dict[str, Any], ledger: dict[str, Any], started: float) -> dict[str, Any]:
    """PROFILE by=range: the range panel read group by group, with the tool's own protocol, beside this run's
    plain file. The panel's total is decided by its largest cases, and a path of the file that hands some
    inputs to a slower routine does not show in it (pass 03 and pass 04: a fallback written in the first
    minutes for inputs the built-in list lacks was never timed in three trials; the panel ran it at every
    banking, inside one total). A group on which the file is no faster than the plain file is a slow path
    inside the statement's range. The reading ranks nothing and banks nothing."""
    wanted = int(params.get("seconds", 0) or 0)
    spec = "by=range"
    candidate = places.workdir / CANDIDATE
    data = candidate.read_bytes() if candidate.is_file() else None
    sha = sha_of(data) if data is not None else None
    panel_path = panel_file()
    panel = read_json(panel_path) if panel_path else None
    cases = read_json(places.run / "builtin_cases.json")
    if not isinstance(cases, list) or not cases:
        cases = builtin_cases()
    if not isinstance(panel, list) or not panel or not cases:
        return refuse(places, ledger, "PROFILE", spec, sha, "no_panel", "REFUSED: this task has no range panel",
                      ["by=range needs range_cases.json; use a field of builtin_cases.json"], started)
    left = seconds_left()
    if left is not None and left < MIN_TOOL_SECONDS:
        return refuse(places, ledger, "PROFILE", spec, sha, "clock_over", "REFUSED: the clock is over",
                      ["no time is left for another tool run; the banked best is what will be graded"], started)
    if data is None or len(data) > MAX_SOURCE_BYTES:
        return refuse(places, ledger, "PROFILE", spec, sha, "no_candidate", "REFUSED: no usable work/candidate.py",
                      ["work/candidate.py is not there, or exceeds 256 KiB"], started)
    exp, directory = new_experiment(places, data)
    reason = static_check(directory / CANDIDATE)
    if reason is not None:
        (directory / "source_check.txt").write_text(reason + "\n")
        return refuse(places, ledger, "PROFILE", spec, sha, "source_rejected",
                      "REFUSED by the task's source check: read last.error",
                      ["the task's source check refused work/candidate.py before anything ran:", reason], started, exp)
    groups = range_groups(cases, panel)
    entry = blank_entry(places, ledger, "PROFILE", spec, sha, exp, started, data)
    reference_exp, reference = plain_reference(places, ledger)
    kept = ledger.get("range_ref") or {}
    ref_ms: list[float] | None = kept.get("ms") if kept.get("exp") == reference_exp and len(kept.get("ms") or []) == len(groups) else None
    parts: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None

    def timed_groups(tag: str) -> list[dict[str, Any]]:
        readings = []
        for number, (label, indices) in enumerate(groups, start=1):
            remaining = seconds_left(started)
            if remaining < MIN_TOOL_SECONDS:
                readings.append({"passed": False, "ms": None, "error": ["the time ran out before every group was timed"],
                                 "timed_out": True, "label": label})
                break
            place = directory / f"{tag}{number}"
            place.mkdir(parents=True, exist_ok=True)
            write_json(place / "cases.json", [panel[index] for index in indices])
            budget = min(max(float(MIN_TOOL_SECONDS), float(wanted) / (2 * len(groups))), remaining)
            reading = sweep(place, ["--cases", str(place / "cases.json")], PANEL_SEED, budget, True)
            readings.append({**reading, "label": label})
            if not reading["passed"]:
                break
        return readings

    try:
        write_bytes(SUBMISSION, data)
        mine = timed_groups("r")
        bad = next((reading for reading in mine if not reading["passed"]), None)
        if bad is not None:
            failure = bad
        elif ref_ms is None and reference is not None and sha_of(reference) != sha:
            write_bytes(SUBMISSION, reference)
            theirs = timed_groups("plain-r")
            if len(theirs) == len(groups) and all(reading["passed"] and reading["ms"] is not None for reading in theirs):
                ref_ms = [reading["ms"] for reading in theirs]
                ledger["range_ref"] = {"exp": reference_exp, "ms": ref_ms}
    finally:
        restored = restore_submission(places)

    if failure is not None or not mine:
        status = "timed_out" if failure and failure.get("timed_out") else "failed"
        where = f" on the group {failure['label']}" if failure and failure.get("label") else ""
        entry.update(status=status, verdict=f"RANGE by groups {status.replace('_', ' ').upper()}{where}"[:VERDICT_WIDTH],
                     error=(failure or {}).get("error") or ["no group was timed"],
                     seconds=round(now() - started, 1), min_left=minutes_left())
        record(places, ledger, entry, "PROFILE", spec, sha, False)
        return {"status": "ok", "detail": f"PROFILE {spec} exp {exp} cand {sha}: {entry['verdict']}; logs exp/{exp}"[:DETAIL_WIDTH]}

    is_reference = reference is not None and sha_of(reference) == sha
    for number, ((label, indices), reading) in enumerate(zip(groups, mine), start=1):
        part: dict[str, Any] = {"name": f"r{number}", "label": label, "cases": len(indices), "ms": reading["ms"]}
        if ref_ms is not None and reading["ms"]:
            part["plain_ms"] = ref_ms[number - 1]
            part["speedup"] = round(ref_ms[number - 1] / reading["ms"], 2)
        parts.append(part)
    total = round(sum(part["ms"] for part in parts), 2)
    ratios = [part["speedup"] for part in parts if "speedup" in part]
    lead = max(ratios, default=None)
    lag = [part for part in parts if "speedup" in part and lead is not None
           and part["speedup"] < RANGE_FLAT and lead >= RANGE_LEAD]
    reading_block: dict[str, Any] = {
        "exp": exp, "sha": sha, "total_ms": total, "plain_exp": reference_exp,
        "low": min(ratios, default=None), "high": lead,
        "parts": [dict(part) for part in parts],
        "lines": [f"{part['name']} {part['label']}: {part['cases']} cases, {part['ms']} ms"
                  + (f"; the plain file (exp {reference_exp}) {part['plain_ms']} ms: {part['speedup']} times faster"
                     if "speedup" in part else "") for part in parts],
    }
    reading_block["lagged"] = bool(lag)
    ledger["range"] = reading_block
    kept_readings = ledger.setdefault("ranges", {})
    kept_readings[str(sha)] = {name: reading_block[name] for name in ("exp", "sha", "parts", "lagged")}
    for old in list(kept_readings)[:-12]:
        del kept_readings[old]
    rows = ["group\tcases\tms\tplain_ms\tspeedup"] + [
        f"{part['label']}\t{part['cases']}\t{part['ms']}\t{part.get('plain_ms', '')}\t{part.get('speedup', '')}" for part in parts]
    (directory / "range.tsv").write_text("\n".join(rows) + "\n")
    notes: list[str] = []
    if is_reference or ref_ms is None:
        verdict = f"RANGE by groups: {total} ms in {len(parts)} groups"
        notes.append("this is the plain file itself: its groups are the reference" if is_reference
                     else "no plain file of this run to set beside it")
    elif lag:
        worst = min(lag, key=lambda part: part["speedup"])
        verdict = f"RANGE: {worst['name']} only {worst['speedup']}x the plain file; best group {lead}x"
        notes.append(f"slow path in the range: {worst['label']}"[:VERDICT_WIDTH + 30])
        notes.append("read `range`: each group beside the plain file")
    else:
        verdict = f"RANGE by groups: {min(ratios)}x to {lead}x the plain file"
        notes.append("no group is left at the plain file's speed")
    entry.update(status="passed", passed=True, verdict=verdict[:VERDICT_WIDTH], **short_notes(notes),
                 seconds=round(now() - started, 1), min_left=minutes_left())
    record(places, ledger, entry, "PROFILE", spec, sha, False,
           note="; ".join(f"{part['label']}={part['ms']}" + (f" (x{part['speedup']})" if "speedup" in part else "")
                          for part in parts))
    words = [f"PROFILE {spec} exp {exp} cand {sha}: {verdict}", "the groups are in `range` and exp/" + exp + "/range.tsv",
             f"took {entry['seconds']:.0f} s"]
    if restored.startswith("restore failed"):
        words.append(restored)
    return {"status": "ok", "detail": "; ".join(words)[:DETAIL_WIDTH]}


def act_profile(places: Places, params: dict[str, Any]) -> dict[str, Any]:
    """PROFILE: where the built-in sweep's time is. The working file is timed
    on each group of cases by itself, with the tool's own protocol, so the
    parts are measured the way the whole is."""
    started = now()
    ledger = load_ledger(places)
    field = str(params.get("by", "")).strip()
    if field == "range":
        return act_range(places, params, ledger, started)
    wanted = int(params.get("seconds", 0) or 0)
    spec = f"by={field}"
    candidate = places.workdir / CANDIDATE
    data = candidate.read_bytes() if candidate.is_file() else None
    sha = sha_of(data) if data is not None else None
    cases = read_json(places.run / "builtin_cases.json")
    if not isinstance(cases, list) or not cases:
        cases = builtin_cases()
    fields = sorted(
        key for key in (cases[0] if cases else {})
        if key not in ("index", "seed") and all(isinstance(case.get(key), (int, float)) and not isinstance(case.get(key), bool) for case in cases)
    )
    if not cases or field not in fields:
        return refuse(places, ledger, "PROFILE", spec, sha, "bad_field", "REFUSED: by is not a field of the cases",
                      [f"by is one of: {', '.join(fields) or 'no field found'} (the fields of builtin_cases.json), or "
                       "`range` (the range panel in groups, beside the plain file)"], started)
    left = seconds_left()
    if left is not None and left < MIN_TOOL_SECONDS:
        return refuse(places, ledger, "PROFILE", spec, sha, "clock_over", "REFUSED: the clock is over",
                      ["no time is left for another tool run; the banked best is what will be graded"], started)
    if data is None or len(data) > MAX_SOURCE_BYTES:
        return refuse(places, ledger, "PROFILE", spec, sha, "no_candidate", "REFUSED: no usable work/candidate.py",
                      ["work/candidate.py is not there, or exceeds 256 KiB"], started)
    exp, directory = new_experiment(places, data)
    reason = static_check(directory / CANDIDATE)
    if reason is not None:
        (directory / "source_check.txt").write_text(reason + "\n")
        return refuse(places, ledger, "PROFILE", spec, sha, "source_rejected",
                      "REFUSED by the task's source check: read last.error",
                      ["the task's source check refused work/candidate.py before anything ran:", reason], started, exp)

    groups = groups_by(cases, field)
    entry = blank_entry(places, ledger, "PROFILE", spec, sha, exp, started, data)
    parts: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None
    best = ledger["best"]
    # A file that is not the banked best is split beside it: the same groups of the banked best, from the
    # record when it holds them and else timed in this action, so that each group shows who wins it.
    compare = int(best.get("tier") or 0) == 3 and sha != best.get("sha") and places.best.is_file()
    best_key = f"{best.get('sha')}|{field}"
    best_parts: list[float] | None = ledger["profiles"].get(best_key) if compare else None
    try:
        write_bytes(SUBMISSION, data)
        for number, (label, indices) in enumerate(groups, start=1):
            remaining = seconds_left(started)
            if remaining < MIN_TOOL_SECONDS:
                failure = {"error": ["the time ran out before every group was timed"], "timed_out": True}
                break
            budget = min(max(float(MIN_TOOL_SECONDS), float(wanted) / len(groups)), remaining)
            reading = sweep(directory / f"g{number}", ["--indices", ",".join(map(str, indices))], MAIN_SEED, budget, True)
            if not reading["passed"]:
                failure = {**reading, "label": label}
                break
            parts.append({"name": f"g{number}", "label": label, "cases": len(indices), "ms": reading["ms"]})
        if compare and failure is None and best_parts is None:
            write_bytes(SUBMISSION, places.best.read_bytes())
            timed: list[float] = []
            for number, (label, indices) in enumerate(groups, start=1):
                remaining = seconds_left(started)
                if remaining < MIN_TOOL_SECONDS:
                    break
                budget = min(max(float(MIN_TOOL_SECONDS), float(wanted) / len(groups)), remaining)
                reading = sweep(directory / f"best-g{number}", ["--indices", ",".join(map(str, indices))],
                                MAIN_SEED, budget, True)
                if not reading["passed"] or reading["ms"] is None:
                    break
                timed.append(reading["ms"])
            if len(timed) == len(groups):
                best_parts = timed
                ledger["profiles"][best_key] = timed
    finally:
        restored = restore_submission(places)

    if failure is not None or not parts:
        status = "timed_out" if failure and failure.get("timed_out") else "failed"
        where = f" on the group {failure['label']}" if failure and failure.get("label") else ""
        entry.update(status=status, verdict=f"PROFILE {status.replace('_', ' ').upper()}{where}"[:VERDICT_WIDTH],
                     error=(failure or {}).get("error") or ["no group was timed"],
                     seconds=round(now() - started, 1), min_left=minutes_left())
        record(places, ledger, entry, "PROFILE", spec, sha, False)
        return {"status": "ok", "detail": f"PROFILE {spec} exp {exp} cand {sha}: {entry['verdict']}; logs exp/{exp}"[:DETAIL_WIDTH]}

    total = round(sum(part["ms"] for part in parts), 2)
    top = max(parts, key=lambda part: part["ms"])
    ledger["profiles"][f"{sha}|{field}"] = [part["ms"] for part in parts]
    beside = compare and best_parts is not None and len(best_parts) == len(parts)
    # Each group is one run of the tool: a difference from the banked best's group counts as a win or a loss
    # only beyond twice the run's relative spread of that group's time (and never under 0.03 ms).
    spread, reference = spread_of(ledger), file_time(ledger, best.get("sha")) or best.get("ms")
    relative = (spread / reference) if spread and reference else SPREAD_START
    if beside:
        for part, held_ms in zip(parts, best_parts or []):
            part["best_ms"] = held_ms
            part["gain"] = round(held_ms - part["ms"], 2)
            part["band"] = round(max(2.0 * relative * held_ms, 0.03), 2)
    profile: dict[str, Any] = {
        "exp": exp, "by": field, "total_ms": total, "top": top["name"],
        "top_share": round(top["ms"] / total, 3) if total else None,
        "parts": [f"{part['name']} {part['label']}: {part['cases']} cases, {part['ms']} ms, {100 * part['ms'] / total:.0f}%"
                  + (f"; banked best {part['best_ms']} ms, gain {part['gain']:+.2f}" if beside else "")
                  for part in parts],
    }
    for part in parts:
        profile[f"{part['name']}_ms"] = part["ms"]
    wins = [part for part in parts if beside and part["gain"] > part["band"]]
    losses = [part for part in parts if beside and part["gain"] < -part["band"]]
    if beside:
        even = [part for part in parts if part not in wins and part not in losses]
        profile["vs_best"] = (
            "faster than the banked best on " + (", ".join(part["name"] for part in wins) or "no group")
            + "; slower on " + (", ".join(part["name"] for part in losses) or "no group")
            + "; inside the noise on " + (", ".join(part["name"] for part in even) or "no group")
        )
    ledger["profile"] = profile
    lines = ["group\tcases\tms\tshare" + ("\tbest_ms\tgain" if beside else "")] + [
        f"{part['label']}\t{part['cases']}\t{part['ms']}\t{part['ms'] / total:.3f}"
        + (f"\t{part['best_ms']}\t{part['gain']}" if beside else "") for part in parts
    ]
    (directory / "profile.tsv").write_text("\n".join(lines) + "\n")
    if beside:
        verdict = f"PROFILE by {field} vs best: wins {len(wins)}, loses {len(losses)}, of {len(parts)}"
    else:
        verdict = f"PROFILE by {field}: {top['name']} is {100 * top['ms'] / total:.0f}% of {total} ms"
    notes: list[str] = []
    if beside and wins and losses:
        notes.append("wins some groups, loses others: alive where it wins")
    if compare and not beside:
        notes.append("no time to split the banked best beside it: more seconds")
    # The same cases under another name: a split whose largest group holds the very cases of an earlier
    # split's largest group says nothing the earlier one did not.
    top_cases = sorted(next(indices for label, indices in groups if label == top["label"]))
    tops = ledger.setdefault("profile_tops", {})
    twin = next((name for name, held in tops.items() if name != field and held == top_cases), None)
    tops[field] = top_cases
    if twin:
        notes.append(f"its largest group is by={twin}'s largest group: same cases")
    entry.update(status="passed", passed=True, verdict=verdict[:VERDICT_WIDTH], **short_notes(notes),
                 seconds=round(now() - started, 1), min_left=minutes_left())
    record(places, ledger, entry, "PROFILE", spec, sha, False,
           note="; ".join(f"{part['label']}={part['ms']}" + (f" ({part['gain']:+.2f})" if beside else "") for part in parts))
    words = [f"PROFILE {spec} exp {exp} cand {sha}: {verdict}", "the parts are in `profile` and exp/" + exp + "/profile.tsv",
             f"took {entry['seconds']:.0f} s"]
    if restored.startswith("restore failed"):
        words.append(restored)
    return {"status": "ok", "detail": "; ".join(words)[:DETAIL_WIDTH]}


def act_probe(places: Places, params: dict[str, Any]) -> dict[str, Any]:
    """PROBE: a script of the player's own, run under the task's interpreter
    with the task's runtime importable, in work/. It ranks nothing and banks
    nothing. It is here so that an experiment on the GPU is a predicted action
    in the record, with its output kept, and not a private run nobody sees."""
    started = now()
    ledger = load_ledger(places)
    name = str(params.get("script", "")).strip()
    wanted = int(params.get("seconds", 0) or 0)
    spec = f"script={name}"
    candidate = places.workdir / CANDIDATE
    data = candidate.read_bytes() if candidate.is_file() else None
    sha = sha_of(data) if data is not None else None
    script = places.workdir / name
    if not SCRIPT_NAME.match(name) or name == CANDIDATE or not script.is_file():
        return refuse(places, ledger, "PROBE", spec, sha, "bad_script", "REFUSED: script is not a file in work/",
                      ["script is the name of a Python file of your own in work/, as in script=probe.py "
                       "(not candidate.py itself: a probe imports or loads it)"], started)
    left = seconds_left()
    if left is not None and left < MIN_TOOL_SECONDS:
        return refuse(places, ledger, "PROBE", spec, sha, "clock_over", "REFUSED: the clock is over",
                      ["no time is left for another run; the banked best is what will be graded"], started)
    seconds = float(wanted) if left is None else min(float(wanted), left)
    number = len(list(places.experiments.glob("[0-9][0-9][0-9]"))) + 1
    exp = f"{number:03d}"
    directory = places.experiments / exp
    directory.mkdir(parents=True)
    shutil.copyfile(script, directory / name)
    if data is not None:
        write_bytes(directory / CANDIDATE, data)
    output = directory / "probe.out"
    code: int | None = None
    try:
        with output.open("w") as out:
            process = subprocess.Popen(
                [TASK_PYTHON, name], cwd=str(places.workdir), stdin=subprocess.DEVNULL, stdout=out,
                stderr=subprocess.STDOUT, env=tool_environment(), start_new_session=True,
            )
            try:
                code = process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                code = None
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                process.wait()
    finally:
        restored = restore_submission(places)
    try:
        text = output.read_text(errors="replace")
    except OSError:
        text = ""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    results: dict[str, float] = {}
    unread = 0
    for line in lines:
        found = RESULT_LINE.match(line.strip())
        if found and (found.group(1) in results or len(results) < PROBE_RESULTS):
            results[found.group(1).replace(".", "_").replace("-", "_")] = float(found.group(2))
        elif line.strip().startswith("RESULT"):
            unread += 1
    passed = code == 0
    status = "passed" if passed else "timed_out" if code is None else "failed"
    tail = [line[:ERROR_WIDTH] for line in lines[-OUT_LINES:]]
    if passed:
        verdict = f"PROBE ran: {len(results)} RESULT reading(s); exp/{exp}/probe.out"
        if unread:
            verdict = f"PROBE ran: {len(results)} reading(s), {unread} RESULT line(s) not read"
    elif code is None:
        verdict = f"PROBE TIMED OUT after {seconds:.0f} s; output in exp/{exp}"
    else:
        verdict = f"PROBE FAILED (exit {code}): read last.error"
    entry = blank_entry(places, ledger, "PROBE", spec, sha, exp, started, data)
    hint: list[str] = []
    if passed and unread:
        hint = [f"form: RESULT name=number, name of letters/digits/_, {PROBE_RESULTS} at most"]
    entry.update(status=status, passed=passed, verdict=verdict[:VERDICT_WIDTH], **short_notes(hint),
                 error=None if passed else (tail or ["the script printed nothing"]),
                 seconds=round(now() - started, 1), min_left=minutes_left())
    # The readings alone: the output itself is the file exp/NNN/probe.out, and the status stays short. The
    # first readings are also kept under fixed names (v1, v2, ...), in the order the script printed them: a
    # state declared once on `probe.v1` reads the first RESULT line of every later probe, so the run's cap
    # on declared states is not spent on one name per probe. A probe that failed leaves no readings behind:
    # the readings of an older probe are not this one's.
    aliases = {f"v{index}": value for index, value in enumerate(list(results.values())[:PROBE_ALIASES], 1)}
    ledger["probe"] = {"exp": exp, "script": name, "ok": passed, **results, **aliases}
    record(places, ledger, entry, "PROBE", spec, sha, False,
           note="; ".join(f"{key}={value:g}" for key, value in results.items()) or None)
    words = [f"PROBE {spec} exp {exp}: {verdict}", f"took {entry['seconds']:.0f} s"]
    if restored.startswith("restore failed"):
        words.append(restored)
    return {"status": "ok", "detail": "; ".join(words)[:DETAIL_WIDTH]}


def act(places: Places, action: str, params: dict[str, Any]) -> dict[str, Any]:
    if action == "PROFILE":
        return act_profile(places, params)
    if action == "PROBE":
        return act_probe(places, params)
    return act_tool(places, action, params)


def finalize(places: Places) -> dict[str, Any]:
    """launch.sh's last step: the banked best at the graded path, and a short
    record of what was put there."""
    ledger = load_ledger(places)
    restored = restore_submission(places)
    try:
        in_place = sha_of(SUBMISSION.read_bytes())
    except OSError:
        in_place = None
    result = {
        "task": TASK, "at": round(now()), "deadline": deadline(), "restored": restored, "submission_sha": in_place,
        "best": ledger["best"], "improvements": ledger["improvements"], "runs_total": len(ledger["runs"]),
        "full_sweeps_passed": sum(1 for run in ledger["runs"] if run.get("action") == "MEASURE" and str(run.get("cases", "")).startswith("all") and run.get("status") == "passed"),
        "is_starter": places.starter.is_file() and in_place == sha_of(places.starter.read_bytes()),
    }
    try:
        write_json(places.run.parent / "final.json", result)
    except OSError:
        pass
    return result


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=["setup", "observe", "act", "finalize"])
    parser.add_argument("action", nargs="?")
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args(argv)
    places = Places(args.workdir, args.state)
    if args.command == "setup":
        setup(places)
        return 0
    if args.command == "observe":
        if not places.starter.is_file():
            setup(places)
        print(json.dumps(observe(places), sort_keys=True))
        return 0
    if args.command == "finalize":
        print(json.dumps(finalize(places), sort_keys=True))
        return 0
    if args.action not in ("CHECK", "MEASURE", "PROFILE", "PROBE"):
        raise SystemExit(f"unknown action {args.action!r}; the actions are CHECK, MEASURE, PROFILE and PROBE")
    params = json.loads(sys.stdin.read() or "{}")
    try:
        result = act(places, args.action, params)
    finally:
        restore_submission(places)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
