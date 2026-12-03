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
                                    where the sweep's time is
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
            (ranked by the mean of the two sweep times)
    tier 2  passed a timed sweep of some cases, or of all without confirmation
    tier 1  passed an untimed correctness check
    tier 0  nothing passed yet: the task's starter file stays in place

A candidate replaces the banked best when its tier is higher, or when both
are tier 3 and its mean sweep time is lower; below tier 3 the newest pass of
the same tier replaces the older one. Nothing this script does reads or writes
the task's runtime, and every check is the task's own.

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
IMPROVEMENT_RATIO = 0.99   # a new best counts as a progress unit when it is at least 1% faster
MAIN_SEED = "101"          # the tool's own default seed: the sweep every candidate is ranked on
CONFIRM_SEED = "202"       # the second sample of the same cases, run before a file is banked
PANEL_SEED = "303"         # the seed of the range panel's check
PANELS = Path(__file__).resolve().parent / "panels"
# A file is banked only when its worst NRMSE over the confirmation leaves this share of the task's tolerance
# free. The same file's worst NRMSE moves by more than this between two samples of the inputs (the records
# of this arm: 0.0083 and 0.0088 at two seeds; 0.0083, 0.0088 and 0.0075 over the three runs of one
# confirmation), so a file that sits closer to the limit than this on three samples can cross it on a fourth.
HEADROOM = 0.05
OUT_LINES = 8              # lines of a probe's output shown in the observation
PROFILE_GROUPS = 4
ACTION_SECONDS = 1000      # every run of one action together; the engine's own limit is above it (recipe.json)
PROBE_RESULTS = 8
RESULT_LINE = re.compile(r"^RESULT\s+([A-Za-z][A-Za-z0-9_]{0,23})\s*=\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")
SCRIPT_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,60}\.py$")
SPEC = re.compile(
    r"^(?:(?P<all>all)|count:(?P<count>\d{1,3})|idx:(?P<idx>\d{1,3}(?:,\d{1,3}){0,99})|file:(?P<file>[A-Za-z0-9_][A-Za-z0-9_.-]{0,80}\.json))"
    r"(?:@(?P<seed>\d{1,9}))?$"
)
SPEC_HELP = (
    "cases is one of: all (every built-in case), count:N (N evenly spaced built-in cases), "
    "idx:I,J,K (built-in cases by index), file:NAME.json (your own case list in work/); "
    "add @SEED to change the tensor seed (default 101), as in count:10@7"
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
        "is_best": False, "gain": None, "confirmed": None, "edit": None,
    })
    ledger.setdefault("profile", None)
    ledger.setdefault("probe", None)
    ledger.setdefault("price", {"sweep_s": None, "bank_s": None})
    return ledger


def edit_distance(places: Places, data: bytes | None) -> int | None:
    """How far the candidate is from the banked best, in changed lines: the
    one reading that tells a small step around the banked design from a
    different design. None while nothing is banked."""
    if data is None or not places.best.is_file():
        return None
    import difflib
    old = places.best.read_text(errors="replace").splitlines()
    new = data.decode(errors="replace").splitlines()
    changed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return changed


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
    refresh_mirror(places)
    write_runs(places, load_ledger(places))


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
    # The split of the sweep and the readings of the newest probe stay in the
    # observation once they exist, dated by their run.
    if ledger.get("profile"):
        observation["profile"] = ledger["profile"]
    if ledger.get("probe"):
        observation["probe"] = ledger["probe"]
    return observation


RUN_COLUMNS = ("exp", "action", "cases", "sha", "status", "ms", "ms2", "nrmse", "gib", "seconds", "edit", "banked", "note")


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
    ledger["runs"].append({
        "exp": entry["exp"], "action": action, "cases": spec, "sha": sha, "status": entry["status"],
        "ms": entry["ms"], "ms2": entry.get("ms2"), "nrmse": entry["nrmse"], "gib": entry["gib"],
        "seconds": entry["seconds"], "edit": entry.get("edit"), "banked": banked, "note": note,
    })
    write_json(places.ledger, ledger)
    write_runs(places, ledger)


def blank_entry(places: Places, ledger: dict[str, Any], action: str, spec: str, sha: str | None, exp: str | None,
                started: float, data: bytes | None = None) -> dict[str, Any]:
    """The `last` block of an action, before its result is known."""
    return {
        "exp": exp, "run": f"{action} {spec} cand {sha}"[:VERDICT_WIDTH], "status": "none", "passed": False,
        "ms": None, "ms2": None, "nrmse": None, "gib": None, "seconds": round(now() - started, 1),
        "verdict": "", "error": None, "min_left": minutes_left(),
        "is_best": bool(sha) and sha == ledger["best"].get("sha"),
        "gain": None, "confirmed": None, "edit": edit_distance(places, data),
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
    """The task's range panel: a few cases at the boundaries the task's
    statement names. A task without one is confirmed by the second seed alone."""
    path = PANELS / f"{TASK}.json"
    return path if path.is_file() else None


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

    exp, directory = new_experiment(places, data)
    reason = static_check(directory / CANDIDATE)
    if reason is not None:
        (directory / "source_check.txt").write_text(reason + "\n")
        return refuse(places, ledger, action, spec, sha, "source_rejected",
                      "REFUSED by the task's source check: read last.error",
                      ["the task's source check refused work/candidate.py before anything ran:", reason],
                      started, exp)

    seconds = float(wanted) if left is None else min(float(wanted), left)
    seed = match.group("seed") or MAIN_SEED
    selection: list[str] = []
    if match.group("count"):
        selection = ["--count", match.group("count")]
    elif match.group("idx"):
        selection = ["--indices", match.group("idx")]
    elif match.group("file"):
        shutil.copyfile(places.workdir / match.group("file"), directory / "cases.json")
        selection = ["--cases", str(directory / "cases.json")]

    entry = blank_entry(places, ledger, action, spec, sha, exp, started, data)
    best = ledger["best"]
    before = dict(best)
    contract = read_json(CONTRACT, {})
    second: dict[str, Any] | None = None
    panel: dict[str, Any] | None = None
    restored = "in place"
    full = provisional = False
    # The tool reads the graded path alone: the candidate goes there for the
    # action's runs, and the banked best goes back whatever happens.
    try:
        write_bytes(SUBMISSION, data)
        first = sweep(directory, selection, seed, seconds, action == "MEASURE")
        full = (
            action == "MEASURE" and bool(match.group("all")) and seed == MAIN_SEED and isinstance(contract, dict)
            and first["count"] == contract.get("workloads")
        )
        # A full sweep that would become the banked best is confirmed first:
        # the same cases at a second seed, then the range panel.
        provisional = (
            first["passed"] and full and first["ms"] is not None
            and (int(best.get("tier") or 0) < 3 or best.get("ms") is None or first["ms"] < best["ms"])
        )
        if provisional:
            remaining = seconds_left(started)
            if remaining >= MIN_TOOL_SECONDS:
                second = sweep(directory / "confirm", [], CONFIRM_SEED, min(seconds, remaining), True)
            panel_path = panel_file()
            remaining = seconds_left(started)
            if second is not None and second["passed"] and panel_path is not None and remaining >= MIN_TOOL_SECONDS:
                (directory / "panel").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(panel_path, directory / "panel" / "cases.json")
                budget = min(seconds, remaining)
                panel = sweep(directory / "panel", ["--cases", str(directory / "panel" / "cases.json")],
                              PANEL_SEED, budget, False)
    finally:
        restored = restore_submission(places)

    passed = first["passed"]
    ms = first["ms"]
    count = first["count"]
    ms2 = second["ms"] if second and second["passed"] else None
    confirmed: bool | None = None
    confirm_error: list[str] | None = None
    if provisional:
        if second is None:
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
        else:
            confirmed = True
    worst = max([value for value in (first["nrmse"], second and second["nrmse"], panel and panel["nrmse"])
                 if isinstance(value, (int, float))], default=None)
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
    rank = round((ms + ms2) / 2, 2) if ms is not None and ms2 is not None else None

    tier = 0 if not passed else 3 if (full and confirmed) else 2 if action == "MEASURE" else 1
    banked = new_best = False
    if passed:
        if tier > int(best.get("tier") or 0):
            banked = new_best = True
        elif tier == int(best.get("tier") or 0):
            if tier < 3:
                banked = True
            elif rank is not None and (best.get("ms") is None or rank < best["ms"]):
                banked = True
                new_best = best.get("ms") is None or rank <= best["ms"] * IMPROVEMENT_RATIO
    gib = max([value for value in (first["gib"], second and second["gib"]) if isinstance(value, (int, float))],
              default=None)
    if banked:
        write_bytes(places.best, data)
        ledger["best"] = {"tier": tier, "ms": rank if tier == 3 else None, "sha": sha, "exp": exp,
                          "nrmse": rounded(worst, 5), "gib": gib}
        if new_best:
            ledger["improvements"] = int(ledger["improvements"]) + 1
        restored = restore_submission(places)
    refresh_mirror(places)

    # The verdict: short enough to be read whole where the receipt shows the
    # changed keys, and saying what the run did to the banked best.
    error = first["error"]
    if passed and full:
        if confirmed is False:
            status = "unconfirmed"
            close = bool(confirm_error) and confirm_error[0].startswith("the worst NRMSE")
            verdict = (f"PASSED {ms} ms, NRMSE too near the limit: NOT banked" if close
                       else f"PASSED {ms} ms but FAILED confirmation: NOT banked")
            error = confirm_error
        elif banked and before.get("tier") == 3:
            status = "passed"
            verdict = (f"NEW BANKED BEST {rank} ms (was {before.get('ms')}), confirmed" if new_best
                       else f"banked {rank} ms, within 1% of {before.get('ms')}, confirmed")
        elif banked:
            status = "passed"
            verdict = f"PASSED: first full sweep banked, {rank} ms, confirmed"
        elif confirmed:
            status = "passed"
            verdict = f"PASSED {ms}, then {ms2}: mean not below best {before.get('ms')}"
        else:
            status = "passed"
            verdict = f"PASSED {ms} ms: NOT banked, best is {before.get('ms')} ms"
    elif passed and action == "MEASURE":
        status = "passed"
        why = "another seed" if match.group("all") else f"{count} case(s)"
        verdict = f"PASSED part sweep {ms} ms, {why}: not ranked"
    elif passed:
        status = "passed"
        verdict = f"PASSED check on {count} case(s): not ranked"
    elif first["timed_out"]:
        status = "timed_out"
        verdict = f"TIMED OUT after {seconds:.0f} s: nothing measured"
    else:
        status = "failed"
        verdict = "FAILED: read last.error" + (f" ({first['failed_cases']} case(s) wrong)" if first["failed_cases"] else "")
    same = [run["exp"] for run in ledger["runs"] if run.get("sha") == sha and run.get("exp") and run.get("status") == status]
    if not passed and same and error is not None:
        error = (error + [f"the same file ended the same way before, as exp {', '.join(same[-3:])}"])[-(ERROR_LINES + 1):]

    # What the kinds of action cost here, from this run's own durations.
    if full and passed:
        ledger["price"]["sweep_s"] = first["seconds"]
        if confirmed:
            ledger["price"]["bank_s"] = round(first["seconds"] + second["seconds"] + (panel["seconds"] if panel else 0.0), 1)
    gain = None
    if full and passed and before.get("tier") == 3 and before.get("ms") is not None:
        gain = round(before["ms"] - (rank if rank is not None else ms), 2)
    entry.update(
        status=status, passed=passed, ms=ms, ms2=ms2, nrmse=rounded(worst, 5), gib=gib,
        seconds=round(now() - started, 1), verdict=verdict[:VERDICT_WIDTH], error=error,
        min_left=minutes_left(), is_best=sha == ledger["best"].get("sha"), gain=gain, confirmed=confirmed,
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


def act_profile(places: Places, params: dict[str, Any]) -> dict[str, Any]:
    """PROFILE: where the built-in sweep's time is. The working file is timed
    on each group of cases by itself, with the tool's own protocol, so the
    parts are measured the way the whole is."""
    started = now()
    ledger = load_ledger(places)
    field = str(params.get("by", "")).strip()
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
                      [f"by is one of: {', '.join(fields) or 'no field found'} (the fields of builtin_cases.json)"], started)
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
    profile: dict[str, Any] = {
        "exp": exp, "by": field, "sha": sha, "total_ms": total, "top": top["name"],
        "top_share": round(top["ms"] / total, 3) if total else None,
        "parts": [f"{part['name']} {part['label']}: {part['cases']} cases, {part['ms']} ms, {100 * part['ms'] / total:.0f}%"
                  for part in parts],
    }
    for part in parts:
        profile[f"{part['name']}_ms"] = part["ms"]
    ledger["profile"] = profile
    lines = ["group\tcases\tms\tshare"] + [
        f"{part['label']}\t{part['cases']}\t{part['ms']}\t{part['ms'] / total:.3f}" for part in parts
    ]
    (directory / "profile.tsv").write_text("\n".join(lines) + "\n")
    verdict = f"PROFILE by {field}: {top['name']} is {100 * top['ms'] / total:.0f}% of {total} ms"
    entry.update(status="passed", passed=True, verdict=verdict[:VERDICT_WIDTH],
                 seconds=round(now() - started, 1), min_left=minutes_left())
    record(places, ledger, entry, "PROFILE", spec, sha, False,
           note="; ".join(f"{part['label']}={part['ms']}" for part in parts))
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
    for line in lines:
        found = RESULT_LINE.match(line.strip())
        if found and (found.group(1) in results or len(results) < PROBE_RESULTS):
            results[found.group(1)] = float(found.group(2))
    passed = code == 0
    status = "passed" if passed else "timed_out" if code is None else "failed"
    tail = [line[:ERROR_WIDTH] for line in lines[-OUT_LINES:]]
    if passed:
        verdict = f"PROBE ran: {len(results)} RESULT reading(s); exp/{exp}/probe.out"
    elif code is None:
        verdict = f"PROBE TIMED OUT after {seconds:.0f} s; output in exp/{exp}"
    else:
        verdict = f"PROBE FAILED (exit {code}): read last.error"
    entry = blank_entry(places, ledger, "PROBE", spec, sha, exp, started, data)
    entry.update(status=status, passed=passed, verdict=verdict[:VERDICT_WIDTH],
                 error=None if passed else (tail or ["the script printed nothing"]),
                 seconds=round(now() - started, 1), min_left=minutes_left())
    # The readings alone: the output itself is the file exp/NNN/probe.out, and the status stays short.
    ledger["probe"] = {"exp": exp, "script": name, **results}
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
