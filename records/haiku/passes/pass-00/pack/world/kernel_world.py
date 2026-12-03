#!/usr/bin/env python3
"""The world script of the kernel-bench pack: a timed optimization task as a world.

The command-world engine (worktree mode) runs this file for every observation
and every paid action. The player edits `work/candidate.py` in its run
directory, freely. A paid action hands that file, as it stands, to the task's
own development tool and reports what the tool said:

    CHECK   cases=SPEC seconds=N    the tool's untimed correctness check
    MEASURE cases=SPEC seconds=N    the tool's timed sweep

    python3 kernel_world.py setup    --workdir W --state S
    python3 kernel_world.py observe  --workdir W --state S
    python3 kernel_world.py act NAME --workdir W --state S     parameters on stdin
    python3 kernel_world.py finalize --workdir W --state S     launch.sh, at the end

The task's tool always reads the graded file, so a paid action puts the
candidate there for the length of the tool run and then puts the banked best
back, whatever happened. The banked best is this script's to keep, under the
state directory, where the player's hooks refuse a write:

    tier 3  passed a timed sweep of every built-in case   (ranked by sweep time)
    tier 2  passed a timed sweep of some cases
    tier 1  passed an untimed correctness check
    tier 0  nothing passed yet: the task's starter file stays in place

A candidate replaces the banked best when its tier is higher, or when both
are tier 3 and its sweep is faster; below tier 3 the newest pass of the same
tier replaces the older one. Nothing this script does reads or writes the
task's runtime, and every check is the task's own.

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
        "is_best": False,
    })
    return ledger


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
    return {
        "best": ledger["best"],
        "clock": clock(places),
        "improvements": int(ledger["improvements"]),
        "last": ledger["last"],
    }


RUN_COLUMNS = ("exp", "action", "cases", "sha", "status", "ms", "nrmse", "gib", "seconds", "banked")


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
           banked: bool) -> None:
    ledger["last"] = entry
    ledger["runs"].append({
        "exp": entry["exp"], "action": action, "cases": spec, "sha": sha, "status": entry["status"],
        "ms": entry["ms"], "nrmse": entry["nrmse"], "gib": entry["gib"], "seconds": entry["seconds"],
        "banked": banked,
    })
    write_json(places.ledger, ledger)
    write_runs(places, ledger)


def refuse(places: Places, ledger: dict[str, Any], action: str, spec: str, sha: str | None, status: str,
           verdict: str, lines: list[str], started: float, exp: str | None = None) -> dict[str, Any]:
    entry = {
        "exp": exp, "run": f"{action} {spec} cand {sha}"[:VERDICT_WIDTH], "status": status, "passed": False,
        "ms": None, "nrmse": None, "gib": None, "seconds": round(now() - started, 1),
        "verdict": verdict[:VERDICT_WIDTH], "error": [line[:ERROR_WIDTH] for line in lines][:ERROR_LINES + 1],
        "min_left": minutes_left(), "is_best": bool(sha) and sha == ledger["best"].get("sha"),
    }
    record(places, ledger, entry, action, spec, sha, False)
    return {"status": "refused", "detail": f"{action} {spec}: {verdict}: {' '.join(lines)}"[:DETAIL_WIDTH]}


def act(places: Places, action: str, params: dict[str, Any]) -> dict[str, Any]:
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
    end = hard_end()
    left = None if end is None else end - now() - 15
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

    number = len(list(places.experiments.glob("[0-9][0-9][0-9]"))) + 1
    exp = f"{number:03d}"
    directory = places.experiments / exp
    directory.mkdir(parents=True)
    write_bytes(directory / CANDIDATE, data)

    reason = static_check(directory / CANDIDATE)
    if reason is not None:
        (directory / "source_check.txt").write_text(reason + "\n")
        return refuse(places, ledger, action, spec, sha, "source_rejected",
                      "REFUSED by the task's source check: read last.error",
                      ["the task's source check refused work/candidate.py before anything ran:", reason],
                      started, exp)

    seconds = float(wanted) if left is None else min(float(wanted), left)
    seed = match.group("seed") or "101"
    argv = [TASK_PYTHON, str(TOOL), "--seconds", f"{seconds:.0f}", "--seed", seed, "--out", str(directory / "out")]
    if match.group("count"):
        argv += ["--count", match.group("count")]
    elif match.group("idx"):
        argv += ["--indices", match.group("idx")]
    elif match.group("file"):
        shutil.copyfile(places.workdir / match.group("file"), directory / "cases.json")
        argv += ["--cases", str(directory / "cases.json")]
    if action == "CHECK":
        argv.append("--correctness-only")

    # The tool reads the graded path alone: the candidate goes there for the
    # run, and the banked best goes back whatever happens.
    code: int | None = None
    tool_text = ""
    try:
        write_bytes(SUBMISSION, data)
        code, tool_text = run_tool(argv, directory, seconds)
    finally:
        restored = restore_submission(places)

    out = directory / "out"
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
    ms = rounded(summary.get("sweep_ms"), 2) if passed and action == "MEASURE" else None
    peak = summary.get("peak_allocated_bytes")
    gib = round(peak / 1024**3, 2) if isinstance(peak, (int, float)) and not isinstance(peak, bool) else None
    count = summary.get("case_count")
    contract = read_json(CONTRACT, {})
    full = (
        action == "MEASURE" and bool(match.group("all")) and isinstance(contract, dict)
        and count == contract.get("workloads")
    )
    error: list[str] | None = None
    if passed:
        status = "passed"
    elif timed_out:
        status = "timed_out"
        error = [f"the tool's budget of {seconds:.0f} s ran out before it finished; nothing was measured"]
        error += error_lines(out, tool_text)[: ERROR_LINES - 1]
    else:
        status = "failed"
        error = error_lines(out, tool_text, first_failure)

    best = ledger["best"]
    before = dict(best)
    tier = 0 if not passed else 3 if full else 2 if action == "MEASURE" else 1
    banked = new_best = False
    if passed:
        if tier > int(best.get("tier") or 0):
            banked = new_best = True
        elif tier == int(best.get("tier") or 0):
            if tier < 3:
                banked = True
            elif ms is not None and (best.get("ms") is None or ms < best["ms"]):
                banked = True
                new_best = best.get("ms") is None or ms <= best["ms"] * IMPROVEMENT_RATIO
    if banked:
        write_bytes(places.best, data)
        ledger["best"] = {"tier": tier, "ms": ms if tier == 3 else None, "sha": sha, "exp": exp,
                          "nrmse": rounded(worst, 5), "gib": gib}
        if new_best:
            ledger["improvements"] = int(ledger["improvements"]) + 1
        restored = restore_submission(places)
    refresh_mirror(places)

    # The verdict: short enough to be read whole where the receipt shows the
    # changed keys, and saying what the run did to the banked best.
    if passed and full:
        if banked and before.get("tier") == 3:
            verdict = (f"PASSED: NEW BANKED BEST {ms} ms (was {before.get('ms')})" if new_best
                       else f"PASSED {ms} ms: banked, within 1% of {before.get('ms')}")
        elif banked:
            verdict = f"PASSED: first full sweep banked, {ms} ms"
        else:
            verdict = f"PASSED {ms} ms: NOT banked, best is {before.get('ms')} ms"
    elif passed and action == "MEASURE":
        verdict = f"PASSED part sweep {ms} ms, {count} case(s): not ranked"
    elif passed:
        verdict = f"PASSED check on {count} case(s): not ranked"
    elif status == "timed_out":
        verdict = f"TIMED OUT after {seconds:.0f} s: nothing measured"
    else:
        verdict = "FAILED: read last.error" + (f" ({failed_cases} case(s) wrong)" if failed_cases else "")
    same = [run["exp"] for run in ledger["runs"] if run.get("sha") == sha and run.get("exp") and run.get("status") == status]
    if not passed and same and error is not None:
        error = (error + [f"the same file ended the same way before, as exp {', '.join(same[-3:])}"])[-(ERROR_LINES + 1):]

    entry = {
        "exp": exp, "run": f"{action} {spec} cand {sha}"[:VERDICT_WIDTH], "status": status, "passed": passed,
        "ms": ms, "nrmse": rounded(worst, 5), "gib": gib, "seconds": round(now() - started, 1),
        "verdict": verdict[:VERDICT_WIDTH], "error": error,
        "min_left": minutes_left(), "is_best": sha == ledger["best"].get("sha"),
    }
    record(places, ledger, entry, action, spec, sha, banked)

    words = [f"{action} {spec} exp {exp} cand {sha}: {verdict}"]
    if passed and worst is not None:
        words.append(f"nrmse {worst:.5f}")
    if passed and gib is not None:
        words.append(f"{gib} GiB")
    if not passed:
        words.append(f"logs exp/{exp}/out")
    time_left = minutes_left()
    words.append(f"took {entry['seconds']:.0f} s" + (f", {time_left} min left" if time_left is not None else ""))
    if restored.startswith("restore failed"):
        words.append(restored)
    return {"status": "ok", "detail": "; ".join(words)[:DETAIL_WIDTH]}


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
    if args.action not in ("CHECK", "MEASURE"):
        raise SystemExit(f"unknown action {args.action!r}; the actions are CHECK and MEASURE")
    params = json.loads(sys.stdin.read() or "{}")
    try:
        result = act(places, args.action, params)
    finally:
        restore_submission(places)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
