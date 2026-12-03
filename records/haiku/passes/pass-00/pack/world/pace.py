"""pace: the pacing module of a timed optimization world (layer 2, reasoning in
code over the record).

It reads the journal alone: each event's observation carries the clock, the
last run and the banked best, as the world script wrote them. In the status
it says the clock, live, since the status shows the observation of the last
paid action and the clock is what moves between actions. Beyond that it says a
line only while one of five conditions holds, each a pattern across the trace
that a player inside one edit does not see (the last three at most every fifth
paid action):

- no_bank:   a share of the clock is gone and nothing has passed a full sweep;
- unbanked:  the newest candidate differs from the banked best and the time
             left is close to the price of the full sweep that would bank it;
- stall:     many paid actions and much of the clock since the banked best
             last moved;
- vague:     the recent predictions named no reading of the observation;
- noise:     several timed results, and no pair that repeats one measurement,
             so the spread between two runs of the same thing is unknown.

It advises and never demands: nothing here refuses an action.
"""

from __future__ import annotations

import os
import time
from typing import Any

NAME = "pace"
CONSTITUTION = (
    "In a world that ends at a clock, the result is what is banked when the clock ends. "
    "Bank a valid result early, keep the price of one more full measurement in reserve, "
    "state the number each measurement should show, and when the best has not moved for a "
    "long stretch, go back to what the record says about where the total comes from."
)
MODE = "advise"

NO_BANK_SHARE = 0.30
STALL_ACTIONS = 15
STALL_SHARE = 0.25
VAGUE_WINDOW = 6
VAGUE_MIN = 4
SPECIFIC_KINDS = {"channel_eq", "channel_delta", "channel_cross", "verify", "aggregate", "win", "level_up"}


def _data(event: Any) -> dict[str, Any]:
    observation = getattr(event, "observation", None)
    if not isinstance(observation, dict):
        return {}
    data = observation.get("data", observation)
    return data if isinstance(data, dict) else {}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _minutes_left(data: dict[str, Any]) -> float | None:
    """The live clock when the daemon's environment names the deadline, else
    the clock of the last observation."""
    try:
        end = float(os.environ["DEADLINE_EPOCH"]) - float(os.environ.get("KW_RESERVE_SECONDS", "150"))
        return max(0.0, end - time.time()) / 60.0
    except (KeyError, ValueError):
        return _number((data.get("last") or {}).get("min_left"))


def _used(data: dict[str, Any]) -> float | None:
    total = _number((data.get("clock") or {}).get("min_total"))
    left = _number((data.get("last") or {}).get("min_left"))
    return None if total is None or left is None else max(0.0, total - left)


def _facts(view: Any) -> dict[str, Any]:
    events = [event for event in view.events]
    paid = [event for event in events if getattr(event, "counts_action", False) and event.action != "RESET"]
    last = _data(events[-1]) if events else {}
    total = _number((last.get("clock") or {}).get("min_total"))
    left = _minutes_left(last)
    used_share = None if not total or left is None else max(0.0, min(1.0, 1.0 - left / total))
    best = last.get("best") or {}
    runs = [(_data(event).get("last") or {}) for event in paid]
    full_seconds = [
        _number(run.get("seconds")) for run in runs
        if str(run.get("run", "")).startswith("MEASURE all") and run.get("status") in ("passed", "failed", "timed_out")
    ]
    full_seconds = [value for value in full_seconds if value]
    # The stretch since the banked best last moved.
    since_actions = 0
    used_then = 0.0
    for event in reversed(paid):
        if getattr(event, "level_before", None) is not None and event.levels_completed != event.level_before:
            used_then = _used(_data(event)) or 0.0
            break
        since_actions += 1
    used_now = None if total is None or left is None else total - left
    graded = [event for event in paid if getattr(event, "grade", ())][-VAGUE_WINDOW:]
    vague = sum(
        1 for event in graded
        if not any(getattr(item, "kind", "") in SPECIFIC_KINDS for item in event.grade)
    )
    timed = [str(run.get("run")) for run in runs if run.get("ms") is not None]
    last_run = runs[-1] if runs else {}
    return {
        "paid": len(paid), "total": total, "left": left, "used_share": used_share, "best": best,
        "last_sha": str(last_run.get("run", "")).rsplit(" ", 1)[-1] if last_run.get("exp") else None,
        "full_seconds": full_seconds[-1] if full_seconds else None,
        "since_actions": since_actions,
        "since_minutes": None if used_now is None else max(0.0, used_now - used_then),
        "improvements": int(last.get("improvements") or 0), "graded": len(graded), "vague": vague,
        "timed": len(timed), "repeated": len(timed) - len(set(timed)),
    }


def trigger(view: Any, pending: Any) -> str | None:
    if not view.events:
        return None
    facts = _facts(view)
    best, left, total = facts["best"], facts["left"], facts["total"]
    tier = int(best.get("tier") or 0)
    lines: list[str] = []
    if pending is None and left is not None:
        # The status shows the observation of the last paid action. The clock
        # is the one reading that moves between actions, so the status says
        # it live, every time.
        lines.append(
            f"the clock now: {left:.1f} min left in which a run may start (live, wall time; it runs whether "
            "you act or not)."
        )
    if facts["paid"] == 0:
        return " ".join(lines) if lines else None
    full = facts["full_seconds"]
    if tier < 3 and facts["used_share"] is not None and facts["used_share"] >= NO_BANK_SHARE:
        lines.append(
            f"{facts['used_share'] * 100:.0f}% of the clock is gone and no candidate has passed a full sweep "
            "(MEASURE cases=all), so nothing ranked is banked. Bank a plain correct one first; speed comes after."
        )
    last_sha = facts["last_sha"]
    if (
        left is not None and full and last_sha and last_sha != best.get("sha")
        and left * 60.0 < 2.2 * full + 60.0
    ):
        lines.append(
            f"about {left:.0f} min are left and a full sweep has cost about {full / 60.0:.1f} min. "
            f"Candidate {last_sha} is not the banked best ({best.get('sha')}): only a passing "
            "MEASURE cases=all banks it, and unmeasured work is not graded."
        )
    # A standing condition is said when it starts and then every fifth paid
    # action, never on every receipt: a line that is always there is not read.
    if (
        tier == 3 and total and facts["since_minutes"] is not None
        and facts["since_actions"] >= STALL_ACTIONS and facts["since_minutes"] >= STALL_SHARE * total
        and facts["since_actions"] % 5 == 0
    ):
        lines.append(
            f"{facts['since_actions']} paid actions and {facts['since_minutes']:.0f} min since the banked best last "
            f"moved ({best.get('ms')} ms, exp {best.get('exp')}). Before another edit, read what the record "
            "already says about where the sweep's time comes from, and write the next idea with the number it predicts."
        )
    if facts["graded"] >= VAGUE_WINDOW and facts["vague"] >= VAGUE_MIN and facts["paid"] % 5 == 0:
        lines.append(
            f"{facts['vague']} of the last {facts['graded']} predictions named no reading (only change or prose). "
            "Declare the readings you care about and predict their values: pass or fail, and the number with a band."
        )
    if facts["timed"] >= 4 and facts["repeated"] == 0 and facts["paid"] % 5 == 0:
        lines.append(
            f"{facts['timed']} timed results and no measurement was ever repeated, so the spread between two runs "
            "of the same file on the same cases is unknown; a difference inside that spread is not a difference."
        )
    return " ".join(lines) if lines else None


def demand(view: Any, pending: Any) -> None:
    return None


def telemetry(view: Any) -> dict[str, Any]:
    if not view.events:
        return {}
    facts = _facts(view)
    return {
        key: facts[key] for key in ("paid", "since_actions", "improvements", "vague", "graded", "timed", "repeated")
    } | {"best_tier": int(facts["best"].get("tier") or 0)}
