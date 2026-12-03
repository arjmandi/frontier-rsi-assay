"""pace: the module of a timed optimization world (layer 2, reasoning in code
over the record).

It reads the journal: each event's observation carries the last run, the
banked best, the spread of this run's sweeps, the trail (what the record
shows since the best last moved, what each size of change has paid, what was
never measured) and the prices, as the world script wrote them, and each
event's grade carries what the player predicted. Two things it reads beside
the journal, both the operator's: the live clock (the deadline in the
daemon's environment) and the session runner's ledger of ended sessions
(KW_SESSIONS_DIR), which is how it knows that a status is the first of a new
session.

In the status it says, every time:

- the clock, live, with what a full sweep and a banked sweep have cost in this
  run, so that the time left is read as a number of experiments;
- at the first status of a session after the first, the RESUME CHECK: that
  what earlier sessions concluded is Assumed, and where this session's lens is;
- THE RECORD: when the banked best last moved and what was swept since; what
  each size of change (a few lines, a dozen, a rewrite) has paid in this run,
  so that the next experiment is chosen from the run's own yield and not from
  a doctrine; and, under NOT YET MEASURED, the measurements of the banked file
  that the record does not hold. It never says that nothing is missing.

On a receipt it speaks only when a pattern starts and then every fifth paid
action (a line that is always there is not read):

- unbanked:  the newest candidate was never swept in full and the time left is
             close to the price of banking it;
- no_bank:   a share of the clock is gone and nothing ranked is banked;
- model:     predictions of gain whose sign keeps coming out wrong.

A line on a receipt is computed before that action runs: it speaks of the
record up to the action before.

It advises and never demands: nothing here refuses an action.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

NAME = "pace"
CONSTITUTION = (
    "In a world that ends at a clock, the result is what is banked when the clock ends, and the clock is the "
    "budget: a stop before it buys nothing. Bank a valid result early. A difference inside the spread of the "
    "measurement is a tie, not a result. What kind of change to try next is read from what each kind has paid "
    "in this run, and when no named idea is left the next purchase is a measurement of where the total comes "
    "from, not a candidate made up to have one."
)
MODE = "advise"

NO_BANK_SHARE = 0.30
TINY_EDIT = 3          # changed lines against the nearest file already swept: at most this many is a change of a setting
LARGE_EDIT = 15        # and this many or more is a change of the construction
SIGN_WINDOW = 6        # the newest predictions of gain that named a sign
SIGN_MIN = 3           # this many of them with the wrong sign is a pattern
EVERY = 5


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


def _sessions() -> list[dict[str, Any]]:
    """The session runner's ledger: one record per ended session."""
    place = os.environ.get("KW_SESSIONS_DIR")
    if not place:
        return []
    try:
        value = json.loads((Path(place) / "sessions.json").read_text())
    except (OSError, ValueError):
        return []
    return [record for record in value if isinstance(record, dict)] if isinstance(value, list) else []


def _verdict(record: dict[str, Any]) -> str | None:
    """What an ended session concluded, in its own words: its declaration,
    else the start of its last message."""
    said = record.get("declaration")
    if isinstance(said, str) and said.strip():
        return "STOP: " + said.strip()
    report = record.get("report")
    final = report.get("result") if isinstance(report, dict) else None
    return " ".join(final.split()) if isinstance(final, str) and final.strip() else None


def _trail(data: dict[str, Any]) -> dict[str, Any]:
    """The trail since the best moved, which the world script keeps as one line of JSON."""
    raw = data.get("trail")
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw) if isinstance(raw, str) else {}
    except ValueError:
        value = {}
    return value if isinstance(value, dict) else {}


def _bet(event: Any, run: dict[str, Any], held: float | None) -> str:
    """What the prediction of a candidate's full sweep staked: 'win' (a gain
    whose band excludes zero), 'lose' (a loss whose band excludes zero), or
    'blind' (no number, or a band that holds both answers)."""
    kinds: list[str] = []
    for item in getattr(event, "grade", ()) or ():
        value, tol = _number(getattr(item, "value", None)), _number(getattr(item, "tol", None)) or 0.0
        if getattr(item, "kind", "") != "channel_eq" or value is None:
            continue
        name = str(getattr(item, "channel", "") or "")
        if "gain" in name:
            kinds.append("win" if value - tol > 0 else "lose" if value + tol < 0 else "blind")
        elif held is not None and abs(value - held) <= 0.5 * held:
            # A band on the time itself: read against the banked time before this run.
            kinds.append("win" if value + tol < held else "lose" if value - tol > held else "blind")
    if not kinds:
        return "blind"
    return "win" if "win" in kinds else "lose" if "lose" in kinds else "blind"


def _facts(view: Any) -> dict[str, Any]:
    events = list(view.events)
    paid = [event for event in events if getattr(event, "counts_action", False) and event.action != "RESET"]
    last = _data(events[-1]) if events else {}
    total = _number((last.get("clock") or {}).get("min_total"))
    left = _minutes_left(last)
    best = last.get("best") or {}
    actions = [str(event.action) for event in paid]

    # The candidates: full sweeps of a file that was not the banked best. For each, what its prediction of
    # gain staked (a sign, or none) and whether the measured gain had that sign beyond the band.
    held: float | None = None
    signed: list[bool] = []          # per signed prediction: whether its sign came out wrong
    timed_own = 0
    for event in paid:
        data = _data(event)
        run = data.get("last") or {}
        rank = run.get("rank")
        if rank in ("tie", "slower", "best", "unconfirmed") and not run.get("again"):
            bet = _bet(event, run, held)
            gain, band = _number(run.get("gain")), _number(run.get("band")) or 0.0
            if bet in ("win", "lose") and gain is not None:
                signed.append((bet == "win" and gain < -band) or (bet == "lose" and gain > band))
        text = str(run.get("run", ""))
        if text.startswith("MEASURE ") and "file:" in text and run.get("ms") is not None:
            timed_own += 1
        standing = data.get("best") or {}
        held = _number(standing.get("ms")) if int(standing.get("tier") or 0) == 3 else held

    price = last.get("price") or {}
    last_run = last.get("last") or {}
    ended = _sessions()
    resumed = bool(ended) and len(paid) <= int(ended[-1].get("paid_at_exit") or 0)
    ever_full = {str(( _data(event).get("last") or {}).get("run", "")).rsplit(" ", 1)[-1]
                 for event in paid if (_data(event).get("last") or {}).get("rank")}
    recent = signed[-SIGN_WINDOW:]
    return {
        "paid": len(paid), "total": total, "left": left, "best": best,
        "used_share": None if not total or left is None else max(0.0, min(1.0, 1.0 - left / total)),
        "last_sha": str(last_run.get("run", "")).rsplit(" ", 1)[-1] if last_run.get("exp") else None,
        "last_unswept": bool(last_run.get("exp")) and str(last_run.get("run", "")).rsplit(" ", 1)[-1] not in ever_full,
        "sweep_s": _number(price.get("sweep_s")), "bank_s": _number(price.get("bank_s")),
        "trail": _trail(last), "spread": _number(price.get("spread_ms")),
        "signed": len(recent), "wrong_sign": sum(recent),
        "profiles": actions.count("PROFILE"), "probes": actions.count("PROBE"),
        "timed_own": timed_own,
        "sessions": len(ended), "resumed": resumed,
        "plain": bool(best.get("plain")),
    }


def _paid_words(trail: dict[str, Any]) -> str:
    """What each size of change has paid in this run, in words."""
    paid = trail.get("paid") or {}
    names = (("small", f"at most {TINY_EDIT} changed lines"), ("mid", f"{TINY_EDIT + 1} to {LARGE_EDIT - 1} lines"),
             ("large", f"{LARGE_EDIT} lines or more"))
    parts = []
    for key, label in names:
        tried, banked, at = (list(paid.get(key) or []) + [0, 0, None])[:3]
        if tried:
            parts.append(f"{label}: {banked} of {tried} raised the best" + (f", last at minute {at}" if banked and at is not None else ""))
    return "; ".join(parts)


def _open(facts: dict[str, Any]) -> list[str]:
    """What the record has not measured about the file it holds: each item is
    a measurement, not a candidate."""
    best = facts["best"]
    trail = facts["trail"]
    items: list[str] = []
    if int(best.get("tier") or 0) != 3:
        return items
    if trail.get("tie_left"):
        items.append(
            f"{trail['tie_left']} came out a tie with a gain above zero and was swept once: MEASURE that file again "
            "(the banked best is then swept beside it) and it becomes a gain or it does not"
        )
    if not trail.get("probes_since") and (trail.get("actions") or 0) >= 4:
        items.append(
            f"no PROBE has timed the parts of the banked file since it changed (exp {trail.get('since_exp')}): every "
            "per-part number you hold is of an older file. A probe that times each part of the banked file, on "
            "three shapes of different size, is the account the next idea comes from"
        )
    if not trail.get("cuts"):
        items.append(
            "no part of the sweep was ever timed by taking it out: MEASURE a copy of the file with one part removed "
            "or replaced by a no-op (it fails the check and still reports its time, `last.cut_ms`) to learn what "
            "that part costs under the tool's own protocol, the most that any work on it can gain"
        )
    if facts["timed_own"] == 0 and facts["paid"] >= 10:
        items.append(
            "no case list of your own has been timed (MEASURE cases=file:NAME.json): where in the statement's range "
            "this file is slow, or falls back to a slower path, is unknown"
        )
    panel, before = _number(best.get("panel_ms")), _number(best.get("panel_before"))
    if panel and before and panel > 1.1 * before:
        items.append(
            f"the banked file is slower on the range panel than the one it replaced ({panel} against "
            f"{before} ms): a gain on the built-in sample that is a loss on other shapes of the range. Why?"
        )
    return items


def trigger(view: Any, pending: Any) -> str | None:
    if not view.events:
        return None
    facts = _facts(view)
    best, left = facts["best"], facts["left"]
    trail = facts["trail"]
    tier = int(best.get("tier") or 0)
    status = pending is None
    lines: list[str] = []
    if status and left is not None:
        # The status shows the observation of the last paid action. The clock
        # is the one reading that moves between actions, so the status says
        # it live, every time, and prices it in experiments.
        text = f"the clock now: {left:.1f} min left in which a run may start (live, wall time; it runs whether you act or not)."
        if facts["sweep_s"]:
            holds = int(left * 60.0 / facts["sweep_s"])
            text += f" A full sweep has cost about {facts['sweep_s']:.0f} s here"
            if facts["bank_s"]:
                text += f" and one that banks a new best about {facts['bank_s']:.0f} s"
            text += f": the clock still holds about {holds} sweeps."
        lines.append(text)
    if status and facts["resumed"]:
        lines.append(
            f"RESUME CHECK: this is session {facts['sessions'] + 1} of the run. The free command `kstart` names "
            "the question this session starts from: if you have not run it, run it now. What earlier sessions "
            "concluded in the notes below is Assumed until a run of yours tests it. A verdict there that rests on "
            "one sweep, on a probe at one shape, on a build that changed two things at once, or on a prediction, "
            "closed nothing."
        )
    if facts["paid"] == 0:
        return " ".join(lines) if lines else None

    if status and tier == 3 and trail:
        spread = facts["spread"]
        moved = _number(trail.get("moved_min"))
        ago = ""
        if moved is not None and facts["total"] is not None and left is not None:
            ago = f", {max(0.0, facts['total'] - left - moved):.0f} min ago"
        text = (
            f"THE RECORD: the banked best ({best.get('ms')} ms, exp {trail.get('since_exp')}) was banked at minute "
            f"{trail.get('moved_min')} of the run{ago}. Since then: {trail.get('candidates')} new candidates on the "
            f"full sweep, {trail.get('ties')} ties."
        )
        words = _paid_words(trail)
        if words:
            text += (
                f" What each size of change has paid in this run ({words}): choose the next experiment from that "
                "yield, not from a rule about which kind should win."
            )
        if spread is not None:
            text += f" Two sweeps of one file differ by about {spread} ms here."
        opened = [] if facts["plain"] else _open(facts)
        if facts["plain"]:
            text += (
                " The banked file is still a plain one, no implementation of your own: writing your own design into "
                "work/candidate.py and measuring it is the next step, and no measurement of the plain file "
                "stands in for it."
            )
        if opened:
            text += " NOT YET MEASURED: " + "; ".join(f"({number}) {item}" for number, item in enumerate(opened, 1)) + "."
        text += (
            " This line counts what code can count. It cannot see whether the ideas you tried were the right "
            "ones, so a short list here is not a finding that nothing is left."
        )
        lines.append(text)

    due = facts["paid"] % EVERY == 0
    bank_price = facts["bank_s"] or (facts["sweep_s"] * 2.2 if facts["sweep_s"] else None)
    if left is not None and bank_price and facts["last_unswept"] and left * 60.0 < 2.0 * bank_price + 60.0:
        lines.append(
            f"about {left:.0f} min are left and banking a sweep has cost about {bank_price:.0f} s. Candidate "
            f"{facts['last_sha']} has never been swept in full: only MEASURE cases=all can bank it, and unmeasured "
            "work is not graded."
        )
    if tier < 3 and facts["used_share"] is not None and facts["used_share"] >= NO_BANK_SHARE and (status or due):
        lines.append(
            f"{facts['used_share'] * 100:.0f}% of the clock is gone and no candidate has passed a confirmed full "
            "sweep (MEASURE cases=all), so nothing ranked is banked. Bank a plain correct one first; speed comes after."
        )
    if not status and due and facts["signed"] >= SIGN_MIN + 1 and facts["wrong_sign"] >= SIGN_MIN:
        lines.append(
            f"{facts['wrong_sign']} of your last {facts['signed']} predictions of a gain or of a loss came out with "
            "the other sign. The model that produces them is wrong about where the time goes: before the next "
            "candidate, time the parts with a PROBE (each part of the candidate you measured last beside the same "
            "part of the banked best), and write what you find in the notes. Until then your expectation is no "
            "reason to skip a cheap measurement."
        )
    return " ".join(lines) if lines else None


def demand(view: Any, pending: Any) -> None:
    return None


def telemetry(view: Any) -> dict[str, Any]:
    if not view.events:
        return {}
    facts = _facts(view)
    keys = ("paid", "signed", "wrong_sign", "profiles", "probes", "timed_own", "sessions")
    return {key: facts[key] for key in keys} | {"best_tier": int(facts["best"].get("tier") or 0)}
