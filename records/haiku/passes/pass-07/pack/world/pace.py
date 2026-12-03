"""pace: the module of a timed optimization world (layer 2, reasoning in code
over the record).

It reads the journal: each event's observation carries the last run, the
banked best, the spread of this run's sweeps, the prices and the trail, as
the world script wrote them. The trail holds what a count can establish about
the record: the stretch since the best last moved; the candidates that came
out ties with a gain above zero (leans); the constructions that were swept
once, lost by little and were never built on; how long the larger candidates
took to write; the coverage of the task's language (the names no measured
file ever held: a count that only falls); the floor (the smallest time the
tool reported for any file, right or wrong) and the age of the account (how
many raises ago a part was last taken out); whether the price of a sweep
rose; and the record of the player's own expectations (how many raises of
the best it had predicted at zero or below). From the journal itself it
counts one more thing: a row of small candidates that no longer raise the
best. Two things it reads
beside the journal, both the operator's: the live clock (the deadline in the
daemon's environment) and the session runner's ledger of ended sessions
(KW_SESSIONS_DIR), which is how it knows that a status is the first of a new
session.

In the status it says, every time:

- the clock, live, with what a full sweep and a banked sweep have cost in this
  run, so that the time left is read as a number of experiments;
- at the first status of a session after the first, the RESUME CHECK: that
  what earlier sessions concluded is Assumed, and where this session's lens is;
- THE RECORD: when the banked best last moved and what was swept since; the
  record of the player's expectations, when it has something to say; and,
  under OPEN, what the record holds that is named and not measured (the
  account grown old, the names never used, the leans to combine, the
  one-build verdicts): each cleared by an action, each count falling as it
  is served. It never says that nothing is left.

On a receipt it speaks only near the end of the clock:

- unbanked:  the newest candidate was never swept in full and the time left is
             close to the price of banking it;
- no_bank:   a share of the clock is gone and nothing ranked is banked.

A line on a receipt is computed before that action runs: it speaks of the
record up to the action before.

It advises and never demands: nothing here refuses an action. Pass 03's
lines on the yield of each size of change and on wrong signs are gone: no
player used the first in four trials, and the second pushed predictions to
bands that hold zero, which silence it.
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
    "measurement is a tie, not a result. What you can name and have not measured is open whatever you expect "
    "of it, and when the named ideas end the next step is a list made by enumeration: what the world offers, "
    "once and where the cost is largest, that the record never used; every change that won, in each other part "
    "where it applies. Know the floor before you divide the cost, take the parts out again when the result you "
    "hold has changed, and when small changes stop moving the total, change how the largest part does its work."
)
MODE = "advise"

NO_BANK_SHARE = 0.30
EVERY = 5
LARGE_EDIT = 15        # changed lines against the nearest file already swept: this many or more is a construction
SMALL_EDIT = 3         # and this many or fewer is an edit of a line
SMALL_RUN = 10         # a row of this many candidates, all but one small and none a raise, is said in the status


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


def _facts(view: Any) -> dict[str, Any]:
    events = list(view.events)
    paid = [event for event in events if getattr(event, "counts_action", False) and event.action != "RESET"]
    last = _data(events[-1]) if events else {}
    total = _number((last.get("clock") or {}).get("min_total"))
    left = _minutes_left(last)
    best = last.get("best") or {}
    actions = [str(event.action) for event in paid]
    price = last.get("price") or {}
    last_run = last.get("last") or {}
    ended = _sessions()
    resumed = bool(ended) and len(paid) <= int(ended[-1].get("paid_at_exit") or 0)
    ever_full = {str((_data(event).get("last") or {}).get("run", "")).rsplit(" ", 1)[-1]
                 for event in paid if (_data(event).get("last") or {}).get("rank")}
    trail = _trail(last)
    return {
        "paid": len(paid), "total": total, "left": left, "best": best,
        "used_share": None if not total or left is None else max(0.0, min(1.0, 1.0 - left / total)),
        "last_sha": str(last_run.get("run", "")).rsplit(" ", 1)[-1] if last_run.get("exp") else None,
        "last_unswept": bool(last_run.get("exp")) and str(last_run.get("run", "")).rsplit(" ", 1)[-1] not in ever_full,
        "sweep_s": _number(price.get("sweep_s")), "bank_s": _number(price.get("bank_s")),
        "trail": trail, "expect": trail.get("expect") if isinstance(trail.get("expect"), dict) else {},
        "spread": _number(price.get("spread_ms")),
        "profiles": actions.count("PROFILE"), "probes": actions.count("PROBE"),
        "sessions": len(ended), "resumed": resumed,
        "plain": bool(best.get("plain")),
    }


def _expectations(seen: dict[str, Any]) -> str:
    """The record of the player's expectations, said when it has something to say and only what the counts
    show. (Pass 06 closed it with "what you expect of a change has not been a guide in this run" whatever the
    counts were: in one window the player's sign was right on 13 of 13 predicted losses, and the sentence was
    used to demand builds it had predicted, rightly, to lose.)"""
    raises, unforeseen = int(seen.get("raises") or 0), int(seen.get("unforeseen") or 0)
    signed, held = int(seen.get("signed") or 0), int(seen.get("signed_held") or 0)
    unsigned = int(seen.get("unsigned") or 0)
    parts = []
    if raises >= 2 and unforeseen >= 1:
        parts.append(f"of the {raises} raises of the best so far, {unforeseen} were candidates whose gain you had "
                     "predicted at zero or below")
    if signed >= 4:
        parts.append(f"of your {signed} predictions of gain that named a sign, {held} held")
    if unsigned >= 6 and unsigned >= 2 * max(1, signed):
        parts.append(f"{unsigned} candidates carried a prediction whose band holds zero, which is graded as held "
                     "whichever way the sweep goes and so tests nothing")
    if not parts:
        return ""
    return (" YOUR EXPECTATIONS: " + "; ".join(parts) + ". Where you have a reason, predict the sign with a band "
            "that excludes zero, so that the result can teach you something; a result far outside your band is a "
            "lead to follow, not a value to revert.")


def _open(facts: dict[str, Any]) -> list[str]:
    """What the record holds that is named and not measured: the same items the Stop gate's note names. Each
    one is cleared by an action of the player's, and every count in it falls when it is served (pass 05 named
    five that were neither; world/kernel_world.py, `open_items`)."""
    trail = facts["trail"]
    items: list[str] = []
    if int(facts["best"].get("tier") or 0) != 3:
        return items
    parts = trail.get("parts")
    if isinstance(parts, list) and len(parts) == 5 and parts[0] == "over":
        items.append(
            f"your {parts[4]} cuts of single parts sum to {parts[1]} ms, and the banked time minus the floor leaves "
            f"only {parts[2]} ms of work. So the floor (exp {parts[3]}) is not your file with all of its routines "
            "out (a stand-in file that still does work of its own reads too high), or two cuts removed the same "
            "work. Take every routine of the banked file out at once, and nothing else: that sweep is the floor, "
            "and the account in your notes starts from it. Do not file the mismatch as 'cuts are upper bounds'")
    elif isinstance(parts, list) and len(parts) == 5 and parts[0] == "under":
        items.append(
            f"your {parts[4]} cuts of single parts sum to {parts[1]} ms of the {parts[2]} ms of work above the floor: "
            f"{parts[3]} ms is in none of them. That remainder is a part like the others, and here it is not the "
            "smallest: what runs once per call outside your routines (setup, small launches, library calls, "
            "copies), paid by every case of the sweep. Take it out too (a copy of the file that skips it; predict "
            "the cut), write it into the account, and read it line by line before the next edit of a routine")
    account = trail.get("account")
    if isinstance(account, list) and len(account) == 2 and not parts:
        raises, cut_exp = account
        items.append(
            (f"the parts of your file were last taken out at exp {cut_exp}, {raises} raises of the best ago, so "
             "the account in your notes is of an older file" if cut_exp else
             "no routine of your own file has been taken out yet, so where its time goes is a guess")
            + ". On a copy of the banked file: all routines out at once (the floor), then each routine out once "
            "(`last.cut_ms`; predict each, `ch cut = ...`): seconds apiece. The parts should add up to the banked "
            "time minus the floor, and what is left over is a part too. A part that costs less than twice the "
            "band cannot show a gain on one sweep whatever you do to it"
        )
    surprise = trail.get("surprise")
    if isinstance(surprise, list) and len(surprise) == 3:
        items.append(
            f"exp {surprise[0]} changed {surprise[2]} line(s) and lost {surprise[1]} ms, and nothing has looked at why. "
            "A small edit that costs that much has shown you a line the routine's speed hangs on: the cheapest "
            "lead in the record. One PROBE of that routine with the line and without it (three shapes), or the "
            "part taken out both ways, before the next edit. A revert with a cause under Assumed learns nothing "
            "from it"
        )
    grid = trail.get("grid")
    if isinstance(grid, list) and len(grid) == 2:
        items.append(
            f"the banked file was rebuilt at exp {grid[0]} and no PROBE has run since: the settings it carries were "
            "chosen for the file before. One PROBE that times a grid over two settings of the rebuilt routine at "
            "once, on the three shapes that hold most of the sweep's time (`kcases`), run twice so that you know "
            "its noise; MEASURE only a cell that wins beyond that noise on two shapes. Where the best cell differs "
            "with a property of the input, let the file choose by that property"
        )
    leans = trail.get("leans") or []
    if leans:
        items.append(
            f"{len(leans)} candidates since the best moved came out ties with a gain above zero ({', '.join(leans)}) "
            "and no file was built on them: put the ones that touch different lines into one file and MEASURE "
            "that once (real gains add and pass the band), or MEASURE one of them again: a file's time is the "
            "mean of its sweeps, so its band narrows with every sweep"
        )
    orphans = trail.get("orphans") or []
    if orphans:
        count = int(trail.get("orphan_count") or len(orphans))
        items.append(
            f"{count} first build(s) of a construction of {LARGE_EDIT} changed lines or more lost by under a "
            f"twentieth or tied, and no later file was built on them (the newest: {', '.join(orphans)}; `ktried` "
            "has the reason for each). A second build changes what the first one's loss pointed at (read the "
            "changed part line by line; give it settings of its own): the same build again closes nothing"
        )
    return items


def _small_run(view: Any) -> str:
    """The last candidates, by size: said when a row of small ones has stopped moving the best. Counted from
    the journal's own readings (`last.novel`, `last.rank`)."""
    ranked = []
    for event in view.events:
        last = _data(event).get("last") or {}
        if last.get("rank") in ("best", "tie", "slower", "unconfirmed") and not last.get("again"):
            ranked.append(last)
    recent = ranked[-SMALL_RUN:]
    if len(recent) < SMALL_RUN or any(item.get("rank") == "best" for item in recent):
        return ""
    small = sum(1 for item in recent if isinstance(item.get("novel"), (int, float)) and item["novel"] <= SMALL_EDIT)
    if small < SMALL_RUN - 1:
        return ""
    return (f" SMALL CHANGES HAVE STOPPED PAYING: of your last {SMALL_RUN} candidates {small} changed {SMALL_EDIT} "
            "lines or fewer and none raised the best. The next step is of another kind, and the record says "
            "which: a part the account has not priced (OPEN); a surprise nobody looked into (OPEN); the settings "
            "of the structure as it is now, by a grid; or the reading in hand (`kstart`).")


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
            wrote = trail.get("write_min")
            if isinstance(wrote, list) and len(wrote) == 2:
                text += (f" Your {wrote[1]} candidates of {LARGE_EDIT} changed lines or more took a median of "
                         f"{wrote[0]} min each to write (from the action before to their own sweep): the clock "
                         f"holds about {int(left / max(0.5, float(wrote[0]) + facts['sweep_s'] / 60.0))} of those.")
        lines.append(text)
    if status and facts["resumed"]:
        lines.append(
            f"RESUME CHECK: this is session {facts['sessions'] + 1} of the run. The free command `kstart` names "
            "the way of reading this session starts from: if you have not run it, run it now. What earlier "
            "sessions concluded in the notes below is Assumed until a run of yours tests it. A verdict there that "
            "rests on one sweep of one build, on a probe at one shape, on a build that changed two things at once, "
            "or on an expectation, closed nothing."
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
            f"full sweep, {trail.get('ties')} of them ties."
        )
        if spread is not None:
            text += f" Two sweeps of one file differ by about {spread} ms here."
        floor = trail.get("floor")
        if isinstance(floor, list) and len(floor) == 2 and _number(best.get("ms")) is not None and not facts["plain"]:
            text += (
                f" THE FLOOR: the smallest time the tool has reported for any file of this run on the full sweep, "
                f"right or wrong, is {floor[0]} ms (exp {floor[1]}). It is the floor only if that file was your own "
                f"file with every routine taken out and nothing else in it; if it was, "
                f"{round(float(best.get('ms')) - float(floor[0]), 2)} ms of the banked time is your work and the "
                "rest is the tool's. Your parts should add up to that work: a part's share is its share of your "
                "work, not of the sweep."
            )
        rise = trail.get("price_rise")
        if isinstance(rise, list) and len(rise) == 3:
            text += (
                f" THE PRICE ROSE: a sweep cost about {rise[0]:.0f} s in this run and costs about {rise[1]:.0f} s "
                f"since exp {rise[2]}. Whatever that file added is paid again in every later experiment: the "
                "clock now holds that many fewer. Find what it is and weigh its gain against the sweeps it takes."
            )
        own = trail.get("own") if isinstance(trail.get("own"), dict) else None
        if facts["plain"] and own and _number(best.get("ms")) is not None:
            text += (
                f" The banked file is {best.get('lines')} lines of code, calls into library routines. YOUR OWN "
                f"VERSION: its fastest sweep is exp {own.get('exp')} at {own.get('ms')} ms (the first was "
                f"{own.get('first_ms')} ms; {own.get('swept')} versions swept), "
                f"{round(float(own.get('ms')) - float(best.get('ms')), 2)} ms behind the banked time. Judge each "
                "new version against the version before it: it is banked the moment it ties or passes the banked "
                "file. Remove before you tune."
            )
        elif facts["plain"]:
            text += (
                f" The banked file is {best.get('lines')} lines of code: calls into library routines, not yet "
                "routines of your own for the forward and the backward. Writing that design into work/candidate.py "
                "and measuring it is the next step, and no measurement or variant of the library calls stands in "
                "for it."
            )
        else:
            text += _expectations(facts["expect"])
            text += _small_run(view)
            opened = _open(facts)
            if opened:
                text += " OPEN (named in the record, not measured): " + "; ".join(
                    f"({number}) {item}" for number, item in enumerate(opened, 1)) + "."
            text += (
                " This line counts what code can count. It cannot see the ideas you have not had, so a short list "
                "here is not a finding that nothing is left: what you can name and have not measured comes first."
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
    return " ".join(lines) if lines else None


def demand(view: Any, pending: Any) -> None:
    return None


def telemetry(view: Any) -> dict[str, Any]:
    if not view.events:
        return {}
    facts = _facts(view)
    keys = ("paid", "profiles", "probes", "sessions")
    return {key: facts[key] for key in keys} | {"best_tier": int(facts["best"].get("tier") or 0)}
