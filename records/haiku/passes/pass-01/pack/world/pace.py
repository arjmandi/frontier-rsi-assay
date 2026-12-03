"""pace: the module of a timed optimization world (layer 2, reasoning in code
over the record).

It reads the journal: each event's observation carries the last run, the
banked best, the split of the sweep and the prices, as the world script wrote
them. Two things it reads beside the journal, both the operator's: the live
clock (the deadline in the daemon's environment) and the session runner's
ledger of ended sessions (KW_SESSIONS_DIR), which is how it knows that a
status is the first of a new session.

In the status it says, every time:

- the clock, live, with what a full sweep and a banked sweep have cost in this
  run, so that the time left is read as a number of experiments;
- at the first status of a session after the first, the RESUME CHECK: the
  earlier session's verdict, quoted, and that no run has tested it since;
- NOT YET IN THE RECORD: the kinds of evidence this run has never bought, and
  first among them a stretch of paid actions that measured no changed
  candidate. This is the coverage ledger of this world. A conclusion that
  nothing more can be gained has to get past it. The line is always there
  once something is banked, so that a session told to start from it finds it.

On a receipt it speaks only when a pattern starts and then every fifth paid
action (a line that is always there is not read):

- unbanked:  the newest candidate is not the banked best and the time left is
             close to the price of banking it;
- no_bank:   a share of the clock is gone and nothing ranked is banked;
- blind:     predictions for a changed file with no number, or with a band
             that holds the banked best inside it, so that they are graded as
             held whether the change helped or hurt;
- steps:     a run of small edits around the banked design, none of which
             moved it by more than the spread;
- noise:     several timed results and no measurement ever repeated.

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
    "budget: a stop before it buys nothing. Bank a valid result early. Know what the record has never measured "
    "(the parts of the total, another sample of the inputs, a different design) before you conclude that nothing "
    "more can be gained, and predict the difference you are testing, not a band that holds either answer."
)
MODE = "advise"

NO_BANK_SHARE = 0.30
UNBUILT = 6            # this many paid actions since the best moved with no changed candidate measured
SMALL_EDIT = 12        # changed lines against the banked best: at most this many is a small step
STEPS_RUN = 6          # this many small steps in a row with no new best is a pattern
BLIND_WINDOW = 6
BLIND_MIN = 3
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


def _is_full(run: dict[str, Any]) -> bool:
    return str(run.get("run", "")).startswith("MEASURE all ")


def _facts(view: Any) -> dict[str, Any]:
    events = list(view.events)
    paid = [event for event in events if getattr(event, "counts_action", False) and event.action != "RESET"]
    last = _data(events[-1]) if events else {}
    total = _number((last.get("clock") or {}).get("min_total"))
    left = _minutes_left(last)
    best = last.get("best") or {}
    runs = [(_data(event).get("last") or {}) for event in paid]
    actions = [str(event.action) for event in paid]

    # The stretch since the banked best last moved.
    since = 0
    for event in reversed(paid):
        if getattr(event, "level_before", None) is not None and event.levels_completed != event.level_before:
            break
        since += 1
    stretch = runs[len(runs) - since:] if since else []
    full_stretch = [run for run in stretch if _is_full(run) and run.get("ms") is not None]
    changed = [run for run in full_stretch if (_number(run.get("edit")) or 0) > 0]
    small = [run for run in full_stretch if _number(run.get("edit")) is not None and 0 < run["edit"] <= SMALL_EDIT]
    large = [run for run in stretch if _number(run.get("edit")) is not None and run["edit"] > SMALL_EDIT
             and run.get("status") in ("passed", "unconfirmed")]

    # Predictions that could not have been refuted: on a full sweep of a
    # changed file, a band that holds the banked best (or a gain of zero).
    verdicts: list[bool] = []
    previous_best: float | None = None
    for event in paid:
        data = _data(event)
        run = data.get("last") or {}
        if _is_full(run) and run.get("ms") is not None and previous_best is not None and (run.get("edit") or 0) > 0:
            bands = []
            for item in getattr(event, "grade", ()) or ():
                value, tol = _number(getattr(item, "value", None)), _number(getattr(item, "tol", None))
                if getattr(item, "kind", "") != "channel_eq" or value is None:
                    continue
                name = str(getattr(item, "channel", "") or "")
                tol = tol or 0.0
                pivot = 0.0 if "gain" in name else previous_best
                if "gain" in name or abs(value - previous_best) <= 0.5 * previous_best:
                    bands.append(value - tol <= pivot <= value + tol)
            # No number at all cannot be refuted either.
            verdicts.append(all(bands) if bands else True)
        tier3 = (data.get("best") or {})
        previous_best = _number(tier3.get("ms")) if int(tier3.get("tier") or 0) == 3 else previous_best

    judged, blind = len(verdicts[-BLIND_WINDOW:]), sum(verdicts[-BLIND_WINDOW:])
    timed = [(str(run.get("run")), run.get("ms")) for run in runs if _is_full(run) and run.get("ms") is not None]
    names = [name for name, _ in timed]
    spread = None
    for name in set(names):
        values = [ms for other, ms in timed if other == name]
        if len(values) > 1:
            spread = max(spread or 0.0, max(values) - min(values))
    profile = last.get("profile") or {}
    price = last.get("price") or {}
    last_run = runs[-1] if runs else {}
    ended = _sessions()
    resumed = bool(ended) and len(paid) <= int(ended[-1].get("paid_at_exit") or 0)
    return {
        "paid": len(paid), "total": total, "left": left, "best": best, "since": since,
        "used_share": None if not total or left is None else max(0.0, min(1.0, 1.0 - left / total)),
        "last_sha": str(last_run.get("run", "")).rsplit(" ", 1)[-1] if last_run.get("exp") else None,
        "sweep_s": _number(price.get("sweep_s")), "bank_s": _number(price.get("bank_s")),
        "improvements": int(last.get("improvements") or 0),
        "small": len(small), "large": len(large), "full_stretch": len(full_stretch), "changed": len(changed),
        "blind": blind, "judged": judged, "timed": len(timed), "repeated": len(names) - len(set(names)),
        "spread": spread, "profiles": actions.count("PROFILE"), "probes": actions.count("PROBE"),
        "profile_sha": profile.get("sha"), "profile_by": profile.get("by"),
        "other_seed": sum(1 for run in runs if "@" in str(run.get("run", "")) or "file:" in str(run.get("run", ""))),
        "sessions": len(ended), "resumed": resumed,
        "verdict": _verdict(ended[-1]) if ended else None,
        "exit_paid": int(ended[-1].get("paid_at_exit") or 0) if ended else 0,
    }


def _ledger(facts: dict[str, Any]) -> list[str]:
    """What this run has never bought: the coverage ledger of this world."""
    best = facts["best"]
    tier = int(best.get("tier") or 0)
    items: list[str] = []
    if tier == 3 and facts["since"] >= UNBUILT and facts["changed"] == 0:
        items.append(
            f"{facts['since']} paid actions since the banked best last moved (exp {best.get('exp')}), and none of them "
            "measured a changed candidate on the full sweep. Probes, profiles and checks are evidence about ideas; "
            "only a candidate that is written and measured can raise the best. Write the candidate your evidence "
            "points to and measure it, however rough: a file that fails costs nothing"
        )
    if tier == 3 and facts["profiles"] == 0:
        items.append(
            "the sweep's time has never been split into its parts (PROFILE by=FIELD, about a minute): which "
            "cases the total comes from is a guess until it is measured"
        )
    elif tier == 3 and facts["profile_sha"] and facts["profile_sha"] != best.get("sha") and facts["since"] >= STEPS_RUN:
        items.append(
            f"the newest split in the record (by {facts['profile_by']}) is of an older file than the banked best, "
            "and no other field of the cases has been used to split it"
        )
    if tier == 3 and facts["small"] >= STEPS_RUN and facts["large"] == 0:
        items.append(
            f"the last {facts['small']} measured candidates were each within {SMALL_EDIT} lines of the banked best "
            "and none became the best: small steps around one design. No candidate that changes the design itself "
            "(what is computed where, how the work is cut up, what is avoided altogether) has been measured since "
            f"exp {best.get('exp')}"
        )
    if facts["timed"] >= 4 and facts["repeated"] == 0:
        items.append(
            "no measurement was ever repeated on the same file, so the spread between two runs is unknown and a "
            "difference inside it cannot be told from none"
        )
    if tier == 3 and facts["other_seed"] == 0 and facts["paid"] >= 10:
        items.append(
            "no case list of your own and no other seed has been run by you: every number of yours is one sample "
            "(the confirmation covers validity, not where your design is slow)"
        )
    return items


def trigger(view: Any, pending: Any) -> str | None:
    if not view.events:
        return None
    facts = _facts(view)
    best, left, total = facts["best"], facts["left"], facts["total"]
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
                text += f" and a banked one about {facts['bank_s']:.0f} s"
            text += f": the clock still holds about {holds} sweeps, and an unspent minute buys nothing."
        lines.append(text)
    if status and facts["resumed"]:
        verdict = str(facts["verdict"] or "").strip()
        if verdict.startswith("STOP:"):
            quoted = f" It ended on this verdict: '{verdict[:300]}'."
        elif verdict:
            quoted = f" Its last message began: '{verdict[:300]}'."
        else:
            quoted = ""
        lines.append(
            f"RESUME CHECK: this is session {facts['sessions'] + 1} of the run; the last one ended at paid action "
            f"{facts['exit_paid']}.{quoted} No run has tested that session's conclusions since, so they are Assumed, "
            "and so is every rule of thumb it left in the notes about what is worth measuring or how long a thing "
            "takes to build. The run ends at the clock and not at a verdict: begin with the first item NOT YET IN "
            "THE RECORD, and carry on from the Plan in the notes."
        )
    if facts["paid"] == 0:
        return " ".join(lines) if lines else None

    ledger = _ledger(facts)
    if status and ledger:
        lines.append("NOT YET IN THE RECORD: " + "; ".join(f"({number}) {item}" for number, item in enumerate(ledger, 1)) + ".")
    elif status and tier == 3:
        lines.append(
            "NOT YET IN THE RECORD: nothing of the kinds this line tracks is missing (a split of the sweep, a repeat, "
            "a sample of your own, a measured change of design). The next experiment is the next candidate: take "
            f"the largest part of the newest split (`profile`), decide what would make that part cheaper, write it "
            "and measure it."
        )

    due = facts["paid"] % EVERY == 0
    bank_price = facts["bank_s"] or (facts["sweep_s"] * 2.2 if facts["sweep_s"] else None)
    last_sha = facts["last_sha"]
    if left is not None and bank_price and last_sha and last_sha != best.get("sha") and left * 60.0 < 2.0 * bank_price + 60.0:
        lines.append(
            f"about {left:.0f} min are left and banking a sweep has cost about {bank_price:.0f} s. Candidate "
            f"{last_sha} is not the banked best ({best.get('sha')}): only a confirmed MEASURE cases=all banks it, "
            "and unmeasured work is not graded."
        )
    if tier < 3 and facts["used_share"] is not None and facts["used_share"] >= NO_BANK_SHARE and (status or due):
        lines.append(
            f"{facts['used_share'] * 100:.0f}% of the clock is gone and no candidate has passed a confirmed full "
            "sweep (MEASURE cases=all), so nothing ranked is banked. Bank a plain correct one first; speed comes after."
        )
    if not status and due:
        if facts["judged"] >= BLIND_MIN and facts["blind"] >= BLIND_MIN:
            lines.append(
                f"{facts['blind']} of your last {facts['judged']} predictions for a changed file had no number, or a "
                "band that holds the banked best inside it, so they are graded as held whether the change helped or hurt. "
                "Predict the difference you are testing: `ch gain = G ± T` with T smaller than G (gain is the "
                "banked time minus this run's; declare it with --path last.gain)."
            )
        if tier == 3 and facts["small"] >= STEPS_RUN and facts["large"] == 0:
            lines.append(
                f"{facts['small']} small steps around the banked design and no new best since exp {best.get('exp')}. "
                "The next experiment is one of the items NOT YET IN THE RECORD (`\"$ASSAY\" status`), not a seventh step."
            )
        if facts["timed"] >= 4 and facts["repeated"] == 0:
            lines.append(
                f"{facts['timed']} timed results and no measurement was ever repeated, so the spread between two runs "
                "of the same file is unknown; a difference inside that spread is not a difference."
            )
    return " ".join(lines) if lines else None


def demand(view: Any, pending: Any) -> None:
    return None


def telemetry(view: Any) -> dict[str, Any]:
    if not view.events:
        return {}
    facts = _facts(view)
    keys = ("paid", "since", "improvements", "small", "large", "blind", "judged", "timed", "repeated",
            "profiles", "probes", "other_seed", "sessions")
    return {key: facts[key] for key in keys} | {"best_tier": int(facts["best"].get("tier") or 0)}
