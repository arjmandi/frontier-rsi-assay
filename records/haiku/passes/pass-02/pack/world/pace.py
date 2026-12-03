"""pace: the module of a timed optimization world (layer 2, reasoning in code
over the record).

It reads the journal: each event's observation carries the last run, the
banked best, the spread of this run's sweeps, the trail since the best last
moved and the prices, as the world script wrote them, and each event's grade
carries what the player predicted. Two things it reads beside the journal,
both the operator's: the live clock (the deadline in the daemon's
environment) and the session runner's ledger of ended sessions
(KW_SESSIONS_DIR), which is how it knows that a status is the first of a new
session.

In the status it says, every time:

- the clock, live, with what a full sweep and a banked sweep have cost in this
  run, and what a candidate of a different construction has cost, so that the
  time left is read as a number of experiments and of builds;
- at the first status of a session after the first, the RESUME CHECK: the
  earlier session's verdict, quoted, that no run has tested it since, and
  the order in which a fresh reader should read;
- THE RECORD SINCE THE BEST MOVED: the counts of the stretch (how long, how
  many new candidates, how many of them changes of a setting, how many ties,
  how many sweeps of files swept before) and, under OPEN, what those counts
  leave open. It never says that nothing is missing: a line of this kind
  counts what code can count, and an empty list is not a finding.

On a receipt it speaks only when a pattern starts and then every fifth paid
action (a line that is always there is not read):

- unbanked:  the newest candidate was never swept in full and the time left is
             close to the price of banking it;
- no_bank:   a share of the clock is gone and nothing ranked is banked;
- bets:      candidates bought on a prediction that could not be refuted, or
             on a prediction that they would lose;
- settings:  a run of changes of a setting around the banked file, none of
             which came out above the band;
- model:     predictions of gain that keep missing.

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
    "measurement is a tie, not a result. When a run of small changes no longer moves the result by more than "
    "the spread, the next experiment is a different construction, and one that loses is looked at by its parts "
    "before its idea is closed."
)
MODE = "advise"

NO_BANK_SHARE = 0.30
TINY_EDIT = 3          # changed lines against the nearest file already swept: at most this many is a change of a setting
LARGE_EDIT = 15        # and this many or more is a change of the construction
WINDOW = 8             # the newest candidates a pattern is read from
SETTINGS_MIN = 6       # this many of them changes of a setting, none above the band, is a pattern
BETS_WINDOW = 6
BETS_MIN = 3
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

    # The candidates: full sweeps of a file that was not the banked best. Each with what its prediction
    # staked and whether it was a file never swept before.
    candidates: list[dict[str, Any]] = []
    held: float | None = None
    misses: list[bool] = []
    timed_own = 0
    for event in paid:
        data = _data(event)
        run = data.get("last") or {}
        rank = run.get("rank")
        if rank in ("tie", "slower", "best", "unconfirmed"):
            bet = _bet(event, run, held)
            candidates.append({
                "exp": run.get("exp"), "rank": rank,
                "edit": _number(run.get("novel") if run.get("novel") is not None else run.get("edit")) or 0.0,
                "again": bool(run.get("again")), "bet": bet, "gain": _number(run.get("gain")),
            })
            for item in getattr(event, "grade", ()) or ():
                if getattr(item, "kind", "") == "channel_eq" and "gain" in str(getattr(item, "channel", "") or ""):
                    misses.append(not bool(getattr(item, "ok", True)))
        text = str(run.get("run", ""))
        if text.startswith("MEASURE ") and ("file:" in text or "@" in text) and run.get("ms") is not None:
            timed_own += 1
        standing = data.get("best") or {}
        held = _number(standing.get("ms")) if int(standing.get("tier") or 0) == 3 else held

    fresh = [item for item in candidates if not item["again"]]
    window = fresh[-WINDOW:]
    recent = fresh[-BETS_WINDOW:]
    price = last.get("price") or {}
    last_run = last.get("last") or {}
    ended = _sessions()
    resumed = bool(ended) and len(paid) <= int(ended[-1].get("paid_at_exit") or 0)
    ever_full = {str(( _data(event).get("last") or {}).get("run", "")).rsplit(" ", 1)[-1]
                 for event in paid if (_data(event).get("last") or {}).get("rank")}
    return {
        "paid": len(paid), "total": total, "left": left, "best": best,
        "used_share": None if not total or left is None else max(0.0, min(1.0, 1.0 - left / total)),
        "last_sha": str(last_run.get("run", "")).rsplit(" ", 1)[-1] if last_run.get("exp") else None,
        "last_unswept": bool(last_run.get("exp")) and str(last_run.get("run", "")).rsplit(" ", 1)[-1] not in ever_full,
        "sweep_s": _number(price.get("sweep_s")), "bank_s": _number(price.get("bank_s")),
        "trail": _trail(last), "spread": _number(price.get("spread_ms")),
        "window": len(window),
        "window_tiny": sum(1 for item in window if item["edit"] <= TINY_EDIT),
        "window_large": sum(1 for item in window if item["edit"] >= LARGE_EDIT),
        "window_won": sum(1 for item in window if item["rank"] == "best"),
        "recent": len(recent),
        "blind": sum(1 for item in recent if item["bet"] == "blind"),
        "lose_bets": sum(1 for item in recent if item["bet"] == "lose"),
        "lose_lost": sum(1 for item in recent if item["bet"] == "lose" and item["rank"] != "best"),
        "gain_judged": len(misses[-BETS_WINDOW:]), "gain_missed": sum(misses[-BETS_WINDOW:]),
        "profiles": actions.count("PROFILE"), "probes": actions.count("PROBE"),
        "timed_own": timed_own,
        "sessions": len(ended), "resumed": resumed,
        "verdict": _verdict(ended[-1]) if ended else None,
        "exit_paid": int(ended[-1].get("paid_at_exit") or 0) if ended else 0,
    }


def _settings_spent(facts: dict[str, Any]) -> bool:
    return (facts["window"] >= SETTINGS_MIN and facts["window_tiny"] >= SETTINGS_MIN
            and facts["window_won"] == 0)


def _open(facts: dict[str, Any]) -> list[str]:
    """What the counts leave open: the things a conclusion about this run has
    to get past."""
    best = facts["best"]
    trail = facts["trail"]
    tier = int(best.get("tier") or 0)
    items: list[str] = []
    if tier != 3:
        return items
    if _settings_spent(facts):
        items.append(
            f"{facts['window_tiny']} of your last {facts['window']} new candidates were within {TINY_EDIT} lines of a "
            "file already swept and none came out above the band: the settings of the constructions you have are "
            f"spent. The next candidate changes the construction itself ({LARGE_EDIT} lines or more from everything "
            "swept so far: what is computed where, how the work is cut up, what is not done at all)"
        )
    elif (trail.get("candidates") or 0) == 0 and (trail.get("actions") or 0) >= 6:
        items.append(
            f"{trail.get('actions')} paid actions since the banked best last moved and no new candidate on the full "
            "sweep: probes, profiles and checks are evidence about ideas, and only a candidate that is written and "
            "measured can raise the best"
        )
    if trail.get("unsplit"):
        items.append(
            f"the newest different construction that lost, {trail['unsplit']}, was swept once and never split. One "
            "sweep says that build lost on the total, not why and not where: PROFILE that file (put its "
            "exp/NNN/candidate.py back in work/ if it is no longer there) to see each group beside the banked "
            "best's, and give it its own settings, before its idea is closed"
        )
    if (trail.get("again") or 0) + (trail.get("repeats") or 0) >= 3:
        items.append(
            f"{(trail.get('again') or 0) + (trail.get('repeats') or 0)} sweeps since the best moved were of files "
            "that had been swept before. `ktried` lists every candidate of the whole run with why it was bought and "
            "how it came out: look there before you buy, and repeat a file only to narrow a tie that matters"
        )
    if facts["lose_bets"] >= BETS_MIN:
        items.append(
            f"{facts['lose_bets']} of your last {facts['recent']} candidates were bought on your own prediction that "
            f"they would lose, and {facts['lose_lost']} did: an experiment you expect to lose is worth its price only "
            "when a win would change what you build next"
        )
    if facts["profiles"] == 0:
        items.append(
            "the sweep's time has never been split into its parts (PROFILE by=FIELD): which cases the total comes "
            "from is a guess until it is measured"
        )
    if facts["timed_own"] == 0 and facts["paid"] >= 10:
        items.append(
            "every time you have measured is the built-in list. No case list of your own has been timed (MEASURE "
            "cases=file:NAME.json), so where in the statement's range this file is slow is unknown; a check of "
            "such a list says it is correct there, not that it is fast there"
        )
    panel, before = _number(best.get("panel_ms")), _number(best.get("panel_before"))
    if panel and before and panel > 1.1 * before:
        items.append(
            f"the banked file is slower on the range panel than the one it replaced ({panel} against "
            f"{before} ms): a gain on the built-in sample that is a loss on other shapes of the range"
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
                text += f" and a banked one about {facts['bank_s']:.0f} s"
            text += f": the clock still holds about {holds} sweeps."
        build = _number(trail.get("build_min"))
        if build is not None:
            text += (
                f" A candidate of a different construction has reached its first full sweep a median of {build:.1f} "
                f"min after the sweep before it in this run ({trail.get('builds')} so far): the clock holds about "
                f"{int(left / max(build, 0.5))} such attempts, so no design is too large for the time left."
            )
        elif facts["bank_s"] and left * 60.0 > 3.0 * facts["bank_s"]:
            text += (
                " Writing a candidate is a minute or two of your time and a CHECK is seconds: while the clock holds "
                "three sweeps, it holds a build."
            )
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
            "and so is every rule of thumb in the notes about what is worth building or how long a build takes. "
            "You are the fresh reader this run needs. If you have not yet read best/candidate.py from its first "
            "line and written your own list of what the sweep's time is spent on and what you would change, do it "
            "now, before you weigh the notes below. Then strike from your list what `ktried` shows was measured, "
            "and build the largest item left."
        )
    if facts["paid"] == 0:
        return " ".join(lines) if lines else None

    if status and tier == 3 and trail:
        spread = facts["spread"]
        text = (
            f"THE RECORD SINCE THE BEST MOVED: the banked best ({best.get('ms')} ms, exp {trail.get('since_exp')}) "
            f"last moved {trail.get('flat_min')} min and {trail.get('actions')} paid actions ago. Since then: "
            f"{trail.get('candidates')} new candidates on the full sweep, {trail.get('tiny')} within {TINY_EDIT} lines "
            f"of a file already swept and {trail.get('large')} at least {LARGE_EDIT} lines from every file swept "
            f"before; {trail.get('ties')} ties; "
            f"{(trail.get('again') or 0) + (trail.get('repeats') or 0)} sweeps of files swept before."
        )
        if spread is not None:
            text += f" Two sweeps of one file differ by about {spread} ms here: a gain smaller than that is a tie."
        opened = _open(facts)
        if opened:
            text += " OPEN: " + "; ".join(f"({number}) {item}" for number, item in enumerate(opened, 1)) + "."
        text += (
            " This line counts what code can count. It cannot see whether the constructions you tried were the "
            "right ones, so a short list here is not a finding that nothing is left."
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
    if not status and due:
        if facts["recent"] >= BETS_MIN and facts["blind"] + facts["lose_bets"] >= BETS_MIN:
            lines.append(
                f"of your last {facts['recent']} candidates, {facts['blind']} carried a prediction that holds whether "
                f"the change helps or hurts and {facts['lose_bets']} a prediction that they would lose. Predict the "
                "gain you expect, `ch gain = G ± T` with T smaller than G, and buy a candidate when you expect it to "
                "win, or when either answer would change what you build next (say which in --because). A prediction "
                "made to hold teaches nothing, and a candidate bought to lose costs a sweep."
            )
        if tier == 3 and _settings_spent(facts):
            lines.append(
                f"{facts['window_tiny']} of your last {facts['window']} new candidates changed a setting of a file "
                "already swept and none came out above the band. One more is not the next experiment: see OPEN in "
                '`"$ASSAY" status`.'
            )
        if facts["gain_judged"] >= 4 and facts["gain_missed"] >= 4:
            lines.append(
                f"{facts['gain_missed']} of your last {facts['gain_judged']} predictions of gain missed. A wider band "
                "hides that and fixes nothing: the model that produces the numbers is wrong about where the time "
                "goes. PROFILE the candidate you measured last to see which groups of cases moved against the "
                "banked best, and correct the model in the notes before the next candidate."
            )
    return " ".join(lines) if lines else None


def demand(view: Any, pending: Any) -> None:
    return None


def telemetry(view: Any) -> dict[str, Any]:
    if not view.events:
        return {}
    facts = _facts(view)
    keys = ("paid", "window", "window_tiny", "window_large", "blind", "lose_bets", "gain_missed",
            "profiles", "probes", "timed_own", "sessions")
    return {key: facts[key] for key in keys} | {"best_tier": int(facts["best"].get("tier") or 0)}
