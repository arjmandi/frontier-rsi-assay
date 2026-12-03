"""menu: the coverage ledger of the task's language, as code (layer 2: a reading of the record against what the
world offers).

The task's runtime holds the file that defines its restricted language. That file lists, in groups, every name
a candidate may use. This module reads those groups from the task's own file at run time (it holds no list of
its own, and names no name) and sets them against every file the run has put through an action: which admitted
names no file of the run ever used. What a world offers and a record never exercised is where a search that has
run out of named ideas looks next. Whether an unused name helps is the player's to find out, by reading what it
does and by measuring it. Used by the free command `kmenu` and by the world script's trail.

Pass 05: the ledger has a regime. A name used once, anywhere, used to count as used: in pass 04 one trial put
an admitted name into one of its routines, tied, and struck the name; another trial put the same name into a
different routine and got the largest late raise of the arm. So the ledger also reads each file routine by
routine (a routine is a top-level function, or a method of a top-level class, of the banked file) and lists
the names that some swept file used in one routine and no swept file ever used in another routine written
with the same group of names. A name tried in one place was tried in one place.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

LANGUAGE_FILE = "restricted.py"
LARGE_GROUP = 80        # a group with more names than this is the language's general vocabulary: shown on request
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def strings(node: ast.AST) -> list[str]:
    """The names a module-level expression lists: 'a b c'.split(), set('...'.split()), a list or set of strings,
    and sums of those. Anything else lists nothing."""
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "split" and isinstance(func.value, ast.Constant) \
                and isinstance(func.value.value, str):
            return func.value.value.split()
        if isinstance(func, ast.Name) and func.id in ("set", "list", "tuple", "frozenset") and node.args:
            return strings(node.args[0])
    if isinstance(node, (ast.List, ast.Set, ast.Tuple)):
        return [item.value for item in node.elts if isinstance(item, ast.Constant) and isinstance(item.value, str)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return strings(node.left) + strings(node.right)
    return []


def groups(path: Path) -> dict[str, list[str]]:
    """The groups of admitted names, as the task's file builds them at module level: NAME = ..., NAME += ...,
    NAME.update(...). A name that sits in a smaller group is left out of the larger ones that absorb it."""
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError, ValueError):
        return {}
    found: dict[str, list[str]] = {}
    for node in tree.body:
        target = value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
                and isinstance(node.value.func, ast.Attribute) and node.value.func.attr in ("update", "extend") \
                and isinstance(node.value.func.value, ast.Name) and node.value.args:
            target, value = node.value.func.value.id, node.value.args[0]
        if target is None or value is None:
            continue
        names = [name for name in strings(value) if WORD.fullmatch(name)]
        if names:
            found.setdefault(target, [])
            found[target] += [name for name in names if name not in found[target]]
    seen: set[str] = set()
    result: dict[str, list[str]] = {}
    for name, members in sorted(found.items(), key=lambda item: len(item[1])):
        own = [member for member in members if member not in seen]
        seen.update(members)
        if own:
            result[name] = own
    return result


def used_words(run: Path) -> tuple[set[str], int]:
    """Every word of every file the run has put through an action (exp/NNN/candidate.py), comments left out,
    and the banked best."""
    words: set[str] = set()
    files = 0
    for place in sorted((run / "exp").glob("*/candidate.py")) + [run / "best" / "candidate.py"]:
        try:
            text = place.read_text(errors="replace")
        except OSError:
            continue
        files += 1
        for line in text.splitlines():
            words.update(WORD.findall(line.split("#", 1)[0]))
    return words, files


DEF = re.compile(r"^(\s*)(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
GROUP_USE = 3           # a routine that uses this many names of a group is written with that group,
GROUP_SHARE = 0.4       # when that is also this share of what the routine that uses most of the group uses


def routines(text: str) -> dict[str, set[str]]:
    """The routines of one file and the words each uses: top-level functions, and the methods of top-level
    classes as Class.method. Read line by line, so a file that does not parse is still read."""
    found: dict[str, set[str]] = {}
    owner: str | None = None       # the top-level class we are inside, if any
    current: str | None = None
    for line in text.splitlines():
        code = line.split("#", 1)[0]
        if not code.strip():
            continue
        match = DEF.match(code)
        indent = len(code) - len(code.lstrip())
        if match and indent == 0:
            owner = match.group(3) if match.group(2) == "class" else None
            current = None if match.group(2) == "class" else match.group(3)
            if current:
                found.setdefault(current, set()).update(WORD.findall(code))
            continue
        if match and owner and match.group(2) == "def" and 0 < indent <= 8:
            current = f"{owner}.{match.group(3)}"
            found.setdefault(current, set()).update(WORD.findall(code))
            continue
        if indent == 0 and not code.lstrip().startswith((")", "]", "}")):
            owner = current = None       # module-level code between routines
            continue
        if current:
            found[current].update(WORD.findall(code))
    return found


def verdicts(run: Path) -> dict[str, str]:
    """What each experiment's full sweep came to, from runs.tsv: 'tie +0.10', 'slower -1.2', 'best +2.7'."""
    try:
        lines = (run / "runs.tsv").read_text().splitlines()
    except OSError:
        return {}
    if not lines:
        return {}
    head = lines[0].split("\t")
    found: dict[str, str] = {}
    for line in lines[1:]:
        row = dict(zip(head, line.split("\t")))
        if row.get("rank") and row.get("exp"):
            try:
                found[row["exp"]] = f"{row['rank']} {float(row.get('gain') or 0):+.2f}"
            except ValueError:
                found[row["exp"]] = str(row["rank"])
        elif row.get("exp") and row.get("status") and row["exp"] not in found:
            found[row["exp"]] = str(row["status"])
    return found


def by_routine(run: Path, runtime: Path) -> dict[str, object] | None:
    """The ledger by routine. For every smaller group of admitted names: the routines of the banked file that
    are written with it (each uses several of its names, and not many fewer than the routine that uses most);
    the names of the group no swept file ever held (`never`); and the names some swept file held in one of
    those routines, or elsewhere, and no swept file ever held in another of them (`partly`), each with the
    experiment that first held it there. Returns None when the language file gives no groups or nothing is
    banked to take the routines from."""
    table = groups(runtime / LANGUAGE_FILE)
    small = {name: members for name, members in table.items() if len(members) <= LARGE_GROUP}
    try:
        best = (run / "best" / "candidate.py").read_text(errors="replace")
    except OSError:
        return None
    mine = routines(best)
    if not small or not mine:
        return None
    ever: dict[str, set[str]] = {name: set() for name in mine}          # routine -> words of any swept version
    first: dict[tuple[str, str], str] = {}                              # (word, routine) -> the first exp that held it
    anywhere: dict[str, str] = {}                                       # word -> the first exp that held it at all
    places = sorted((run / "exp").glob("*/candidate.py"))
    for place in places:
        try:
            text = place.read_text(errors="replace")
        except OSError:
            continue
        exp = place.parent.name
        seen = routines(text)
        for line in text.splitlines():
            for word in WORD.findall(line.split("#", 1)[0]):
                anywhere.setdefault(word, exp)
        for name, words in seen.items():
            if name in ever:
                for word in words - ever[name]:
                    first[(word, name)] = exp
                ever[name] |= words
    banked_words = set().union(*mine.values()) if mine else set()
    came = verdicts(run)
    report: dict[str, object] = {"groups": {}, "pairs": 0, "names": 0, "never": 0, "files": len(places)}
    for group, members in small.items():
        used = {name: len(words & set(members)) for name, words in mine.items()}
        most = max(used.values(), default=0)
        users = [name for name, number in used.items() if number >= max(GROUP_USE, GROUP_SHARE * most)]
        if not users:
            continue
        never = [member for member in members if member not in anywhere and member not in banked_words]
        partly = []
        for member in members:
            tried = [name for name in users if member in ever[name]]
            missing = [name for name in users if member not in ever[name]]
            if not missing or not tried or member in never or len(users) < 2:
                continue        # held in every such routine, or only outside them, or never: nothing to say here
            if member in banked_words and not any(came.get(exp, "").startswith("best") for _, exp in
                                                  ((name, first.get((member, name), "")) for name in tried)):
                continue        # in the banked file since a build that raised nothing: the construction's own vocabulary
            partly.append({
                "name": member, "missing": missing, "banked": member in banked_words,
                "tried": [(name, first.get((member, name), "")) for name in tried],
            })
        partly.sort(key=lambda item: (item["banked"], len(item["tried"]), item["name"]))
        report["groups"][group] = {"routines": users, "never": never, "partly": partly}
        report["names"] += len(partly)
        report["never"] += len(never)
        report["pairs"] += sum(len(item["missing"]) for item in partly)
    return report


def count(run: Path, runtime: Path) -> dict[str, int] | None:
    """How many names of the language's smaller groups no file of the run ever used. None when the task's
    language file cannot be read into groups."""
    table = groups(runtime / LANGUAGE_FILE)
    small = {name: members for name, members in table.items() if len(members) <= LARGE_GROUP}
    if not small:
        return None
    words, files = used_words(run)
    regime = by_routine(run, runtime) or {}
    return {
        "groups": len(small), "names": sum(len(members) for members in small.values()),
        "never_used": sum(1 for members in small.values() for member in members if member not in words),
        "files": files,
        "partly": int(regime.get("names") or 0), "pairs": int(regime.get("pairs") or 0),
        "never_here": int(regime.get("never") or 0),
    }
