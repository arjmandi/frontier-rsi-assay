"""menu: the coverage ledger of the task's language, as code (layer 2: a reading of the record against what the
world offers).

The task's runtime holds the file that defines its restricted language. That file lists, in groups, every name
a candidate may use. This module reads those groups from the task's own file at run time (it holds no list of
its own, and names no name) and sets them against every file the run has put through an action: which admitted
names no file of the run ever used. What a world offers and a record never exercised is where a search that has
run out of named ideas looks next. Whether an unused name helps is the player's to find out, by reading what it
does and by measuring it. Used by the free command `kmenu` and by the world script's trail.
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


def count(run: Path, runtime: Path) -> dict[str, int] | None:
    """How many names of the language's smaller groups no file of the run ever used. None when the task's
    language file cannot be read into groups."""
    table = groups(runtime / LANGUAGE_FILE)
    small = {name: members for name, members in table.items() if len(members) <= LARGE_GROUP}
    if not small:
        return None
    words, files = used_words(run)
    return {
        "groups": len(small), "names": sum(len(members) for members in small.values()),
        "never_used": sum(1 for members in small.values() for member in members if member not in words),
        "files": files,
    }
