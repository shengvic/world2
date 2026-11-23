"""``make check`` stays Node-free (S5-R9, S5-A11, ruling 28: the second guard).

The first guard is the controller's real run of ``make check`` with ``node``, ``npm`` and ``npx`` removed from
``PATH``. This test parses the ``Makefile``, follows ``check`` through its prerequisites (and any ``$(MAKE) X``
in a recipe), and asserts that no recipe it reaches, nor any variable such a recipe uses, names a Node tool or
``viewer/``.
"""

from __future__ import annotations

import re
from pathlib import Path

MAKEFILE = Path(__file__).resolve().parents[2] / "Makefile"
FORBIDDEN = re.compile(r"\b(npm|npx|node|playwright)\b|viewer/")
VIEWER_TARGETS = ("viewer-install", "viewer-check", "viewer-build", "viewer-e2e", "viewer-e2e-room", "viewer-e2e-clean")

_RULE = re.compile(r"^([A-Za-z0-9_.%-]+(?:\s+[A-Za-z0-9_.%-]+)*)\s*:(?![=])(.*)$")
_VAR = re.compile(r"^([A-Za-z0-9_]+)\s*(?:\?=|:=|::=|\+=|=)(.*)$")
_REF = re.compile(r"\$[({]([A-Za-z0-9_]+)[)}]")
_SUBMAKE = re.compile(r"\$[({]MAKE[)}]\s+(?:-\S+\s+)*([A-Za-z0-9_.-]+)")


def _logical_lines(text: str) -> list[str]:
    out: list[str] = []
    buf = ""
    for line in text.splitlines():
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        out.append(buf + line)
        buf = ""
    if buf:
        out.append(buf)
    return out


def parse_makefile(text: str) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, str]]:
    """Return (prerequisites, recipe lines, variables) per target / variable name."""
    prereqs: dict[str, list[str]] = {}
    recipes: dict[str, list[str]] = {}
    variables: dict[str, str] = {}
    current: list[str] = []
    for line in _logical_lines(text):
        if line.startswith("\t"):
            for t in current:
                recipes.setdefault(t, []).append(line.strip())
            continue
        stripped = line.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        var = _VAR.match(stripped)
        if var:
            variables[var.group(1)] = var.group(2).strip()
            current = []
            continue
        rule = _RULE.match(stripped)
        if rule:
            targets = rule.group(1).split()
            deps = rule.group(2).split()
            current = [] if targets == [".PHONY"] else targets
            for t in current:
                prereqs.setdefault(t, []).extend(deps)
                recipes.setdefault(t, [])
            continue
        current = []
    return prereqs, recipes, variables


def reachable(start: str, prereqs: dict[str, list[str]], recipes: dict[str, list[str]]) -> list[str]:
    seen: list[str] = []
    todo = [start]
    while todo:
        t = todo.pop()
        if t in seen:
            continue
        seen.append(t)
        todo.extend(prereqs.get(t, []))
        for line in recipes.get(t, []):
            todo.extend(_SUBMAKE.findall(line))
    return seen


def _used_variables(lines: list[str], variables: dict[str, str]) -> dict[str, str]:
    used: dict[str, str] = {}
    todo = [name for line in lines for name in _REF.findall(line)]
    while todo:
        name = todo.pop()
        if name in used or name not in variables:
            continue
        used[name] = variables[name]
        todo.extend(_REF.findall(variables[name]))
    return used


def node_mentions(text: str, start: str = "check") -> list[str]:
    prereqs, recipes, variables = parse_makefile(text)
    found: list[str] = []
    for t in reachable(start, prereqs, recipes):
        if FORBIDDEN.search(t):
            found.append(f"target {t}")
        lines = recipes.get(t, [])
        found += [f"{t}: {line}" for line in lines if FORBIDDEN.search(line)]
        found += [f"{t}: ${name} = {v}" for name, v in _used_variables(lines, variables).items() if FORBIDDEN.search(v)]
    return found


def test_make_check_needs_no_node() -> None:
    _assert_node_free("check", {"lint", "typecheck", "test", "docs-check"})


def test_make_check_fast_needs_no_node() -> None:
    """The fast tier (ADR-038) is walked the same way as `check`."""
    _assert_node_free("check-fast", {"lint", "typecheck", "test-fast", "docs-check"})


def _assert_node_free(start: str, expected: set[str]) -> None:
    text = MAKEFILE.read_text(encoding="utf-8")
    prereqs, recipes, _ = parse_makefile(text)
    # the walk is meaningful: the target reaches the Python checks, and the viewer targets exist outside it
    walked = reachable(start, prereqs, recipes)
    assert expected <= set(walked)
    for t in VIEWER_TARGETS:
        assert t in recipes, f"Makefile has no {t} target"
        assert t not in walked, f"make {start} reaches {t}"
    assert node_mentions(text, start) == []


def test_guard_catches_node_reached_from_check() -> None:
    """The parser sees a Node call through a prerequisite, a sub-make and a variable."""
    via_prereq = "check: lint web\nlint:\n\truff check .\nweb:\n\tcd viewer && npm ci\n"
    via_submake = "check: lint\nlint:\n\t$(MAKE) web\nweb:\n\tnode build.mjs\n"
    via_var = "NPM ?= npx vitest\ncheck:\n\t$(NPM) run\n"
    clean = "check: lint\nlint:\n\truff check .\nweb:\n\tnpm ci\n"
    assert node_mentions(via_prereq) and node_mentions(via_submake) and node_mentions(via_var)
    assert node_mentions(clean) == []
