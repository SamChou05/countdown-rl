"""Hand-localized Python repair exercises for the small more-itertools pilot.

Each exercise includes the edit site and surrounding scaffolding. Only the expression
is learned. No test results, reference sources, or PR metadata enter construction.
"""

import ast
import random
import string
from dataclasses import dataclass
from pathlib import Path

from .patches import make_patch


@dataclass(frozen=True)
class Site:
    function: str
    match: str  # An empty string inserts at the first executable statement.
    template: str  # '?' stands for the candidate expression.


@dataclass(frozen=True)
class Exercise:
    issue: str
    sites: tuple[Site, ...]
    # Each action fills one or more holes, in order. Reuse one expression at every site.
    choices: tuple[str, ...]
    module: str = "more"


def _predicate(name):
    return (f"{name} is not None", f"{name} is None", f"bool({name})", f"{name} is True")


def _chunks(function: str):
    return Exercise(
        f"{function} should reject negative sizes, yield nothing at size zero, and "
        "leave the input untouched in both cases.",
        (
            Site(
                function,
                "",
                "if ?:\n    raise ValueError('n must be at least 0')\nif n == 0:\n    return",
            ),
        ),
        tuple(f"n is not None and n {op} 0" for op in ("<", "<=", "==", ">")),
    )


EXERCISES = {
    1153: Exercise(
        "Reversing an empty numeric_range must produce an empty iterator without indexing it.",
        (Site("numeric_range.__reversed__", "", "if ?:\n    return iter(())"),),
        ("self._len == 0", "self._len == 1", "self._step == 0", "self._len < 0"),
    ),
    1193: Exercise(
        "Interleaving zero input sequences should yield nothing, with or without explicit lengths.",
        (
            Site(
                "interleave_evenly", "dims = len(lengths)", "dims = len(lengths)\nif ?:\n    return"
            ),
        ),
        ("dims == 0", "dims == 1", "dims < 0", "lengths is None"),
    ),
    1211: Exercise(
        "Keep the earliest equal element for sliding minima and maxima. "
        "The elements may only implement less-than comparisons.",
        (
            Site("_windowed_running_min", "not sis[-1][1] < value", "?"),
            Site("_windowed_running_max", "not sds[-1][1] > value", "?"),
        ),
        (
            "value < sis[-1][1] | sds[-1][1] < value",
            "sis[-1][1] < value | value < sds[-1][1]",
            "value < sis[-1][1] | value < sds[-1][1]",
            "sis[-1][1] < value | sds[-1][1] < value",
        ),
        "recipes",
    ),
    1223: Exercise(
        "Negative chunk sizes need a clear ValueError. Preserve support for None and zero.",
        (Site("chunked", "", "if ?:\n    raise ValueError('n must be at least 0')"),),
        ("n is not None and n < 0", "n is None or n < 0", "n is not None and n > 0", "n == 0"),
    ),
    1253: Exercise(
        "With maxsplit zero, all three splitters should yield a single nonempty group "
        "for nonempty input and no groups for empty input.",
        tuple(
            Site(func, "yield list(iterable)", "items = list(iterable)\nif ?:\n    yield items")
            for func in ("split_before", "split_after", "split_when")
        ),
        ("items", "items is not None", "not items", "len(items) == 1"),
    ),
    1270: Exercise(
        "A batch item limit of zero or less must be rejected before reading the input. "
        "An omitted limit is valid.",
        (
            Site(
                "constrained_batches",
                "",
                "if ?:\n    raise ValueError('maximum count must be greater than zero')",
            ),
        ),
        tuple(f"max_count is not None and max_count {op} 0" for op in ("<", "<=", "==", ">")),
    ),
    1305: _chunks("ichunked"),
    1309: Exercise(
        "A bucket validator can be a callable that evaluates to false. "
        "Only a missing validator should accept every key by default.",
        (
            Site(
                "bucket.__init__",
                "validator or (lambda x: True)",
                "validator if ? else (lambda x: True)",
            ),
        ),
        # Keep ordinary functions enabled. Disabling them can make an upstream
        # validator test read an infinite input until the container runs out of RAM.
        (
            "validator is not None",
            "hasattr(validator, '__name__')",
            "bool(validator)",
            "isinstance(validator, type(lambda: True))",
        ),
    ),
    1311: Exercise(
        "all_unique should apply a supplied key even when the callable evaluates to false. "
        "The default should still compare the original elements.",
        (Site("all_unique", "if key else iterable", "if ? else iterable"),),
        _predicate("key"),
    ),
    1338: Exercise(
        "For empty input and a multi-item window, replace should never pass padding "
        "to the predicate or yield a stray None.",
        (Site("replace", "windowed(it, window_size)", "windowed(it, window_size, fillvalue=?)"),),
        ("None", "False", "_marker", "window_size"),
    ),
    1342: _chunks("chunked_even"),
    1345: Exercise(
        "Equality and hashing should work on numeric ranges too large for builtin len. "
        "Use the range's exact integer length. Here x denotes each range operand.",
        (
            Site("numeric_range.__eq__", "len(self)", "?"),
            Site("numeric_range.__eq__", "len(other)", "?"),
            Site("numeric_range.__hash__", "len(self)", "?"),
        ),
        ("x._len", "x._start", "x._step", "x._stop"),
    ),
    1359: Exercise(
        "random_product should raise ValueError for negative repeat counts. Zero is valid.",
        (
            Site(
                "random_product",
                "",
                "if ?:\n    raise ValueError('repeat argument cannot be negative')",
            ),
        ),
        tuple(f"repeat {op} 0" for op in ("<=", "<", "==", ">")),
        "recipes",
    ),
}


@dataclass(frozen=True)
class Menu:
    prompt: str
    patches: tuple[str, ...]


def _locate(tree, lines, site: Site):
    node = tree
    for part in site.function.split("."):
        (node,) = (
            c
            for c in node.body
            if isinstance(c, (ast.FunctionDef, ast.ClassDef)) and c.name == part
        )
    start = node.body[int(ast.get_docstring(node) is not None)].lineno - 1
    end = node.end_lineno
    if site.match:
        (start,) = (i for i in range(start, end) if site.match in lines[i])
    return start, end


def menu(public: Path, number: int) -> Menu:
    """Build from pre-fix source only. A fixed permutation is independent of test outcomes."""
    ex = EXERCISES[number]
    path = f"more_itertools/{ex.module}.py"
    before = (public / path).read_text()
    lines = before.splitlines(True)
    tree = ast.parse(before)
    sites = [_locate(tree, lines, site) for site in ex.sites]
    if len({i for i, _ in sites}) != len(sites):
        raise ValueError("overlapping edit sites")

    def edit(choice):
        changes = choice.split(" | ")
        if len(changes) == 1:
            changes *= len(sites)
        updated = lines.copy()
        for (i, _), site, expr in zip(sites, ex.sites, changes, strict=True):
            if number == 1345:
                expr = expr.replace("x", site.match[4:-1])
            indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
            value = site.template.replace("?", expr).replace("\n", "\n" + indent)
            if site.match:
                updated[i] = lines[i].replace(site.match, value, 1)
            else:
                updated[i] = indent + value + "\n" + lines[i]
        return updated

    scaffold = edit("<HOLE>")
    sections = []
    for (i, end), site in zip(sites, ex.sites, strict=True):
        start = i
        while start > 0 and i - start < 3 and not lines[start - 1].strip().endswith('"""'):
            start -= 1
        fragment = "".join(scaffold[start : min(i + 6, end)]).rstrip()
        sections.append(f"In {site.function}:\n{fragment}")
    header = ex.issue + "\nFill <HOLE> in the proposed Python edit."
    if any(" | " in c for c in ex.choices):
        header += " Use the expressions separated by | in the order shown."
    choices = random.Random(number).sample(ex.choices, len(ex.choices))
    options = [f"{label}) {choice}" for label, choice in zip(string.ascii_uppercase, choices)]
    patches = tuple(make_patch(path, before, "".join(edit(choice))) for choice in choices)
    return Menu("\n".join([header, *sections, *options]), patches)
