"""Seeded arithmetic puzzles and a deterministic, all-or-nothing verifier."""

import ast
import operator
import random
import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement


@dataclass(frozen=True)
class Puzzle:
    numbers: tuple[int, ...]
    target: int
    solution: str


_OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def grade(puzzle: Puzzle, response: str) -> str:
    """Accept any valid solution. The stored demonstration is never consulted."""
    # Bound parsing depth and integer sizes before building the syntax tree.
    if not isinstance(response, str) or len(response) > 128:
        return "format"
    expression = response.strip(" \t\r\n")
    if not re.fullmatch(r"[0-9+*() \t-]+", expression):
        return "format"

    used: list[int] = []

    def compute(node: ast.expr) -> int:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
            return _OPERATIONS[type(node.op)](compute(node.left), compute(node.right))
        # In particular, reject exponentiation and unary signs.
        raise ValueError("Unsupported expression")

    try:
        value = compute(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError):
        return "format"
    if sorted(used) != sorted(puzzle.numbers):
        return "numbers"
    return "correct" if value == puzzle.target else "wrong"


def _combine(terms: list[tuple[int, str]]) -> Iterator[tuple[int, str]]:
    """Construct witnesses by reducing two terms at a time."""
    if len(terms) == 1:
        yield terms[0]
        return
    for i, j in combinations(range(len(terms)), 2):
        rest = [term for k, term in enumerate(terms) if k != i and k != j]
        (x, a), (y, b) = terms[i], terms[j]
        yield from _combine(rest + [(x + y, f"({a}+{b})")])
        yield from _combine(rest + [(x * y, f"({a}*{b})")])
        # Keep the generated demonstrations simple with positive intermediates.
        if x < y:
            x, a, y, b = y, b, x, a
        if x > y:
            yield from _combine(rest + [(x - y, f"({a}-{b})")])


def _options(group: tuple[int, ...], rng: random.Random) -> Iterator[Puzzle]:
    terms = [(n, str(n)) for n in rng.sample(group, len(group))]
    solutions = dict(_combine(terms))
    targets = [t for t in solutions if t not in group]
    rng.shuffle(targets)
    for target in targets:
        # Shuffle independently of the witness, and strip its outer parentheses.
        numbers = tuple(rng.sample(group, len(group)))
        yield Puzzle(numbers, target, solutions[target][1:-1])


def _take(groups: list[tuple[int, ...]], size: int, rng: random.Random) -> list[Puzzle]:
    if size < 0:
        raise ValueError("Split sizes must be nonnegative")
    # Cover all multisets before reusing one with a different target.
    pending = deque(_options(group, rng) for group in groups)
    puzzles = []
    while pending and len(puzzles) < size:
        options = pending.popleft()
        puzzle = next(options, None)
        if puzzle is not None:
            puzzles.append(puzzle)
            pending.append(options)
    if len(puzzles) < size:
        raise ValueError(f"Requested {size} puzzles, but this split has only {len(puzzles)}")
    return puzzles


def make_splits(
    seed: int = 42,
    train_size: int = 1500,
    val_size: int = 64,
    test_size: int = 100,
    hard_size: int = 100,
) -> dict[str, list[Puzzle]]:
    """Hold out operand multisets, including all permutations and targets.

    Reserve 10% of the 1,540 triples each for validation and test. Independent
    RNGs keep the evaluation examples fixed when changing the training budget.
    The harder split draws exclusively from four-number puzzles.
    """
    triples = list(combinations_with_replacement(range(1, 21), 3))
    quads = list(combinations_with_replacement(range(1, 21), 4))
    random.Random(seed).shuffle(triples)
    random.Random(f"{seed}:quads").shuffle(quads)
    n = len(triples) // 10
    return {
        "train": _take(triples[2 * n :], train_size, random.Random(f"{seed}:train")),
        "val": _take(triples[:n], val_size, random.Random(f"{seed}:val")),
        "test": _take(triples[n : 2 * n], test_size, random.Random(f"{seed}:test")),
        "hard": _take(quads, hard_size, random.Random(f"{seed}:hard")),
    }
