"""Add four-number puzzles to training while reserving the evaluation sets."""

import random
from math import comb

from .puzzles import Puzzle, make_splits

HARD_RESERVE = 1_000


def _operands(puzzle: Puzzle) -> tuple[int, ...]:
    return tuple(sorted(puzzle.numbers))


def mixed_train(cfg, n_quads: int) -> list[Puzzle]:
    """Keep the training budget and every unmodified triple's position fixed."""
    if cfg.shots != 0:
        raise ValueError("The mixture experiment requires shots == 0")
    if not 0 <= cfg.hard_size <= HARD_RESERVE:
        raise ValueError(f"hard_size must be between 0 and {HARD_RESERVE}")
    if type(n_quads) is not int or not 0 <= n_quads <= cfg.train_size:
        raise ValueError("n_quads must be an integer between 0 and train_size")
    # Four operands from 1..20 with repetition, one prompt per multiset.
    if HARD_RESERVE + n_quads > comb(20 + 4 - 1, 4):
        raise ValueError("Not enough distinct four-number multisets for this mixture")

    splits = make_splits(
        cfg.data_seed, cfg.train_size, cfg.val_size, cfg.test_size, HARD_RESERVE + n_quads
    )
    train = splits["train"]
    quads = splits["hard"][HARD_RESERVE:]
    # A prefix of a single permutation preserves both the positions and the
    # assigned quadruples when moving from a smaller to a larger mixture.
    positions = list(range(len(train)))
    random.Random(f"{cfg.data_seed}:mixture").shuffle(positions)
    for index, puzzle in zip(positions[:n_quads], quads, strict=True):
        train[index] = puzzle

    held_out = splits["val"] + splits["test"] + splits["hard"][:HARD_RESERVE]
    if not set(map(_operands, train)).isdisjoint(map(_operands, held_out)):
        raise ValueError("Training operands overlap the reserved evaluation sets")
    if len(set(map(_operands, quads))) != n_quads:
        raise ValueError("Repeated four-number training multiset")
    # The original 1,500 triples can reuse a multiset with a different target.
    if len({(_operands(p), p.target) for p in train}) != len(train):
        raise ValueError("Duplicate training puzzle")
    return train
