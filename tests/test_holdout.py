from types import SimpleNamespace

import numpy as np
import pytest

from countdown.holdout import ORDER, report, reserved
from countdown.mixture_data import mixed_train
from countdown.puzzles import grade, make_splits


def test_reserved_ids_are_new():
    cfg = SimpleNamespace(
        data_seed=42,
        hard_size=150,
        eval_k=4,
        max_tokens=24,
        shots=0,
        val_size=64,
        test_size=150,
        train_size=1500,
    )
    pool = reserved(cfg)
    assert list(pool) == list(range(150, 1000))
    assert all(grade(p, p.solution) == "correct" for p in pool.values())
    keys = {tuple(sorted(p.numbers)) for p in pool.values()}
    assert len(keys) == 850
    previous = make_splits(42, 0, 0, 0, 150)["hard"] + mixed_train(cfg, 300)
    assert not keys.intersection(tuple(sorted(p.numbers)) for p in previous)
    cfg.hard_size = 149
    with pytest.raises(ValueError):
        reserved(cfg)


def test_holdout_rates():
    rows = {name: np.zeros((2, 3, 3)) for name in ORDER}
    rows["F"][0, 0] = [0.25, 0.5, 1]
    text = report(rows)
    assert "1/24 (4.17%) | 2/24 (8.33%) | 1/6 (16.67%)" in text
    assert "| F − C | +4.2" in text
