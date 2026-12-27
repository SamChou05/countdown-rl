from types import SimpleNamespace

import pytest

from countdown import mixture_data
from countdown.mixture_data import mixed_train
from countdown.puzzles import Puzzle, grade, make_splits


def config(**changes):
    settings = {
        "seed": 7,
        "data_seed": 42,
        "train_size": 1500,
        "val_size": 64,
        "test_size": 150,
        "hard_size": 150,
        "shots": 0,
    }
    return SimpleNamespace(**(settings | changes))


def test_nested_mixtures_keep_unmodified_positions_and_reserve_first_thousand():
    splits = make_splits(42, 1500, 64, 150, 1300)
    small = mixed_train(config(), 75)
    large = mixed_train(config(), 300)
    original = splits["train"]
    assert len(small) == len(large) == len(original)
    assert sum(p != original[i] for i, p in enumerate(small)) == 75
    assert sum(p != original[i] for i, p in enumerate(large)) == 300
    for i, p in enumerate(small):
        if p != original[i]:
            assert p == large[i]
    assert {p for p in small if len(p.numbers) == 4} == set(splits["hard"][1000:1075])
    assert {p for p in large if len(p.numbers) == 4} == set(splits["hard"][1000:])
    assert all(grade(p, p.solution) == "correct" for p in large)

    reserved = splits["val"] + splits["test"] + splits["hard"][:1000]
    held_out = {tuple(sorted(p.numbers)) for p in reserved}
    groups = [tuple(sorted(p.numbers)) for p in large]
    assert held_out.isdisjoint(groups)
    assert len({g for g in groups if len(g) == 4}) == 300
    assert len({(g, p.target) for g, p in zip(groups, large, strict=True)}) == 1500


def test_zero_full_and_seed_control():
    cfg = config(train_size=12)
    assert mixed_train(cfg, 0) == make_splits(42, 12, 0, 0, 0)["train"]
    full = mixed_train(cfg, 12)
    assert all(len(p.numbers) == 4 for p in full)
    assert full == mixed_train(config(train_size=12, seed=17, hard_size=1000), 12)
    assert full != mixed_train(config(train_size=12, data_seed=43), 12)


@pytest.mark.parametrize(
    "changes,count",
    [
        ({"shots": 1}, 10),
        ({"hard_size": 1001}, 10),
        ({"hard_size": -1}, 10),
        ({}, -1),
        ({}, 1501),
        ({}, True),
        ({}, 1.5),
        ({"train_size": 8000}, 8000),
    ],
)
def test_invalid_designs(changes, count):
    with pytest.raises(ValueError):
        mixed_train(config(**changes), count)


def test_rejects_permuted_overlap_and_duplicates(monkeypatch):
    quad = Puzzle((1, 2, 3, 4), 10, "1+2+3+4")
    permuted = Puzzle((4, 3, 2, 1), 24, "4*3*2*1")
    triple = Puzzle((1, 2, 3), 6, "1+2+3")
    splits = {"train": [triple, triple], "val": [], "test": [], "hard": [quad] * 1000}
    monkeypatch.setattr(mixture_data, "make_splits", lambda *args: splits)
    with pytest.raises(ValueError, match="Duplicate training puzzle"):
        mixed_train(config(train_size=2), 0)
    splits["hard"].append(permuted)
    with pytest.raises(ValueError, match="overlap"):
        mixed_train(config(train_size=2), 1)
    splits["hard"] = [Puzzle((5, 5, 5, 5), 20, "5+5+5+5")] * 1000 + [quad, permuted]
    with pytest.raises(ValueError, match="Repeated four-number"):
        mixed_train(config(train_size=2), 2)
