"""Exercise the pilot and its independent audit without running repository code."""

import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from prlab import audit, pilot, tasks
from prlab.edits import menu
from prlab.patches import apply_patch
from prlab.policy import Example
from prlab.runner import Result

MORE = "more_itertools/more.py"
RECIPES = "more_itertools/recipes.py"
INTERLEAVE = '''def interleave_evenly(lengths):
    """Synthetic pre-fix function."""
    dims = len(lengths)
    yield lengths[0]
'''
PRODUCT = '''def random_product(*inputs, repeat=1):
    """Synthetic pre-fix function."""
    return tuple(inputs) * repeat
'''
BOUNDARY = ("test_boundary.Boundary.test_zero_repeat",)


def put(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def options(prompt):
    return [line[3:] for line in prompt.splitlines()[-4:]]


def test_menu_uses_only_public_source_and_each_diff_matches_its_option(tmp_path):
    public = tmp_path / "public"
    put(public, MORE, INTERLEAVE)
    choices = menu(public, 1193)
    put(tmp_path, "regression/test_hidden.py", "PRIVATE_TEST")
    put(tmp_path, "reference/" + MORE, "REFERENCE_SOLUTION")
    tasks.write_json(public / "problem.json", {"description": "PR_TITLE"})
    assert menu(public, 1193) == choices
    assert "dims = len(lengths)\n    if <HOLE>:\n        return" in choices.prompt
    assert set(options(choices.prompt)) == {"dims == 0", "dims == 1", "dims < 0", "lengths is None"}
    for expr, patch in zip(options(choices.prompt), choices.patches, strict=True):
        expected = INTERLEAVE.replace("    yield", f"    if {expr}:\n        return\n    yield")
        assert apply_patch({MORE: INTERLEAVE}, patch) == {MORE: expected}
    assert (public / MORE).read_text() == INTERLEAVE


def test_missing_or_corrupt_reward_never_invokes_grader(tmp_path, monkeypatch):
    task = tmp_path / "task"
    task.mkdir()
    evaluate = Mock(side_effect=AssertionError("grader called during optimization"))
    monkeypatch.setattr(pilot, "evaluate", evaluate)
    with pytest.raises(ValueError, match="missing rewards"):
        pilot.cached_grade(tmp_path, task, "patch", execute=False)
    key = tasks.fingerprint(task, "patch")
    for row in ({"key": key, "passed": 1}, {"key": "stale", "passed": True}):
        tasks.write_json(tmp_path / "grades" / f"{key}.json", row)
        with pytest.raises(ValueError, match="malformed"):
            pilot.cached_grade(tmp_path, task, "patch", execute=False)
    evaluate.assert_not_called()


@pytest.mark.parametrize(
    "reason,error", [("regression timed out", RuntimeError), ("invalid patch: context", ValueError)]
)
def test_failed_execution_is_not_cached_as_a_negative_reward(tmp_path, monkeypatch, reason, error):
    monkeypatch.setattr(pilot, "evaluate", Mock(return_value=tasks.Grade(False, reason)))
    with pytest.raises(error):
        pilot.cached_grade(tmp_path, tmp_path / "task", "patch", execute=True)
    assert not list((tmp_path / "grades").glob("*.json"))


@pytest.fixture
def scored(tmp_path, monkeypatch):
    root = tmp_path / "tasks" / pilot.REPO
    for number, merged, module, source in [
        (1193, "2026-10-14T23:59:59Z", MORE, INTERLEAVE),
        (1359, "2026-10-15T00:00:00Z", RECIPES, PRODUCT),
    ]:
        task = root / str(number)
        put(task / "public", module, source)
        put(task / "regression", "test.py", "PRIVATE_TEST")
        meta = {
            "merged_at": merged,
            "base_sha": "old",
            "fixed_sha": "new",
            "title": "PRIVATE_TITLE",
            "snapshot": tasks._snapshot(task),
        }
        meta["checksum"] = tasks._checksum(meta)
        tasks.write_json(task / "verified.json", meta)

    def grade(task, patch):
        # Both '<' and '<=' pass the synthetic upstream tests for negative repeats.
        passed = any(s in patch for s in ("if dims == 0:", "if repeat < 0:", "if repeat <= 0:"))
        return tasks.Grade(passed, "PRIVATE_OUTCOME")

    monkeypatch.setattr(pilot, "EXERCISES", (1359, 1193))
    monkeypatch.setattr(pilot, "evaluate", grade)
    assert pilot.score(tmp_path, [1359, 1193, 1359], jobs=1) == [2, 1]
    monkeypatch.setattr(pilot, "evaluate", Mock(side_effect=AssertionError("unexpected grading")))
    return root / "1359"


def test_dataset_splits_at_merge_cutoff_without_leaking_metadata_or_outcomes(scored, tmp_path):
    train, heldout = pilot.dataset(tmp_path)
    assert [row.key for row in train] == ["1193"]
    assert [row.key for row in heldout] == ["1359"]
    assert all("PRIVATE" not in row.prompt for row in train + heldout)
    assert sum(train[0].rewards) == 1 and sum(heldout[0].rewards) == 2
    for path in (tmp_path / "grades").glob("*.json"):
        row = json.loads(path.read_text())
        if row["task"] == scored.name:
            tasks.write_json(path, {**row, "passed": not row["passed"]})
    new_train, new_heldout = pilot.dataset(tmp_path)
    assert new_train == train
    assert new_heldout[0].prompt == heldout[0].prompt
    assert new_heldout[0].rewards == tuple(1 - x for x in heldout[0].rewards)


def test_every_order_preserves_the_reward_of_each_edit():
    header = "A) code in the header\n\nPick an edit"
    values = {"x": 1, "y": 2, "z": 3, "w": 4}
    original = Example("key", header + "\nA) x\nB) y\nC) z\nD) w", tuple(values.values()))
    variants = list(pilot.permutations_for(original))
    assert len(variants) == len({row.prompt for row in variants}) == 24
    for row in variants:
        assert row.key == original.key and row.prompt.startswith(header + "\n")
        assert row.rewards == tuple(values[edit] for edit in options(row.prompt))
    for pos in range(4):
        assert Counter(options(row.prompt)[pos] for row in variants) == dict.fromkeys(values, 6)


def test_independent_zero_repeat_audit_preserves_training_data(scored, tmp_path, monkeypatch):
    fixed = tmp_path / "fixed"
    put(fixed, RECIPES, "# upstream fix\n" + PRODUCT)
    pr = SimpleNamespace(base_sha="old", fixed_sha="new", fixed=fixed)
    monkeypatch.setattr(audit.Miner, "fetch", lambda self, n: pr)
    seen = []

    def check(files, tests, exclude):
        assert not exclude and "repeat=0" in (tests / "test_boundary.py").read_text()
        body = files[RECIPES]
        seen.append(body)
        fails = "if repeat <= 0:" in body or "if repeat == 0:" in body
        return Result("fail" if fails else "pass", BOUNDARY, failures=BOUNDARY if fails else ())

    monkeypatch.setattr(audit, "_suite", check)
    edits = options(menu(scored / "public", 1359).prompt)
    correct = edits.index("repeat < 0")
    false_positive = edits.index("repeat <= 0")
    run = tmp_path / "run"
    metrics = {}
    for stage, choice in (("before", correct), ("after", false_positive)):
        predictions = [
            {"key": "other", "greedy": 0},
            {"key": "1359", "choice": choice, "greedy": 1},
        ]
        metrics[stage] = {"heldout": {"predictions": predictions}}
    tasks.write_json(run / "metrics.json", metrics)
    before = pilot.dataset(tmp_path)
    report = audit.audit(tmp_path, run)
    assert seen[:2] == [PRODUCT, "# upstream fix\n" + PRODUCT] and len(seen) == 6
    assert report["actions"][false_positive] == {
        "upstream": True,
        "accepts_zero": False,
        "combined": False,
    }
    assert report["before"]["upstream"] == report["after"]["upstream"] == 0.5
    assert report["before"]["combined"] == 0.5 and report["after"]["combined"] == 0
    assert json.loads((run / "audit.json").read_text()) == report
    assert json.loads((run / "metrics.json").read_text()) == metrics
    assert pilot.dataset(tmp_path) == before


@pytest.mark.parametrize(
    "result",
    [Result("error"), Result("pass", ("wrong",)), Result("pass", BOUNDARY, skipped=BOUNDARY)],
)
def test_boundary_check_requires_the_expected_test_to_run(result, monkeypatch):
    monkeypatch.setattr(audit, "_suite", Mock(return_value=result))
    with pytest.raises(RuntimeError, match="could not run"):
        audit._boundary({})
