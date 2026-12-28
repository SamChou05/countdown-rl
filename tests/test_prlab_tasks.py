"""Run qualification and grading against tiny on-disk snapshots without Docker."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from prlab import runner, tasks
from prlab.miner import PullRequest
from prlab.patches import make_patch
from prlab.runner import Result

SOURCE = "pkg/value.py"
TEST = "tests/test_value.py"
OLD, FIXED, CANDIDATE = "VALUE = 1\n", "VALUE = 2\n", "VALUE = 1 + 1\n"
ORIGINAL, REGRESSION = "# original tests\n", "# regression tests\n"
PATCH = make_patch(SOURCE, OLD, CANDIDATE)
BASE = Result("pass", ("existing",), output="private logs")
RED = Result("fail", ("existing", "new"), failures=("new",))
GREEN = Result("pass", ("new", "existing"))  # Discovery order can vary.
MATRIX = [(OLD, ORIGINAL), (OLD, REGRESSION), (FIXED, REGRESSION), (FIXED, ORIGINAL)]


@pytest.fixture
def pr(tmp_path):
    base, fixed = tmp_path / "base", tmp_path / "fixed"
    for root, code, tests in [(base, OLD, ORIGINAL), (fixed, FIXED, REGRESSION)]:
        (root / "pkg").mkdir(parents=True)
        (root / "tests").mkdir()
        (root / SOURCE).write_text(code)
        (root / TEST).write_text(tests)
    return PullRequest(
        repo="example/pkg",
        package="pkg",
        number=123,
        title="Double the value",
        merged_at="2025-02-01T00:00:00Z",
        base_sha="a" * 40,
        fixed_sha="b" * 40,
        base=base,
        fixed=fixed,
        url="https://github.com/example/pkg/pull/123",
        license="MIT",
    )


@pytest.fixture
def suite(monkeypatch):
    results = dict(zip(MATRIX, [BASE, RED, GREEN, BASE], strict=True))
    results[CANDIDATE, REGRESSION] = GREEN
    results[CANDIDATE, ORIGINAL] = BASE
    calls = []

    def run(snapshot, **kwargs):
        code = (snapshot / SOURCE).read_text()
        tests = (snapshot / TEST).read_text()
        calls.append((code, tests, kwargs["exclude"]))
        return results[code, tests]

    monkeypatch.setattr(runner, "run_suite", run)
    return SimpleNamespace(results=results, calls=calls)


@pytest.fixture
def task(tmp_path, pr, suite):
    target = tmp_path / "task"
    tasks.qualify(pr, target)
    suite.calls.clear()
    return target


@pytest.mark.parametrize(
    "repo, exclude", [("example/pkg", ()), ("more-itertools/more-itertools", tasks.STRESS)]
)
def test_qualification_matrix_and_public_view(tmp_path, pr, suite, repo, exclude):
    pr = replace(pr, repo=repo)
    task = tmp_path / "task"
    meta = tasks.qualify(pr, task)
    assert suite.calls == [(code, tests, exclude) for code, tests in MATRIX]
    assert meta["exclude"] == list(exclude)
    assert meta["image"] == runner.IMAGE
    assert meta["regression"]["failures"] == ["new"]
    assert meta["original"]["passed"] and meta["reference"]["passed"]
    assert meta["compatibility"]["passed"] and "output" not in meta["original"]
    public = task / "public"
    assert {p.relative_to(public).as_posix() for p in public.rglob("*") if p.is_file()} == {
        SOURCE,
        "problem.json",
    }
    assert json.loads((public / "problem.json").read_text()) == {
        "description": pr.title,
        "package": pr.package,
    }
    assert (public / SOURCE).read_text() == OLD
    assert (task / "original/test_value.py").read_text() == ORIGINAL
    assert (task / "regression/test_value.py").read_text() == REGRESSION

    suite.calls.clear()
    assert tasks.qualify(pr, task) == meta
    assert not suite.calls
    # An alternative implementation can pass. Check both suites and preserve the pre-fix view.
    assert tasks.evaluate(task, PATCH).passed
    assert suite.calls == [(CANDIDATE, REGRESSION, exclude), (CANDIDATE, ORIGINAL, exclude)]
    assert tasks.verified(task) == meta


@pytest.mark.parametrize(
    "step, result",
    [
        (0, Result("fail", ("existing",), failures=("existing",))),
        (1, GREEN),  # No reproduced failure.
        (1, replace(RED, failures=())),
        (1, replace(RED, failures=("unittest.loader._FailedTest.test_value",))),
        (2, RED),
        (2, BASE),  # Failing test disappeared.
        (2, replace(GREEN, skipped=("new",))),
        (2, replace(GREEN, ids=("new", "new"))),
        (2, replace(GREEN, skipped=("existing",))),
        (3, RED),
        (3, GREEN),
        (3, replace(BASE, skipped=("existing",))),
    ],
)
def test_nonqualifying_pr_is_not_published(tmp_path, pr, suite, step, result):
    suite.results[MATRIX[step]] = result
    target = tmp_path / "task"
    with pytest.raises(tasks.Rejected):
        tasks.qualify(pr, target)
    assert len(suite.calls) == step + 1
    assert not target.exists()


@pytest.mark.parametrize("step", range(4))
@pytest.mark.parametrize("status", ["timeout", "error"])
def test_runner_problems_abort_qualification(tmp_path, pr, suite, step, status):
    suite.results[MATRIX[step]] = Result(status, output="runner diagnostic")
    target = tmp_path / "task"
    with pytest.raises(RuntimeError, match="runner diagnostic"):
        tasks.qualify(pr, target)
    assert not target.exists()


@pytest.mark.parametrize("change", ["unchanged", "added", "removed"])
def test_requires_edits_to_existing_files(tmp_path, pr, suite, change):
    if change == "unchanged":
        (pr.fixed / SOURCE).write_text(OLD)
    elif change == "added":
        (pr.fixed / "pkg/new.py").touch()
    else:
        (pr.fixed / SOURCE).unlink()
    with pytest.raises(tasks.Rejected):
        tasks.qualify(pr, tmp_path / "task")
    assert not suite.calls


@pytest.mark.parametrize(
    "tests, result",
    [
        (REGRESSION, RED),
        (REGRESSION, replace(GREEN, skipped=("new",))),
        (REGRESSION, replace(GREEN, ids=("new", "new"))),
        (REGRESSION, Result("timeout")),
        (ORIGINAL, Result("fail", ("existing",), failures=("existing",))),
        (ORIGINAL, GREEN),
        (ORIGINAL, Result("timeout")),
    ],
)
def test_grade_requires_two_complete_passes(task, suite, tests, result):
    suite.results[CANDIDATE, tests] = result
    grade = tasks.evaluate(task, PATCH)
    assert not grade.passed and grade.failed == result.failures
    assert len(suite.calls) == (1 if tests == REGRESSION else 2)
    assert (task / "public" / SOURCE).read_text() == OLD


def test_runner_error_is_not_a_negative_reward(task, suite):
    suite.results[CANDIDATE, ORIGINAL] = Result("error", output="unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        tasks.evaluate(task, PATCH)


@pytest.mark.parametrize("name", [TEST, "original/test_value.py", "regression/test_value.py"])
def test_candidate_cannot_bundle_test_edits(task, suite, name):
    before = ORIGINAL if name.startswith("original/") else REGRESSION
    forged = make_patch(name, before, "# removed tests\n")
    grade = tasks.evaluate(task, PATCH + forged)
    assert not grade.passed and "invalid patch" in grade.reason
    assert not suite.calls
    assert (task / "regression/test_value.py").read_text() == REGRESSION


@pytest.mark.parametrize("name", ["../outside.py", "pkg/../other.py", "pkg/readme.txt"])
def test_reject_invalid_source_paths_before_staging(pr, suite, name):
    with pytest.raises(ValueError, match="unsafe source"):
        tasks._suite({name: OLD}, pr.base / "tests", ())
    assert not suite.calls


def test_fingerprint_includes_runner_source(task, tmp_path, monkeypatch):
    path = tmp_path / "runner.py"
    monkeypatch.setattr(runner, "__file__", str(path))
    path.write_text("# version one\n")
    key = tasks.fingerprint(task, PATCH)
    path.write_text("# version two\n")
    assert tasks.fingerprint(task, PATCH) != key


def test_cache_identity_and_image_guard(task, pr, suite, monkeypatch):
    with pytest.raises(ValueError):
        tasks.qualify(replace(pr, fixed_sha="c" * 40), task)
    monkeypatch.setattr(runner, "IMAGE", "other")
    with pytest.raises(ValueError):
        tasks.qualify(pr, task)
    with pytest.raises(RuntimeError):
        tasks.evaluate(task, PATCH)
    assert not suite.calls


@pytest.mark.parametrize(
    "name",
    [
        "public/" + SOURCE,
        "public/problem.json",
        "original/test_value.py",
        "regression/test_value.py",
    ],
)
def test_changed_snapshot_cannot_reuse_qualification_or_reward(task, pr, suite, name):
    key = tasks.fingerprint(task, PATCH)
    assert key != tasks.fingerprint(task, make_patch(SOURCE, OLD, FIXED))
    (task / name).write_text("changed\n")
    assert key != tasks.fingerprint(task, PATCH)
    with pytest.raises(ValueError):
        tasks.qualify(pr, task)
    with pytest.raises(ValueError):
        tasks.evaluate(task, PATCH)
    assert not suite.calls


def test_symlink_to_identical_content_is_rejected(task, pr, suite):
    path = task / "public" / SOURCE
    path.unlink()
    path.symlink_to(pr.base / SOURCE)
    with pytest.raises(ValueError, match="symlink"):
        tasks.evaluate(task, PATCH)
    assert not suite.calls


def test_pinned_test_profile_carried_into_grading(tmp_path, pr, monkeypatch):
    from prlab import pytest_runner

    seen = []

    def run(root, *, exclude, paths):
        seen.append((paths, exclude))
        if (root / TEST).read_text() == ORIGINAL:
            return BASE
        return RED if (root / SOURCE).read_text() == OLD else GREEN

    monkeypatch.setattr(pytest_runner, "run_suite", run)
    task = tmp_path / "pytest"
    meta = tasks.qualify(pr, task, profile="pytest", paths=(TEST,), source_dir="src")
    assert meta["image"] == pytest_runner.IMAGE
    assert meta["paths"] == [TEST] and meta["source_dir"] == "src"
    assert tasks.evaluate(task, PATCH).passed
    assert seen == [((TEST,), ())] * 6
    with pytest.raises(ValueError):
        tasks.qualify(pr, task)
