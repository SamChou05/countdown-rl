"""Keep the model's pre-fix view separate from test overlays and qualification data."""

import hashlib
import json
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import runner
from .patches import apply_patch

# These three stress tests start 100 threads each. The runner permits 64 tasks.
STRESS = (
    "test_more.TestConcurrentTee.test_concurrent_consumers",
    "test_more.TestSerialize.test_concurrent_calls",
    "test_more.TestSynchronized.test_concurrent_calls",
)


class Rejected(ValueError):
    """The PR cannot give a reliable reward with this test harness."""


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def source(root: Path, package: str) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text()
        for path in sorted((root / package).rglob("*.py"))
    }


def _engine(profile):
    if profile == "unittest":
        return runner
    if profile == "pytest":
        from . import pytest_runner

        return pytest_runner
    raise ValueError("unknown test profile")


def _suite(
    files: dict[str, str],
    tests: Path,
    exclude: tuple[str, ...],
    *,
    profile: str = "unittest",
    paths: tuple[str, ...] = (),
) -> runner.Result:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for name, body in files.items():
            path = root / name
            if not path.is_relative_to(root) or ".." in path.parts or path.suffix != ".py":
                raise ValueError("unsafe source path")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
        shutil.copytree(tests, root / "tests", symlinks=True)
        return _engine(profile).run_suite(root, exclude=exclude, paths=paths)


def _complete(result: runner.Result, expected: dict) -> bool:
    return (
        result.passed
        and Counter(result.ids) == Counter(expected["ids"])
        and Counter(result.skipped) == Counter(expected["skipped"])
    )


def _check(result: runner.Result) -> None:
    if result.status in {"timeout", "error"}:
        raise RuntimeError(f"test runner {result.status}: {result.output[-500:]}")


def _summary(result: runner.Result) -> dict:
    return {k: v for k, v in result.as_dict().items() if k != "output"}


def _snapshot(task: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(task.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in task")
        if path.is_file() and path != task / "verified.json":
            digest.update(path.relative_to(task).as_posix().encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _checksum(meta: dict) -> str:
    payload = {k: v for k, v in meta.items() if k != "checksum"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def verified(task: Path) -> dict:
    meta = json.loads((task / "verified.json").read_text())
    if meta["snapshot"] != _snapshot(task) or meta.get("checksum") != _checksum(meta):
        raise ValueError("task files changed since qualification")
    return meta


def qualify(
    pr,
    target: Path,
    *,
    profile: str = "unittest",
    paths: tuple[str, ...] = (),
    source_dir: str = "",
) -> dict:
    """Run the 2x2 matrix of old/new production code and old/new tests."""
    engine = _engine(profile)
    options = {"profile": profile, "paths": paths}
    exclude = STRESS if pr.repo == "more-itertools/more-itertools" else ()
    if target.exists():
        meta = verified(target)
        if (
            meta["base_sha"],
            meta["fixed_sha"],
            meta["image"],
            meta.get("profile", "unittest"),
            meta.get("paths", []),
            meta.get("source_dir", ""),
            meta["repo"],
            meta["number"],
            meta["package"],
            meta["exclude"],
        ) != (
            pr.base_sha,
            pr.fixed_sha,
            engine.IMAGE,
            profile,
            list(paths),
            source_dir,
            pr.repo,
            pr.number,
            pr.package,
            list(exclude),
        ):
            raise ValueError("different snapshot or image: choose a fresh work directory")
        return meta
    old, new = (source(p, pr.package) for p in (pr.base, pr.fixed))
    if not old or old.keys() != new.keys() or old == new:
        raise Rejected("need a change to existing Python source files")
    before = _suite(old, pr.base / "tests", exclude, **options)
    _check(before)
    if not before.passed:
        raise Rejected(f"original suite fails: {before.failures[:2]}")
    red = _suite(old, pr.fixed / "tests", exclude, **options)
    _check(red)
    if (
        red.status != "fail"
        or not red.failures
        or any("_FailedTest" in name for name in red.failures)
    ):
        raise Rejected("no reproduced regression or tests could not be imported")
    green = _suite(new, pr.fixed / "tests", exclude, **options)
    _check(green)
    if not green.passed or not set(red.failures) <= set(green.ids) - set(green.skipped):
        raise Rejected("reference does not pass the failing tests")
    if Counter(red.ids) != Counter(green.ids) or Counter(red.skipped) != Counter(green.skipped):
        raise Rejected("test discovery or skips changed between revisions")
    compatibility = _suite(new, pr.base / "tests", exclude, **options)
    _check(compatibility)
    if not _complete(compatibility, _summary(before)):
        raise Rejected("reference fails compatibility with original tests")
    meta = {
        key: getattr(pr, key)
        for key in (
            "number",
            "repo",
            "package",
            "title",
            "url",
            "license",
            "merged_at",
            "base_sha",
            "fixed_sha",
        )
    }
    meta.update(
        image=engine.IMAGE,
        profile=profile,
        paths=list(paths),
        source_dir=source_dir,
        exclude=list(exclude),
        original=_summary(before),
        regression=_summary(red),
        reference=_summary(green),
        compatibility=_summary(compatibility),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as d:
        task = Path(d) / "task"
        public = task / "public"
        # Only this folder may be handed to an external solver.
        shutil.copytree(pr.base / pr.package, public / pr.package)
        write_json(public / "problem.json", {"description": pr.title, "package": pr.package})
        shutil.copytree(pr.base / "tests", task / "original")
        shutil.copytree(pr.fixed / "tests", task / "regression")
        meta["snapshot"] = _snapshot(task)
        meta["checksum"] = _checksum(meta)
        write_json(task / "verified.json", meta)
        task.rename(target)
    return meta


@dataclass(frozen=True)
class Grade:
    passed: bool
    reason: str
    failed: tuple[str, ...] = ()


def evaluate(task: Path, patch: str) -> Grade:
    """Re-run tests on a disposable copy for every new candidate. Fail closed."""
    meta = verified(task)
    profile = meta.get("profile", "unittest")
    if meta["image"] != _engine(profile).IMAGE:
        raise RuntimeError("requalify task with the current image")
    files = source(task / "public", meta["package"])
    try:
        candidate = apply_patch(files, patch)
    except ValueError as err:
        return Grade(False, f"invalid patch: {err}")
    for name in ("regression", "original"):
        result = _suite(
            candidate,
            task / name,
            tuple(meta["exclude"]),
            profile=profile,
            paths=tuple(meta.get("paths", ())),
        )
        if result.status == "timeout":
            return Grade(False, f"{name} timed out")
        _check(result)
        if not _complete(result, meta[name]):
            return Grade(False, f"{name} failed or changed discovery/skips", result.failures)
    return Grade(True, "both suites passed")


def fingerprint(task: Path, patch: str) -> str:
    """Invalidate cached rewards if the task, runner, grader or patch changes."""
    digest = hashlib.sha256(patch.encode())
    for path in [
        Path(__file__),
        Path(runner.__file__),
        Path(__file__).with_name("patches.py"),
        Path(__file__).with_name("pytest_runner.py"),
        *sorted(task.rglob("*")),
    ]:
        if path.is_file():
            digest.update(
                str(path.relative_to(task) if path.is_relative_to(task) else path.name).encode()
            )
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
