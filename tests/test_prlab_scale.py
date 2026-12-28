import time
from collections import Counter
from types import SimpleNamespace

import pytest

from prlab import scale
from prlab.tasks import write_json


def candidate(n, **fields):
    row = {
        "number": n,
        "title": "Fix behavior",
        "fixed_sha": str(n),
        "tests": ("tests/dialects/test_spark.py",),
    }
    return SimpleNamespace(**{**row, **fields})


@pytest.mark.parametrize(
    "path,ok",
    [
        ("tests/dialects/test_duckdb.py", True),
        ("tests/dialects/test_bigquery.py", False),
        ("tests/test_optimizer.py", False),
        ("tests/dialects/test_foo.py.bak", False),
        ("tests/dialects/../test_bad.py", False),
    ],
)
def test_restrict_changed_modules(path, ok):
    assert scale.eligible(scale.PROFILES["sqlglot"], candidate(1, tests=(path,))) == ok


def test_batch_limits_deduplication_and_resume(tmp_path, monkeypatch):
    profile, second = scale.PROFILES["sqlglot"], scale.PROFILES["packaging"]

    def stream(p, nums):
        return [(p, None, candidate(n)) for n in nums]

    calls = []

    def attempt(root, project, history, c):
        calls.append((project.repo, c.number))
        return {"status": "rejected" if c.number == 3 else "verified"}

    monkeypatch.setattr(scale, "_attempt", attempt)
    monkeypatch.setattr(scale.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    write_json(
        tmp_path / "phase2" / "attempts" / profile.repo / "2.json",
        {"status": "rejected", "fixed_sha": "2"},
    )
    streams = [stream(profile, [1, 1, 2, 3, 4, 5]), stream(second, [1, 1])]
    opts = {
        "known": {(profile.repo, 1)},
        "target": 3,
        "jobs": 2,
        "limit": 10,
        "deadline": time.time() + 60,
        "retry": False,
    }
    counts = scale._batch(tmp_path, streams, **opts)
    assert counts == Counter(verified=2, rejected=1)
    assert sorted(calls) == sorted([(second.repo, 1), (profile.repo, 3), (profile.repo, 4)])
    calls.clear()
    assert not scale._batch(tmp_path, streams, **{**opts, "deadline": 0})
    assert not calls
    assert sum(scale._batch(tmp_path, streams, **{**opts, "limit": 1}).values()) == 1


def test_receipt_audit_validates_matrix_and_merge_identity(tmp_path, monkeypatch):
    row = {
        "repo": "project/lib",
        "url": "url",
        "merged_at": "2026-01-02",
        "base_sha": "old",
        "fixed_sha": "fixed",
        "package": "lib",
        "license": "MIT",
        "image": "pinned",
        "exclude": [],
    }
    green = {"status": "pass", "ids": ["check"], "passed": True, "count": 1, "skipped": []}
    red = {**green, "passed": False, "status": "fail", "failures": ["check"]}
    row.update(original=green, compatibility=green, regression=red, reference=green)

    def meta(folder):
        return {**row, "number": int(folder.name)}

    for n in (123, 124):
        write_json(tmp_path / "tasks" / "project" / "lib" / str(n) / "verified.json", {})
    monkeypatch.setattr(scale, "verified", meta)
    records = scale.inventory(tmp_path)
    assert len(records) == 1 and records[0]["reproduced_failures"] == 1
    row["reference"] = {**green, "skipped": ["check"]}
    with pytest.raises(ValueError, match="failure"):
        scale.inventory(tmp_path)
    row["reference"] = green
    row["compatibility"] = {**green, "ids": ["different"]}
    with pytest.raises(ValueError, match="inconsistent"):
        scale.inventory(tmp_path)
