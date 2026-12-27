import io
import json
import stat
import zipfile
from unittest.mock import Mock

import pytest

from prlab import miner
from prlab.miner import Miner, MiningError, SkipPR

BASE, FIXED = "a" * 40, "b" * 40
REPO = "org/example"


def pull(number=7, **fields):
    project = {"private": False, "full_name": REPO, "license": {"spdx_id": "MIT"}}
    return {
        "number": number,
        "title": "Handle an empty iterable",
        "body": "metadata that should stay out of the cache",
        "merged_at": "2026-01-07T13:00:00Z",
        "merge_commit_sha": FIXED,
        "changed_files": 3,
        "base": {"repo": project, "sha": "c" * 40},
        **fields,
    }


def change(filename, status="modified"):
    return {"filename": filename, "status": status, "additions": 2, "deletions": 0}


def archive(sha, extra=None, mode=stat.S_IFREG):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        prefix = f"example-{sha}/"
        z.comment = sha.encode()
        z.writestr(prefix + "example/code.py", sha)
        z.writestr(prefix + "example/other/helper.py", "unchanged")
        z.writestr(prefix + "tests/test_old.py", "unchanged")
        z.writestr(prefix + "tests/setup.sh", "ignored")
        z.writestr(prefix + "conftest.py", "ignored")
        if sha == FIXED:
            z.writestr(prefix + "tests/test_code.py", "new test")
        if extra is not None:
            info = zipfile.ZipInfo(prefix + extra)
            info.external_attr = mode << 16
            z.writestr(info, "payload")
    return data.getvalue()


@pytest.fixture
def project(tmp_path, monkeypatch):
    files = [change("example/code.py"), change("tests/test_code.py", "added"), change("README.md")]
    merge = {"sha": FIXED, "parents": [{"sha": BASE}, {"sha": "d" * 40}], "files": files.copy()}
    api = {
        f"repos/{REPO}/pulls/7": pull(),
        f"repos/{REPO}/pulls/7/files?per_page=100": files,
        f"repos/{REPO}/commits/{FIXED}?per_page=100": merge,
    }
    archives = {f"https://codeload.github.com/{REPO}/zip/{s}": archive(s) for s in (BASE, FIXED)}
    monkeypatch.setattr(miner, "_api", api.__getitem__)
    monkeypatch.setattr(miner, "_download", archives.__getitem__)
    return Miner(tmp_path, REPO, "example"), api, archives


def test_fetch_first_parent_complete_sources_and_replay_offline(project):
    client, api, archives = project
    # A two-parent merge may have reconciled extra edits since the PR opened.
    files = api[f"repos/{REPO}/pulls/7/files?per_page=100"]
    files[0] = {**files[0], "additions": 4}
    record = client.fetch(7)
    assert record.base_sha == BASE and record.fixed_sha == FIXED
    assert record.url == "https://github.com/org/example/pull/7"
    assert record.license == "MIT"
    assert (record.base / "example/code.py").read_text() == BASE
    assert (record.fixed / "example/code.py").read_text() == FIXED
    assert not (record.base / "tests/test_code.py").exists()
    assert (record.fixed / "tests/test_code.py").read_text() == "new test"
    assert (record.fixed / "example/other/helper.py").read_text() == "unchanged"
    assert not (record.fixed / "tests/setup.sh").exists()
    assert not (record.fixed / "conftest.py").exists()
    assert (
        api[f"repos/{REPO}/pulls/7"]["body"] not in (record.base.parent / "record.json").read_text()
    )
    api.clear()
    archives.clear()
    assert client.fetch(7) == record
    (record.base / "example/code.py").write_text("corrupted")
    with pytest.raises(MiningError, match="Cached source changed"):
        client.fetch(7)


def test_discover_filters_and_caches_only_numbers(project):
    client, api, _ = project
    private = pull(9)
    private["base"]["repo"]["private"] = True
    endpoint = f"repos/{REPO}/pulls?state=closed&sort=updated&direction=desc&page=2&per_page=10"
    api[endpoint] = [
        pull(8),
        private,
        pull(10, merged_at=None),
        pull(11, title="Revert last fix"),
        pull(12, labels=[{"name": "security"}]),
        pull(13, title="Update docs"),
        pull(14, body="Change a cryptographic algorithm"),
        pull(15, title="Fix equality and hashing"),
    ]
    assert client.discover(2, 10) == [8, 15]
    api.clear()
    assert client.discover(2, 10) == [8, 15]
    assert json.loads(next(client.cache.glob("*.json")).read_text()) == [8, 15]


@pytest.mark.parametrize(
    "reason", ["private", "unmerged", "sensitive", "partial", "different", "new", "outside"]
)
def test_reject_before_download(project, reason):
    client, api, archives = project
    archives.clear()
    pr = api[f"repos/{REPO}/pulls/7"]
    files = api[f"repos/{REPO}/pulls/7/files?per_page=100"]
    if reason == "private":
        pr["base"]["repo"]["private"] = True
    elif reason == "unmerged":
        pr["merged_at"] = None
    elif reason == "sensitive":
        pr["title"] = "Fix a security vulnerability"
    elif reason == "partial":
        api[f"repos/{REPO}/commits/{FIXED}?per_page=100"]["parents"].pop()
        files[0] = {**files[0], "additions": 4}
    elif reason == "different":
        files[0] = change("example/other.py")
    elif reason == "new":
        files[0] = change("example/code.py", "added")
    else:
        files[-1] = change("setup.py")
    with pytest.raises(SkipPR):
        client.fetch(7)
    assert not list(client.cache.iterdir())


@pytest.mark.parametrize(
    "name,mode",
    [
        ("example/../../escape.py", stat.S_IFREG),
        ("tests/.hidden.py", stat.S_IFREG),
        ("tests/a\\b.py", stat.S_IFREG),
        ("example/link.py", stat.S_IFLNK),
        ("example/special.py", stat.S_IFIFO),
        ("tests/undeclared.py", stat.S_IFREG),
    ],
)
def test_unsafe_or_inconsistent_source_is_never_published(project, name, mode):
    client, _, archives = project
    archives[f"https://codeload.github.com/{REPO}/zip/{FIXED}"] = archive(FIXED, name, mode)
    with pytest.raises(SkipPR):
        client.fetch(7)
    assert not list(client.cache.iterdir())


def test_snapshot_size_limit(project, monkeypatch):
    client, _, _ = project
    monkeypatch.setattr(miner, "_MAX_FILE", 10)
    with pytest.raises(SkipPR, match="size limit"):
        client.fetch(7)


def test_public_fallback_and_network_failure_are_distinct_from_ineligibility(monkeypatch):
    monkeypatch.setattr(miner.subprocess, "run", Mock(side_effect=FileNotFoundError))
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = b"[]"
    opener = Mock()
    opener.open.return_value = response
    monkeypatch.setattr(miner.urllib.request, "build_opener", Mock(return_value=opener))
    assert miner._api("example") == []
    assert opener.open.call_args.args[0].full_url == "https://api.github.com/example"
    response.read.assert_called_once_with(miner._MAX_DOWNLOAD + 1)
    monkeypatch.setattr(miner, "_MAX_DOWNLOAD", 1)
    with pytest.raises(MiningError, match="exceeds"):
        miner._api("example")
    opener.open.side_effect = OSError("secret network detail")
    with pytest.raises(MiningError, match="Cannot download") as error:
        miner._api("example")
    assert "secret" not in str(error.value)
