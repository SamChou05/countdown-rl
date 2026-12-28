"""Build a tiny synthetic bare repository. No network, checkout, or imported snapshot."""

from dataclasses import replace

import pytest

from prlab import history, miner
from prlab.history import History, MiningError, SkipPR

REPO = "org/library"


@pytest.fixture
def project(tmp_path, monkeypatch):
    client = History(tmp_path, REPO, "pkg", source_dir="src", tests_dir="check")
    client.git.mkdir(parents=True)
    history._git(client.git, "init", "--bare", "--template=", "--initial-branch=main")
    # Feed real Git plumbing so the log, name-status, and batch formats are tested together.
    history._git(
        client.git,
        "fast-import",
        "--quiet",
        data=b"""commit refs/heads/main
mark :1
committer A <a@example.org> 1600000001 +0000
data <<END
Initial
END
M 100644 inline src/pkg/code.py
data 1
a
M 100644 inline check/test_old.py
data 1
b
M 100644 inline check/setup.sh
data 1
c

commit refs/heads/main
mark :2
committer A <a@example.org> 1600000002 +0000
data <<END
Old fix (#7)
END
M 100644 inline src/pkg/code.py
data 1
d
M 100644 inline check/test_new.py
data 1
e

commit refs/heads/topic
mark :3
committer A <a@example.org> 1600000003 +0000
data <<END
Unmerged (#8)
END
from :2
M 100644 inline src/pkg/code.py
data 1
f
M 100644 inline check/test_new.py
data 1
g

commit refs/heads/main
mark :4
committer A <a@example.org> 1600000004 +0000
data <<END
Merge pull request #9 from org/topic

New fix
END
from :2
merge :3
M 100644 inline src/pkg/code.py
data 1
f
M 100644 inline check/test_new.py
data 1
g

commit refs/heads/main
committer A <a@example.org> 1600000005 +0000
data <<END
Security fix (#10)
END
M 100644 inline src/pkg/code.py
data 1
h
M 100644 inline check/test_new.py
data 1
i

commit refs/heads/main
committer A <a@example.org> 1600000006 +0000
data <<END
Change a link (#11)
END
M 100644 inline src/pkg/code.py
data 1
j
M 120000 inline check/test_new.py
data 1
k

done
""",
    )
    topic = history._git(client.git, "rev-parse", "topic").decode().strip()
    api = {}
    for c in client.discover():
        endpoint = f"repos/{REPO}/pulls/{c.number}"
        api[endpoint] = {
            "number": c.number,
            "merged": True,
            "title": "Reviewed title",
            "body": "private text",
            "merged_at": "2021-01-01T00:00:00Z",
            "changed_files": 2,
            "merge_commit_sha": c.fixed_sha,
            "head": {"sha": topic},
            "base": {"repo": {"full_name": REPO, "private": False, "license": {"spdx_id": "MIT"}}},
        }
        api[endpoint + "/files?per_page=100"] = [
            {"filename": "src/pkg/code.py", "status": "modified", "additions": 1, "deletions": 1},
            {
                "filename": "check/test_new.py",
                "status": "added" if c.number == 7 else "modified",
                "additions": 1,
                "deletions": int(c.number != 7),
            },
        ]
    monkeypatch.setattr(miner, "_api", api.__getitem__)
    return client, api


def test_bare_history_and_offline_replay(project):
    client, api = project
    candidates = client.discover()
    assert [c.number for c in candidates] == [9, 7]
    assert client.discover(1) == candidates[:1]
    merge, squash = candidates
    assert merge.base_sha == squash.fixed_sha
    assert (merge.title, squash.title) == ("New fix", "Old fix")
    assert merge.sources == ("src/pkg/code.py",)
    assert merge.tests == ("check/test_new.py",)
    for c in (merge, squash):
        result = client.fetch(c)
        assert result.license == "MIT" and result.title == "Reviewed title"
        assert result.merged_at == "2021-01-01T00:00:00Z"
        assert result.url == f"https://github.com/{REPO}/pull/{c.number}"
        assert (result.fixed / "pkg/code.py").read_bytes() == (b"f" if c == merge else b"d")
        assert (result.base / "tests/test_old.py").read_bytes() == b"b"
        assert not (result.fixed / "tests/setup.sh").exists()
        assert "private text" not in (result.base.parent / "record.json").read_text()
    api.clear()
    assert client.fetch(squash) == result
    with pytest.raises(MiningError, match="revisions"):
        client.fetch(replace(squash, base_sha="0" * 40))
    (result.base / "pkg/code.py").write_bytes(b"x")
    with pytest.raises(MiningError, match="changed"):
        client.fetch(squash)


@pytest.mark.parametrize(
    "bad", ["partial", "private", "sensitive", "unmerged", "sha", "head", "parent"]
)
def test_mismatch_leaves_no_snapshot(project, bad):
    client, api = project
    merge, squash = client.discover()
    c = squash if bad == "partial" else merge
    endpoint = f"repos/{REPO}/pulls/{c.number}"
    pr = api[endpoint]
    if bad == "partial":
        api[endpoint + "/files?per_page=100"][0]["additions"] += 1
    elif bad == "private":
        pr["base"]["repo"]["private"] = True
    elif bad == "sensitive":
        pr["body"] = "security"
    elif bad == "unmerged":
        pr["merged"] = False
    elif bad == "sha":
        pr["merge_commit_sha"] = "0" * 40
    elif bad == "head":
        pr["head"]["sha"] = "0" * 40
    else:
        c = replace(c, base_sha="0" * 40)
    with pytest.raises(SkipPR):
        client.fetch(c)
    assert not list(client.cache.iterdir())


def test_symlink_size_limits_and_input(project, monkeypatch):
    client, _ = project
    _, squash = client.discover()
    link_sha = history._git(client.git, "rev-parse", "HEAD").decode().strip()
    with pytest.raises(SkipPR, match="Unsafe"):
        client._snapshot(link_sha, client.cache / "link")
    monkeypatch.setattr(miner, "_MAX_DOWNLOAD", 1)
    with pytest.raises(SkipPR, match="size limit"):
        client.fetch(squash)
    with pytest.raises(ValueError):
        client.fetch(replace(squash, fixed_sha="--all"))
    with pytest.raises(ValueError):
        History(client.cache, REPO, "pkg", tests_dir="../escape")
    assert not list(client.cache.iterdir())


def test_sync_limits_and_remote(tmp_path, monkeypatch):
    client = History(tmp_path, REPO, "git")
    assert client.git not in client.cache.parents
    project = {"private": True, "full_name": REPO, "size": 10**9}
    monkeypatch.setattr(miner, "_api", lambda _: project)
    with pytest.raises(SkipPR, match="public"):
        client.sync()
    project["private"] = False
    with pytest.raises(SkipPR, match="size"):
        client.sync()
    project["size"] = 20
    commands = []

    def capture(path, *args):
        commands.append(args)
        return b"true"

    monkeypatch.setattr(history, "_git", capture)
    client.sync()
    fetch = next(cmd for cmd in commands if cmd[0] == "fetch")
    assert f"https://github.com/{REPO}.git" in fetch
    assert "--no-recurse-submodules" in fetch and "--no-tags" in fetch
    assert any(arg.startswith("--depth=") for arg in fetch)
