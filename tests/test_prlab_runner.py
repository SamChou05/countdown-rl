import json
import os
import subprocess
from unittest.mock import patch

import pytest

from prlab import runner


def test_report_preserves_test_ids_and_limits_diagnostics():
    ids = ["test_a.C.test_ok", "test_a.C.test_fail", "test_a.C.test_skip"]
    report = json.dumps([ids, [ids[1]], [ids[2]]]).encode()
    logs = b"x" * 10000 + b"\nAssertionError"
    result = runner._parse(1, logs + b"\nPRLAB_RESULT=" + report)
    assert (result.status, result.passed, result.count) == ("fail", False, 3)
    assert result.ids == tuple(ids)
    assert result.failures == (ids[1],)
    assert result.skipped == (ids[2],)
    assert len(result.output) < len(logs)
    assert result.output.endswith("AssertionError")
    assert json.loads(json.dumps(result.as_dict()))["ids"] == ids


@pytest.mark.parametrize(
    ("code", "report"),
    [
        (0, b""),
        (0, b"null"),
        (0, b'[["a"], "b", []]'),
        (0, b"[[null], [], []]"),
        (0, b"[[], [], []]"),
        (0, b'[["a"], [], ["a"]]'),
        (0, b'[["a"], ["a"], []]'),
        (137, b'[["a"], [], []]'),
    ],
)
def test_invalid_inconsistent_or_empty_report_is_an_error(code, report):
    result = runner._parse(code, b"\nPRLAB_RESULT=" + report)
    assert result.status == "error"
    assert not result.passed


@pytest.mark.parametrize("entry", ["link", "directory-link", "hard-link", "fifo", ".env", "data"])
def test_snapshot_rejects_unsafe_entries_before_docker(tmp_path, entry):
    root = tmp_path / "snapshot"
    tests = root / "tests"
    tests.mkdir(parents=True)
    secret = tmp_path / "secret.py"
    secret.touch()
    file = tests / "test_bad.py"
    if entry == "link":
        file.symlink_to(secret)
    elif entry == "directory-link":
        (root / "pkg").symlink_to(tmp_path, target_is_directory=True)
    elif entry == "hard-link":
        file.hardlink_to(secret)
    elif entry == "fifo":
        os.mkfifo(file)
    else:
        (tests / entry).touch()
    with patch.object(subprocess, "Popen") as launch:
        assert runner.run_suite(root).status == "error"
        launch.assert_not_called()


def test_docker_unavailable_has_no_host_fallback(tmp_path):
    (tmp_path / "tests").mkdir()
    with patch.object(subprocess, "Popen", side_effect=FileNotFoundError("no docker")) as launch:
        result = runner.run_suite(tmp_path)
        launch.assert_called_once()
    assert (result.status, result.output) == ("error", "no docker")


@pytest.mark.parametrize("limit", ["timeout", "output"])
def test_force_cleanup_and_docker_options(tmp_path, limit, monkeypatch):
    (tmp_path / "tests").mkdir()
    with (
        patch.object(subprocess, "Popen") as launch,
        patch.object(subprocess, "run") as cleanup,
        patch.object(runner.selectors, "DefaultSelector") as selector,
    ):
        process = launch.return_value.__enter__.return_value
        process.returncode = None
        selector.return_value.__enter__.return_value.select.return_value = limit == "output"
        monkeypatch.setattr(runner.os, "read", lambda *_: b"x" * 65536)
        result = runner.run_suite(tmp_path, timeout=1)
        process.kill.assert_called_once()

    if limit == "timeout":
        assert result.status == "timeout"
    else:
        assert result.status == "error" and "Output limit" in result.output
    command = launch.call_args.args[0]
    assert command[:2] == ["docker", "run"]
    assert not launch.call_args.kwargs.get("shell")
    assert launch.call_args.kwargs["stdin"] == subprocess.DEVNULL
    name = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--name="))
    assert cleanup.call_args.args[0] == ["docker", "rm", "--force", name]
    assert {
        "--pull=never",
        "--rm",
        "--network=none",
        "--user=65534:65534",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=512m",
        "--memory-swap=512m",
        "--cpus=1",
        "--pids-limit=64",
        "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777",
        runner.IMAGE,
    } <= set(command)
    (mount,) = [arg for arg in command if arg.startswith("--mount=")]
    assert "dst=/suite,readonly" in mount and str(tmp_path) not in mount


@pytest.mark.skipif(os.getenv("PRLAB_DOCKER_TESTS") != "1", reason="requires local pinned image")
def test_docker_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("PRLAB_HOST_ONLY", "not-for-container")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tmp_path / "example.py").write_text("VALUE = 7\n")
    (tests / "test_snapshot.py").write_text(
        """
import os, unittest
from pathlib import Path
import example

class Snapshot(unittest.TestCase):
    def test_isolated(self):
        self.assertEqual(example.VALUE, 7)
        self.assertEqual(os.getuid(), 65534)
        self.assertNotIn("PRLAB_HOST_ONLY", os.environ)
        self.assertEqual(len(Path("/proc/net/route").read_text().splitlines()), 1)
        for path in ("/", "/suite"):
            self.assertTrue(os.statvfs(path).f_flag & os.ST_RDONLY)
        with self.assertRaises(OSError):
            Path("/suite/example.py").write_text("changed")
        Path("/tmp/check").write_text("ok")

    @unittest.skip("intentional")
    def test_skip(self):
        pass
"""
    )
    (tests / "test_missing.py").write_text("import missing_example_module\n")
    (tests / "test_sub.py").write_text(
        """
import unittest

class Cases(unittest.TestCase):
    def test_case(self):
        self.fail("ordinary method named test_case")

    def test_parts(self):
        for i in range(2):
            with self.subTest(i=i):
                if i:
                    raise ValueError("example error")
                self.fail("example failure")
"""
    )
    result = runner.run_suite(tmp_path, pattern="test_snapshot.py")
    assert result.passed, result.output
    assert result.count == 2 and result.skipped == ("test_snapshot.Snapshot.test_skip",)
    result = runner.run_suite(tmp_path)
    assert result.status == "fail", result.output
    assert result.count == 5
    assert sorted(result.failures) == [
        "test_sub.Cases.test_case",
        "test_sub.Cases.test_parts",
        "unittest.loader._FailedTest.test_missing",
    ]
    subset = runner.run_suite(
        tmp_path, exclude=("test_sub.Cases.test_parts", "test_sub.Cases.test_case")
    )
    assert subset.count == 3
    assert subset.failures == ("unittest.loader._FailedTest.test_missing",)
    assert (tmp_path / "example.py").read_text() == "VALUE = 7\n"
