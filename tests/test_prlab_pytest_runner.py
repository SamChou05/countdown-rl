import base64
import json
import os
import subprocess
import zlib
from unittest.mock import patch

import pytest

from prlab import pytest_runner, runner

docker = pytest.mark.skipif(
    os.getenv("PRLAB_DOCKER_TESTS") != "1", reason="requires local PRLab Docker images"
)


def test_pytest_profile_reuses_isolation_and_never_falls_back(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_ok.py").touch()
    with patch.object(subprocess, "Popen", side_effect=FileNotFoundError("no docker")) as launch:
        result = pytest_runner.run_suite(
            tmp_path, paths=("tests/test_ok.py",), exclude=("tests/test_ok.py::test_bad",)
        )
    assert result == runner.Result("error", output="no docker")
    launch.assert_called_once()
    command = launch.call_args.args[0]
    assert command[:2] == ["docker", "run"]
    assert {
        "--pull=never",
        "--network=none",
        "--read-only",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "-IBSu",
        pytest_runner.IMAGE,
    } <= set(command)
    assert pytest_runner._HARNESS in command
    assert json.loads(command[-2])[1] == ["tests/test_ok.py"]
    assert command[-1] == "tests/test_ok.py::test_bad"
    assert f"FROM {runner.IMAGE}\n" in pytest_runner._RECIPE.read_text()


@pytest.mark.parametrize("run", [runner.run_suite, pytest_runner.run_suite])
@pytest.mark.parametrize(
    "paths",
    [
        ("tests/../pkg.py",),
        ("/suite/tests/test_ok.py",),
        ("pkg.py",),
        ("tests/test_ok.py::test_bad",),
        ("tests/test_*.py",),
        ("tests/missing.py",),
        ("tests/test_ok.py", "tests/test_ok.py"),
        ("-k",),
    ],
)
def test_selection_requires_existing_distinct_test_files(tmp_path, run, paths):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_ok.py").touch()
    (tmp_path / "pkg.py").touch()
    with patch.object(subprocess, "Popen") as launch:
        assert run(tmp_path, paths=paths).status == "error"
    launch.assert_not_called()


def test_pytest_rejects_non_source_snapshot(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --collect-only\n")
    with patch.object(subprocess, "Popen") as launch:
        assert pytest_runner.run_suite(tmp_path).status == "error"
    launch.assert_not_called()


def test_bounded_compressed_report(monkeypatch):
    header = b"\nPRLAB_RESULT=zlib:"
    ids = [f"tests/test_many.py::test_case[{i}]" for i in range(100)]
    payload = json.dumps([ids, ids[:1], ids[-1:]]).encode()
    compressed = zlib.compress(payload)
    result = runner._parse(1, header + base64.b64encode(compressed))
    assert result == runner.Result("fail", tuple(ids), tuple(ids[:1]), tuple(ids[-1:]))
    for raw in (b"@", base64.b64encode(b"invalid"), base64.b64encode(compressed[:-1])):
        assert runner._parse(1, header + raw).status == "error"
    monkeypatch.setattr(runner, "_MAX_REPORT", len(payload) - 1)
    assert runner._parse(1, header + base64.b64encode(compressed)).status == "error"


@docker
@pytest.mark.parametrize("package", [False, True])
def test_unittest_selects_exact_files_and_supports_test_packages(tmp_path, package):
    tests = tmp_path / "tests"
    tests.mkdir()
    prelude = ""
    if package:
        (tests / "__init__.py").write_text("VALUE = 3\n")
        prelude = "from . import VALUE\nassert VALUE == 3\n"
    (tests / "test_bad.py").write_text("import missing_dependency\n")
    (tests / "test_ok.py").write_text(
        prelude
        + """
import unittest
class Case(unittest.TestCase):
    def test_ok(self):
        pass
    def test_omit(self):
        self.fail()
"""
    )
    result = runner.run_suite(
        tmp_path, paths=("tests/test_ok.py",), exclude=("test_ok.Case.test_omit",)
    )
    assert result.passed, result.output
    prefix = "tests." if package else ""
    assert result.ids == (prefix + "test_ok.Case.test_ok",)
    assert runner.run_suite(tmp_path, paths=("tests/test_bad.py",)).status == "error"


@docker
def test_pytest_nodeids_skips_selection_and_snapshot_imports(tmp_path, monkeypatch):
    monkeypatch.setenv("PRLAB_HOST_ONLY", "secret")
    package = tmp_path / "src" / "packaging"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 7\n")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "conftest.py").write_text(
        "import pytest\n@pytest.fixture\ndef number():\n    return 7\n"
    )
    (tests / "test_sample.py").write_text(
        """
import os, pytest, packaging
from pathlib import Path

@pytest.mark.parametrize("n", [7, 8])
def test_number(n, number, mocker):
    assert packaging.VALUE == n == number

@pytest.mark.asyncio
async def test_isolated():
    assert os.getuid() == 65534
    assert "PRLAB_HOST_ONLY" not in os.environ
    assert os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    assert len(Path("/proc/net/route").read_text().splitlines()) == 1
    for path in ("/", "/suite"):
        assert os.statvfs(path).f_flag & os.ST_RDONLY
    Path("/tmp/check").write_text("ok")

@pytest.mark.skip(reason="intentional")
def test_skipped():
    pass

@pytest.mark.xfail(reason="known")
def test_expected_failure():
    assert False
"""
    )
    prefix = "tests/test_sample.py::"
    ids = tuple(
        prefix + name
        for name in (
            "test_number[7]",
            "test_number[8]",
            "test_isolated",
            "test_skipped",
            "test_expected_failure",
        )
    )
    result = pytest_runner.run_suite(tmp_path)
    assert result.status == "fail", result.output
    assert result.ids == ids
    assert result.failures == (ids[1],)
    assert set(result.skipped) == set(ids[-2:])
    (tests / "test_broken.py").write_text("import missing_package\n")
    subset = pytest_runner.run_suite(tmp_path, paths=("tests/test_sample.py",), exclude=(ids[1],))
    assert subset.passed, subset.output
    assert subset.ids == ids[:1] + ids[2:]
    assert subset.skipped == result.skipped
    assert pytest_runner.run_suite(tmp_path).status == "error"


@docker
@pytest.mark.parametrize(
    "test",
    [
        "",
        "import pytest\ndef test_skip(): pytest.skip()",
        "def test_setup(missing_fixture): pass",
        "def test_import(): import missing_package",
        "def test_missing_data(): open('missing.dat')",
        (
            "import pytest\n@pytest.fixture\ndef fail():\n    yield\n    assert False\n"
            "def test_teardown(fail): assert False"
        ),
    ],
)
def test_pytest_never_counts_runner_or_fixture_errors_as_failures(tmp_path, test):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_errors.py").write_text(test + "\n")
    result = pytest_runner.run_suite(tmp_path)
    assert result.status == "error", result.output
    assert result.failures == ()
