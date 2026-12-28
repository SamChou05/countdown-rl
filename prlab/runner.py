"""Run reviewed, source-only unittest snapshots in a fresh local Docker container.

The snapshot and the reporter share a Python interpreter. This is for curated
projects, not for verifying the honesty of arbitrary submissions.
"""

import base64
import json
import os
import re
import selectors
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path

# Official python:3.12-slim. Pull separately, never as part of grading.
IMAGE = "python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"
_MAX_BYTES = 1024 * 1024  # Combined output, including the machine-readable report.
_MAX_REPORT = 8 * _MAX_BYTES  # Decoded node IDs for large parametrized pytest suites.
_DIAGNOSTICS = 8192

# Load the reporter before adding the snapshot to sys.path. Merge the output
# streams here so Docker cannot interleave a traceback with the final JSON line.
_HARNESS = r"""
import json, os, sys, unittest
os.dup2(1, 2)
sys.path[:0] = ["/suite", "/suite/src"]

class TrackedResult(unittest.TextTestResult):
    ids = []

    def startTest(self, test):
        self.ids.append(test.id())
        super().startTest(test)

def included(suite, exclude):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from included(test, exclude)
        elif test.id() not in exclude:
            yield test

def failure_id(test):
    # A method may fail in several subtests, but startTest sees only the parent.
    parent = getattr(test, "test_case", None)
    return parent.id() if isinstance(parent, unittest.TestCase) else test.id()

pattern, paths = json.loads(sys.argv[1])
exclude = set(sys.argv[2:])
if paths:
    modules = [path[:-3].replace("/", ".") for path in paths]
    if os.path.isfile("tests/__init__.py"):
        # Discovery normally gives these tests IDs relative to tests/.
        exclude |= {"tests." + name for name in exclude}
    else:
        sys.path.insert(0, "/suite/tests")
        modules = [name.removeprefix("tests.") for name in modules]
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    if unittest.defaultTestLoader.errors:
        print(*unittest.defaultTestLoader.errors, sep="\n")
        sys.exit(2)
else:
    suite = unittest.defaultTestLoader.discover("tests", pattern=pattern)
if exclude:
    suite = unittest.TestSuite(included(suite, exclude))
result = unittest.TextTestRunner(verbosity=0, resultclass=TrackedResult).run(suite)
failed = [failure_id(test) for test, _ in result.failures + result.errors]
failed.extend(test.id() for test in result.unexpectedSuccesses)
skipped = [test.id() for test, _ in result.skipped]
print("\nPRLAB_RESULT=" + json.dumps([result.ids, list(dict.fromkeys(failed)), skipped]))
sys.exit(0 if result.wasSuccessful() else 1)
"""


@dataclass(frozen=True)
class Result:
    status: str
    ids: tuple[str, ...] = ()
    failures: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    output: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    @property
    def count(self) -> int:
        return len(self.ids)

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "passed": self.passed,
            "count": self.count,
            "ids": list(self.ids),
            "failures": list(self.failures),
            "skipped": list(self.skipped),
            "output": self.output,
        }


def _stage(root: Path, dest: Path) -> None:
    """Copy only regular .py files. Make the copy readable by the container UID."""
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError("Expected a snapshot directory without symlinks")
    dest.mkdir()
    dest.chmod(0o755)
    for src in root.iterdir():
        target = dest / src.name
        info = src.lstat()
        if src.name.startswith("."):
            raise ValueError(f"Hidden snapshot entry: {src.name}")
        if stat.S_ISDIR(info.st_mode):
            _stage(src, target)
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and src.suffix == ".py":
            shutil.copyfile(src, target)
            target.chmod(0o644)
        else:
            raise ValueError(f"Expected a regular Python source file: {src.name}")


def _command(
    name: str,
    dest: Path,
    selection: str,
    exclude: tuple[str, ...],
    *,
    image: str = IMAGE,
    harness: str = _HARNESS,
) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        f"--name={name}",
        "--pull=never",
        "--network=none",
        "--ipc=none",
        "--log-driver=none",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--cpus=1",
        "--memory=512m",
        "--memory-swap=512m",
        "--pids-limit=64",
        "--ulimit=nofile=256:256",
        "--ulimit=core=0",
        "--read-only",
        "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777",
        f"--mount=type=bind,src={dest},dst=/suite,readonly,bind-recursive=disabled",
        "--workdir=/suite",
        image,
        # Clear even proxy variables Docker might inject from the client config.
        "/usr/bin/env",
        "-i",
        "HOME=/tmp",
        "LANG=C.UTF-8",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "/usr/local/bin/python",
        "-IBSu",
        "-c",
        harness,
        selection,
        *exclude,
    ]


def _diagnostics(data: bytes) -> str:
    prefix = "[truncated]\n" if len(data) > _DIAGNOSTICS else ""
    return prefix + data[-_DIAGNOSTICS:].decode(errors="replace").strip()


def _parse(code: int, data: bytes) -> Result:
    logs, marker, report = data.rpartition(b"\nPRLAB_RESULT=")
    try:
        if not marker:
            raise ValueError
        if report.startswith(b"zlib:"):
            compressed = base64.b64decode(report[5:].rstrip(), validate=True)
            decoder = zlib.decompressobj()
            report = decoder.decompress(compressed, _MAX_REPORT)
            if not decoder.eof or decoder.unused_data:
                raise ValueError
        groups = json.loads(report)
        if (
            not isinstance(groups, list)
            or len(groups) != 3
            or not all(
                isinstance(group, list) and all(isinstance(t, str) and t for t in group)
                for group in groups
            )
        ):
            raise ValueError
        ids, failures, skipped = map(tuple, groups)
        if code != int(bool(failures)):
            raise ValueError
    except (ValueError, RecursionError, zlib.error):
        detail = _diagnostics(logs if marker else data)
        return Result("error", output=f"Invalid or missing report (exit {code})\n{detail}")
    output = _diagnostics(logs)
    if not failures and set(ids).issubset(skipped):
        return Result("error", ids, failures, skipped, f"No runnable tests\n{output}")
    return Result("fail" if failures else "pass", ids, failures, skipped, output)


def _execute(
    dest: Path,
    selection: str,
    timeout: int,
    exclude: tuple[str, ...],
    *,
    image: str = IMAGE,
    harness: str = _HARNESS,
) -> Result:
    name = f"prlab-{uuid.uuid4().hex}"
    deadline = time.monotonic() + timeout
    data = bytearray()
    with (
        subprocess.Popen(
            _command(name, dest, selection, exclude, image=image, harness=harness),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process,
        selectors.DefaultSelector() as events,
    ):
        try:
            events.register(process.stdout, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not events.select(remaining):
                    raise subprocess.TimeoutExpired("docker run", timeout)
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > _MAX_BYTES:
                    return Result("error", output=f"Output limit exceeded\n{_diagnostics(data)}")
            return _parse(process.wait(timeout=deadline - time.monotonic()), bytes(data))
        except subprocess.TimeoutExpired:
            return Result("timeout", output=f"Timed out after {timeout}s\n{_diagnostics(data)}")
        finally:
            # Killing the Docker client alone can leave its container running.
            if process.returncode is None:
                process.kill()
                subprocess.run(
                    ["docker", "rm", "--force", name],
                    check=False,  # --rm may already have removed the container.
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )


def _run_snapshot(
    root: Path,
    *,
    timeout: int,
    pattern: str,
    exclude: tuple[str, ...],
    paths: tuple[str, ...],
    image: str,
    harness: str,
) -> Result:
    """Stage a Python-only snapshot for one of the fixed test profiles."""
    if type(timeout) is not int or timeout < 1:
        raise ValueError("timeout must be a positive integer")
    try:
        with tempfile.TemporaryDirectory(prefix="prlab-") as directory:
            dest = Path(directory).resolve() / "suite"
            _stage(root, dest)
            if not (dest / "tests").is_dir():
                raise ValueError("Snapshot is missing tests/")
            for name in paths:
                if (
                    not isinstance(name, str)
                    or not re.fullmatch(r"tests/(?:[a-zA-Z_]\w*/)*[a-zA-Z_]\w*\.py", name, re.ASCII)
                    or not (dest / name).is_file()
                ):
                    raise ValueError(f"Expected an exact Python file under tests/: {name!r}")
            if len(set(paths)) != len(paths):
                raise ValueError("Duplicate test paths")
            selection = json.dumps([pattern, paths])
            return _execute(dest, selection, timeout, exclude, image=image, harness=harness)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return Result("error", output=str(exc))


def run_suite(
    root: Path,
    *,
    timeout: int = 60,
    pattern: str = "test*.py",
    exclude: tuple[str, ...] = (),
    paths: tuple[str, ...] = (),
) -> Result:
    """Discover tests/ or load selected files, omitting exact test IDs in exclude."""
    if not re.fullmatch(r"[\w*?-]+\.py", pattern):
        raise ValueError("Expected a Python filename pattern")
    return _run_snapshot(
        root,
        timeout=timeout,
        pattern=pattern,
        exclude=exclude,
        paths=paths,
        image=IMAGE,
        harness=_HARNESS,
    )
