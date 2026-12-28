"""Run reviewed pytest snapshots in the same disposable sandbox as unittest.

Build the image once using the instructions in configs/prlab-pytest.Dockerfile.
As with the unittest profile, the reporter and snapshot share an interpreter.
"""

import hashlib
from pathlib import Path

from . import runner

_RECIPE = Path(__file__).resolve().parents[1] / "configs" / "prlab-pytest.Dockerfile"
IMAGE = "prlab-pytest:" + hashlib.sha256(_RECIPE.read_bytes()).hexdigest()

_HARNESS = r"""
import base64, json, os, site, sys, zlib
from pathlib import Path

os.dup2(1, 2)
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
os.environ["HYPOTHESIS_STORAGE_DIRECTORY"] = "/tmp/hypothesis"
# Python runs with -S. Expose only the image's packages, without running .pth files.
sys.path.extend(site.getsitepackages())
import pytest

_, paths = json.loads(sys.argv[1])
exclude = set(sys.argv[2:])

class Reporter:
    def __init__(self):
        self.ids = []
        self.completed = set()
        self.skipped = set()
        self.failures = set()
        self.errors = []

    @pytest.hookimpl(tryfirst=True)
    def pytest_load_initial_conftests(self):
        # Load the reporter and fixed plugins first. A project under test may
        # itself be a pytest dependency (e.g. packaging). Drop the installed
        # copy from the import cache before importing anything from the suite.
        roots = [Path("/suite/src"), Path("/suite")]
        packages = {p.name for root in roots if root.is_dir() for p in root.iterdir()
                    if p.is_dir() and p.name not in ("src", "tests")}
        for name in list(sys.modules):
            if name.partition(".")[0] in packages:
                del sys.modules[name]
        sys.path[:0] = [str(root) for root in roots]

    def pytest_collection_modifyitems(self, config, items):
        removed = [item for item in items if item.nodeid in exclude]
        if removed:
            items[:] = [item for item in items if item.nodeid not in exclude]
            config.hook.pytest_deselected(items=removed)

    def pytest_collection_finish(self, session):
        self.ids = [item.nodeid for item in session.items]

    def pytest_collectreport(self, report):
        if report.failed:
            self.errors.append(report.nodeid)
        elif report.skipped:
            self.skipped.add(report.nodeid)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_makereport(self, item, call):
        report = yield
        if report.when == "call" or report.skipped:
            self.completed.add(item.nodeid)
        if report.skipped:
            self.skipped.add(item.nodeid)
        elif report.failed:
            # Broken fixtures and missing dependencies/data are not regressions.
            missing = call.excinfo and call.excinfo.errisinstance((ImportError, FileNotFoundError))
            if report.when != "call" or missing:
                self.errors.append(item.nodeid)
            else:
                self.failures.add(item.nodeid)
        return report

report = Reporter()
code = pytest.main([
    "-q", "--tb=short", "--disable-warnings", "-c", "/dev/null", "--rootdir=/suite",
    "--confcutdir=/suite/tests", "-p", "no:cacheprovider",
    "-p", "pytest_mock.plugin", "-p", "pytest_asyncio.plugin",
    "-p", "_hypothesis_pytestplugin", "--hypothesis-seed=0",
    *(paths or ["tests"]),
], plugins=[report])
if (code not in (0, 1) or report.errors or len(report.ids) != len(report.completed)
        or set(report.ids) != report.completed or report.failures & report.skipped):
    print("pytest error or incomplete run", code, report.errors[:3])
    sys.exit(2)
groups = [report.ids, sorted(report.failures), sorted(report.skipped)]
compressed = zlib.compress(json.dumps(groups).encode())
print("\nPRLAB_RESULT=zlib:" + base64.b64encode(compressed).decode())
sys.exit(code)
"""


def run_suite(
    root: Path,
    *,
    timeout: int = 60,
    exclude: tuple[str, ...] = (),
    paths: tuple[str, ...] = (),
) -> runner.Result:
    """Run tests/ or exact test files, excluding exact pytest node IDs."""
    return runner._run_snapshot(
        root,
        timeout=timeout,
        pattern="",
        exclude=exclude,
        paths=paths,
        image=IMAGE,
        harness=_HARNESS,
    )
