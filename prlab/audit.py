"""Independent boundary check for a false positive found in the pilot."""

import json
import tempfile
from pathlib import Path
from statistics import fmean

from .edits import menu
from .miner import Miner
from .patches import apply_patch
from .pilot import PACKAGE, REPO, cached_grade
from .tasks import _suite, source, verified, write_json

CHECK = """import unittest
from more_itertools import random_product


class Boundary(unittest.TestCase):
    def test_zero_repeat(self):
        self.assertEqual(random_product([1, 2], repeat=0), ())
"""


def _boundary(files):
    with tempfile.TemporaryDirectory() as d:
        tests = Path(d)
        (tests / "test_boundary.py").write_text(CHECK)
        result = _suite(files, tests, ())
        if (
            result.status not in ("pass", "fail")
            or result.skipped
            or result.ids != ("test_boundary.Boundary.test_zero_repeat",)
        ):
            raise RuntimeError("boundary check could not run")
        return result.passed


def audit(root: Path, run: Path) -> dict:
    """Apply only after training. Never rewrite the original test outcomes."""
    task = root / "tasks" / REPO / "1359"
    meta = verified(task)
    pr = Miner(root / "cache").fetch(1359)
    if (meta["base_sha"], meta["fixed_sha"]) != (pr.base_sha, pr.fixed_sha):
        raise ValueError("audit snapshots differ")
    base = source(task / "public", PACKAGE)
    if not _boundary(base) or not _boundary(source(pr.fixed, PACKAGE)):
        raise RuntimeError("boundary check must pass on both upstream versions")

    rows = []
    for patch in menu(task / "public", 1359).patches:
        upstream = cached_grade(root, task, patch, execute=False)["passed"]
        zero = _boundary(apply_patch(base, patch))
        rows.append({"upstream": upstream, "accepts_zero": zero, "combined": upstream and zero})
    metrics = json.loads((run / "metrics.json").read_text())
    report = {"pr": 1359, "actions": rows}
    for stage in ("before", "after"):
        predictions = metrics[stage]["heldout"]["predictions"]
        (prediction,) = (p for p in predictions if p["key"] == "1359")
        chosen = rows[prediction["choice"]]
        if prediction["greedy"] != chosen["upstream"]:
            raise ValueError("stored prediction is inconsistent with the pilot")
        report[stage] = {
            "choice": chr(65 + prediction["choice"]),
            "upstream": fmean(p["greedy"] for p in predictions),
            "combined": fmean(
                chosen["combined"] if p["key"] == "1359" else p["greedy"] for p in predictions
            ),
        }
    write_json(run / "audit.json", report)
    return report
