import json
import subprocess
import sys
from pathlib import Path

import pytest

from countdown.report import wilson, write_report


def puzzle(index, grades, **fields):
    return {
        "arm": "base",
        "split": "test",
        "id": index,
        "numbers": [2, 3, 7],
        "target": 23,
        "responses": ["7*3+2"] * len(grades),
        "grades": grades,
        **fields,
    }


def save(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_wilson_edges():
    assert wilson(0, 10) == pytest.approx((0, 0.2775), abs=1e-4)
    assert wilson(10, 10) == pytest.approx((0.7225, 1), abs=1e-4)


def test_first_try_pass_at_k_and_conditional_rates(tmp_path):
    save(
        tmp_path / "eval.jsonl",
        puzzle(0, ["correct", "wrong"]),
        puzzle(1, ["numbers", "correct"]),
        puzzle(2, ["wrong", "format"]),
        puzzle(3, ["numbers", "format"], split="hard"),
    )
    report = write_report(tmp_path).read_text()
    assert "Pass@2" in report
    assert "1/3 (33.3%) | 6.1%–79.2% | 2/3 (66.7%) | 4/6 (66.7%) | 2/4 (50.0%)" in report
    assert "### Hard" in report
    assert "0/2 (0.0%) | — |" in report
    assert "No complete training records" in report


def test_mixed_sample_sizes_and_shared_example(tmp_path):
    save(
        tmp_path / "eval.jsonl",
        puzzle(1, ["wrong"]),
        puzzle(2, ["correct"]),
        puzzle(2, ["format"], arm="sft", responses=["a\n\n# bad title"]),
        puzzle(3, ["correct", "correct"], arm="grpo"),
    )
    report = write_report(tmp_path).read_text()
    assert "Pass@1" in report and "Pass@2" in report
    assert "Partial comparison" in report
    assert "First draws on puzzle 2" in report
    assert "a # bad title" in report and "\n# bad title" not in report


def test_restarted_and_in_progress_logs(tmp_path):
    path = tmp_path / "eval.jsonl"
    save(
        path,
        puzzle(0, ["wrong"]),
        puzzle(0, ["correct"]),
        puzzle(0, []),
        puzzle(1, ["correct"], responses=[]),
    )
    with path.open("ab") as stream:
        stream.write(b'{"target":')
    report = write_report(tmp_path).read_text()
    assert "Skipped 3" in report and "Found 1 repeats" in report
    assert "| Base | 1/1 (100.0%)" in report


def test_training_counts_skips_but_excludes_them_from_loss(tmp_path):
    steps = [
        {"arm": "grpo", "step": i, "seconds": 2, "reward": 0.25, "mixed": True, "loss": i}
        for i in range(1, 5)
    ]
    steps[0].update(skipped=True, loss=None, reward=0, mixed=False)
    save(
        tmp_path / "train.jsonl",
        {"arm": "sft", "step": 1, "seconds": 1.5, "loss": 0.4, "reward": None, "mixed": None},
        *reversed(steps),
    )
    report = write_report(tmp_path).read_text()
    assert "No complete evaluation records" in report
    assert "| SFT | 1 | 0 | 1.5 | 1–1 | 0.4000 | — | — |" in report
    assert "| GRPO | 4 | 1 | 8.0 | 1–2 | 2.0000 | 12.5% | 50.0% |" in report
    assert "| 3–4 | 3.5000 | 25.0% | 100.0% |" in report


def test_empty_run_cli(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "countdown.report", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    )
    assert Path(result.stdout.strip()) == tmp_path / "report.md"
    assert "No complete evaluation records" in (tmp_path / "report.md").read_text()
