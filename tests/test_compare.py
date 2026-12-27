import json
import subprocess
import sys
from pathlib import Path

import pytest

from countdown.compare import compare


def make_run(path: Path, seed: int, full=False, **settings) -> Path:
    path.mkdir()
    config = {
        "seed": seed,
        "data_seed": 42,
        "val_size": 2,
        "test_size": int(full),
        "hard_size": int(full),
        "eval_k": 2,
    }
    config.update(settings)
    (path / "config.json").write_text(json.dumps(config))
    # Counts of correct draws on each puzzle. The paired SFT gain reverses
    # between seeds, leaving a constant +25 pp accuracy gain on each puzzle.
    counts = {
        "base": [0, 0] if seed == 1 else [2, 1],
        "sft": [0, 2] if seed == 1 else [2, 0],
        "grpo": [2, 0] if seed == 1 else [2, 1],
        "sft_grpo": [1, 2] if seed == 1 else [2, 1],
    }
    rows = []
    for arm, hits in counts.items():
        for split in ("val", "test", "hard"):
            for index in range(2 if split == "val" else int(full)):
                n = hits[index]
                rows.append(
                    {
                        "arm": arm,
                        "split": split,
                        "id": index,
                        "numbers": [2, 3, 7 + index],
                        "target": 23 + 3 * index,
                        "responses": ["x"] * 2,
                        "grades": ["wrong"] * (2 - n) + ["correct"] * n,
                    }
                )
    if seed == 2:
        rows.reverse()
    save(path, rows)
    return path


def save(path: Path, rows):
    (path / "eval.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_averages_and_pairing_over_puzzles(tmp_path):
    a = make_run(tmp_path / "a", 1)
    b = make_run(tmp_path / "b", 2)
    report = compare([a, b])
    assert report == compare([b, a])
    assert "Validation (2 puzzles)" in report
    assert "## Test" not in report and "## Hard" not in report
    assert "Seed 1 accuracy | Seed 2 accuracy" in report
    assert "| Base | 37.5% | 50.0% | 0.0% | 75.0% |" in report
    assert "| GRPO | 62.5% | 75.0% | 50.0% | 75.0% |" in report
    assert "| SFT → GRPO vs SFT | +25.0 [+25.0, +25.0] | +50.0 [+50.0, +50.0] |" in report
    assert "| GRPO vs Base | +25.0 [+0.0, +50.0] | +25.0 [+0.0, +50.0] |" in report
    assert "conditional on these training seeds" in report


def test_single_run_cli(tmp_path):
    path = make_run(tmp_path / "a", 1, full=True)
    result = subprocess.run(
        [sys.executable, "-m", "countdown.compare", str(path)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        text=True,
        capture_output=True,
    )
    assert result.stdout == compare([path])
    assert "## Test" in result.stdout and "## Hard" in result.stdout


def test_requires_matching_design_unique_seeds_and_complete_splits(tmp_path):
    a = make_run(tmp_path / "a", 1)
    with pytest.raises(ValueError, match="Duplicate training seed"):
        compare([a, a])
    for i, changes in enumerate([{"data_seed": 99}, {"lr": 0.01}]):
        b = make_run(tmp_path / str(i), 2, **changes)
        with pytest.raises(ValueError, match="configuration"):
            compare([a, b])
    with pytest.raises(ValueError, match="Expected 3 val"):
        compare([make_run(tmp_path / "c", 1, val_size=3)])
    d = make_run(tmp_path / "d", 2)
    for path in (a, d):
        (path / "model.json").write_text(json.dumps({"revision": path.name}))
    with pytest.raises(ValueError, match="configuration"):
        compare([a, d])


@pytest.mark.parametrize("error", ["missing", "duplicate", "k", "numbers", "target", "invalid"])
def test_bad_records(tmp_path, error):
    path = make_run(tmp_path / "a", 1)
    rows = [json.loads(line) for line in (path / "eval.jsonl").read_text().splitlines()]
    if error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows.append(rows[0])
    elif error == "k":
        rows[0].update(responses=["x"], grades=["correct"])
    elif error == "numbers":
        rows[0]["numbers"].reverse()
    elif error == "target":
        rows[0]["target"] += 1
    elif error == "invalid":
        rows.append({})
    save(path, rows)
    with pytest.raises(ValueError):
        compare([path])
