import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from countdown.evidence import write_evidence
from countdown.puzzles import make_splits
from countdown.report import ARMS, SPLITS


def save(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def draws(puzzle):
    # Subtracting all larger operands guarantees a wrong (negative) answer.
    return {
        "numbers": puzzle.numbers,
        "target": puzzle.target,
        "responses": [puzzle.solution, "-".join(map(str, sorted(puzzle.numbers))), "0", "private"],
        "grades": ["correct", "wrong", "numbers", "format"],
        "truncated": 1,
    }


def run_dir(path, seed):
    path.mkdir()
    cfg = {
        "seed": seed,
        "data_seed": 42,
        "train_size": 3,
        "shots": 1,
        "val_size": 1,
        "test_size": 1,
        "hard_size": 1,
        "eval_k": 4,
        "sft_steps": 1,
        "batch_size": 2,
        "grpo_steps": 2,
        "group_size": 4,
        "inner_steps": 3,
    }
    (path / "config.json").write_text(json.dumps(cfg))
    puzzles = make_splits(42, 3, 1, 1, 1)
    evaluations = [
        {"arm": arm, "split": split, "id": 0, **draws(puzzles[split][0])}
        for arm in ARMS
        for split in SPLITS
    ]
    save(path / "eval.jsonl", reversed(evaluations))
    training = [{"arm": "sft", "step": 1, "seconds": 2, "ids": [0, 1], "skipped": False}]
    for arm in ("grpo", "sft_grpo"):
        for step, mixed in [(1, True), (2, False)]:
            puzzle = puzzles["train"][step]  # The first puzzle is reserved for prompting.
            row = {
                "arm": arm,
                "step": step,
                "seconds": 0.25,
                "ids": [step - 1],
                "mixed": mixed,
                "skipped": not mixed,
                "reward": 0.25,
                **draws(puzzle),
            }
            if not mixed:
                row.update(responses=[puzzle.solution] * 4, grades=["correct"] * 4, reward=1.0)
            training.append(row)
    save(path / "train.jsonl", training)
    return path


def test_verified_counts_updates_and_no_raw_data(tmp_path):
    a = run_dir(tmp_path / "a", 7)
    b = run_dir(tmp_path / "b", 17)
    scores, training = write_evidence([b, a], tmp_path / "out", training=True)
    rows = list(csv.DictReader(scores.read_text().splitlines()))
    assert len(rows) == 24
    assert rows[0] == {
        "seed": "7",
        "arm": "base",
        "split": "val",
        "id": "0",
        "numbers": "[6,14,1]",
        "target": "70",
        "draws": "4",
        "correct": "1",
        "valid": "2",
        "format_errors": "1",
        "number_errors": "1",
        "first_correct": "1",
        "truncated": "1",
    }
    stats = list(csv.DictReader(training.read_text().splitlines()))
    assert len(stats) == 6
    assert stats[0]["updates"] == "1" and stats[0]["draws"] == ""
    assert stats[1] == {
        "seed": "7",
        "arm": "grpo",
        "steps": "2",
        "updates": "3",
        "mixed": "1",
        "skipped": "1",
        "seconds": "0.5",
        "draws": "8",
        "correct": "5",
        "valid": "6",
        "format_errors": "1",
        "number_errors": "1",
        "truncated": "2",
    }
    repeat = write_evidence([a, b], tmp_path / "repeat", training=True)
    for original, other in zip((scores, training), repeat, strict=True):
        assert original.read_bytes() == other.read_bytes()
        assert "private" not in original.read_text()
    with pytest.raises(ValueError, match="Duplicate training seed"):
        write_evidence([a, a], tmp_path / "bad")


@pytest.mark.parametrize(
    "log, defect, message",
    [
        ("eval", "grades", "grades disagree"),
        ("eval", "target", "generated puzzle"),
        ("eval", "id", "invalid puzzle ID"),
        ("eval", "truncated", "truncation"),
        ("train", "grades", "grades disagree"),
        ("train", "reward", "inconsistent"),
        ("train", "missing", "consecutive"),
    ],
)
def test_reject_corrupt_log_before_writing_either_file(tmp_path, log, defect, message):
    run = run_dir(tmp_path / "seed", 7)
    path = run / f"{log}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if defect == "grades":
        rows[1]["grades"][1] = "numbers"
    elif defect in ("target", "id"):
        # All arms agree, but the logs disagree with the generated split.
        for row in rows:
            row[defect] = -1
    elif defect == "missing":
        rows.pop()
    else:
        rows[1][defect] = 8
    save(path, rows)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=message):
        write_evidence([run], out, training=True)
    assert not out.exists()


def test_cli_allows_evaluation_only_archive(tmp_path):
    run = run_dir(tmp_path / "seed", 7)
    (run / "train.jsonl").unlink()
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, "-m", "countdown.evidence", "--out", str(out), str(run)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    assert list(out.iterdir()) == [out / "puzzles.csv"]
    with pytest.raises(ValueError, match="train.jsonl"):
        write_evidence([run], out, training=True)
