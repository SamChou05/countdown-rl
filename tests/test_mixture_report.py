import json
import subprocess
import sys
from pathlib import Path

import pytest

from countdown.mixture_report import mixture_report


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def attempts(arm, correct, valid):
    for split, index, numbers, target in [
        ("val", 0, [2, 3, 4], 9),
        ("test", 0, [4, 5, 6], 15),
        ("test", 1, [2, 3, 7], 12),
        ("hard", 0, [1, 2, 3, 4], 10),
    ]:
        strings = list(map(str, numbers))
        yield {
            "arm": arm,
            "split": split,
            "id": index,
            "numbers": numbers,
            "target": target,
            "responses": ["+".join(strings)] * correct
            + ["-".join(strings)] * (valid - correct)
            + ["0"] * (4 - valid),
            "grades": ["correct"] * correct
            + ["wrong"] * (valid - correct)
            + ["numbers"] * (4 - valid),
            "truncated": 0,
        }


def fixture(tmp, seed):
    source, folder = tmp / str(seed), tmp / "study" / f"seed-{seed}"
    config = {
        "seed": seed,
        "data_seed": 42,
        "eval_k": 4,
        "train_size": 1500,
        "val_size": 1,
        "test_size": 2,
        "hard_size": 1,
    }
    rows = [
        *attempts("base", 0, 0),
        *attempts("grpo", 1, 3),
        *attempts("sft", 1, 2),
        *attempts("sft_grpo", 2, 3),
    ]
    save(source / "eval.jsonl", rows)
    (source / "config.json").write_text(json.dumps(config))
    for name, hits, valid in [
        ("mixed_sft", 3, 4) if seed == 7 else ("mixed_sft", 1, 2),
        ("mixed_warmup", 0, 4),
        ("mixed_rl", 3, 3),
        ("mixed_both", 4, 4),
    ]:
        arm = "sft" if name == "mixed_sft" else "sft_grpo"
        save(folder / name / "eval.jsonl", reversed(list(attempts(arm, hits, valid))))
    (folder / "study.json").write_text(json.dumps({"config": config, "n_quads": 300}))
    return source, folder


def test_paired_deltas_and_equal_seed_weight(tmp_path):
    a, folder = fixture(tmp_path, 7)
    b, _ = fixture(tmp_path, 17)
    report = mixture_report([a, b], folder.parent)
    assert report == mixture_report([b, a], folder.parent)
    assert "300 of 1,500" in report and "Training seeds 7, 17" in report
    assert "Three-number test" in report and "Four-number test" in report
    assert "Pass@4" in report and "Validation" not in report
    assert report.count("| D | Mixed | Three | 0.0% | 100.0% | 0.0% |") == 2
    for contrast, accuracy, validity in [
        ("C − A", "+25.0", "+25.0"),
        ("D − B", "-50.0", "+25.0"),
        ("E − B", "+25.0", "+0.0"),
        ("F − B", "+50.0", "+25.0"),
        ("F − D", "+100.0", "+0.0"),
    ]:
        lines = [line for line in report.splitlines() if line.startswith(f"| {contrast} |")]
        assert len(lines) == 2
        assert all(
            f"{accuracy} [{accuracy}, {accuracy}] | {validity} [{validity}, {validity}]" in line
            for line in lines
        )


@pytest.mark.parametrize(
    "error", ["missing", "duplicate", "arm", "puzzle", "draws", "grades", "main"]
)
def test_reject_misaligned_or_unverified_results(tmp_path, error):
    source, folder = fixture(tmp_path, 7)
    path = (source if error == "main" else folder / "mixed_rl") / "eval.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows.append(rows[0])
    elif error == "arm":
        rows[0]["arm"] = "sft"
    elif error == "puzzle":
        rows[0]["numbers"].reverse()
    elif error == "draws":
        rows[0]["responses"].pop()
        rows[0]["grades"].pop()
    else:
        rows[-1]["responses"][0] = "bad"
    save(path, rows)
    with pytest.raises(ValueError):
        mixture_report([source], folder.parent)


def test_study_provenance_and_cli(tmp_path):
    a, folder = fixture(tmp_path, 7)
    result = subprocess.run(
        [sys.executable, "-m", "countdown.mixture_report", str(a), "--out", str(folder.parent)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == mixture_report([a], folder.parent)
    b, other = fixture(tmp_path, 17)
    manifest = other / "study.json"
    meta = json.loads(manifest.read_text())
    for changes in [{"n_quads": 150}, {"config": {}}]:
        manifest.write_text(json.dumps(meta | changes))
        with pytest.raises(ValueError):
            mixture_report([a, b], folder.parent)


def test_signal_counts_by_length():
    from countdown.mixture_report import _signals
    from countdown.puzzles import Puzzle

    puzzles = [Puzzle((2, 3, 7), 23, "2+3*7"), Puzzle((2, 3, 7, 1), 24, "2+3*7+1")]
    rows = [
        {
            "step": 1,
            "ids": [1],
            "numbers": [2, 3, 7, 1],
            "arm": "sft_grpo",
            "target": 24,
            "responses": ["7*3+2", "1+2+3+7"],
            "grades": ["numbers", "wrong"],
            "truncated": 0,
            "reward": 0.0,
            "skipped": True,
            "mixed": False,
        },
        {
            "step": 2,
            "ids": [0],
            "numbers": [2, 3, 7],
            "arm": "sft_grpo",
            "target": 23,
            "responses": ["7*3+2", "1+2+3+7"],
            "grades": ["correct", "numbers"],
            "truncated": 0,
            "reward": 0.5,
            "skipped": False,
            "mixed": True,
        },
    ]
    totals = _signals(rows, [1, 0], puzzles, 2)
    assert totals[3]["mixed"] == 1 and totals[4]["mixed"] == 0
    assert totals[4]["valid"] == 1 and totals[3]["correct"] == 1
    with pytest.raises(ValueError, match="order"):
        _signals(rows, [0, 1], puzzles, 2)
    rows[0]["mixed"] = True
    with pytest.raises(ValueError, match="rewards"):
        _signals(rows, [1, 0], puzzles, 2)
