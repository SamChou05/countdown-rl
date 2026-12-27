"""Exercise both paired scoring and resumable generation without MLX or weights."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from countdown.puzzles import grade, make_splits
from countdown.report import ARMS
from countdown.targets import _collect, next_target, targets


def row(arm, i, puzzle, responses):
    return {
        "arm": arm,
        "id": i,
        "split": "test",
        "numbers": puzzle.numbers,
        "target": puzzle.target,
        "responses": responses,
        "grades": [grade(puzzle, r) for r in responses],
    }


def append(path, record):
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def fixture(folder, seed):
    folder.mkdir()
    cfg = {"seed": seed, "data_seed": 42, "test_size": 2, "eval_k": 2}
    (folder / "config.json").write_text(json.dumps(cfg))
    for i, a in enumerate(make_splits(42, 0, 0, 2, 0)["test"]):
        b = next_target(a)
        for file, own, other in [("eval.jsonl", a, b), ("targets.jsonl", b, a)]:
            # Base ignores the target. The last arm solves only one side per seed.
            partial = own.solution if (seed == 7) == (own == a) else "?"
            for arm, texts in {
                "base": [a.solution, "?"],
                "sft": [own.solution] * 2,
                "grpo": [other.solution] * 2,
                "sft_grpo": [partial, "?"],
            }.items():
                append(folder / file, row(arm, i, own, texts))
    return folder


def test_alternatives_match_main_protocol():
    original = make_splits(42, 0, 0, 150, 0)["test"]
    for a in original:
        b = next_target(a)
        assert b.numbers == a.numbers and b.target != a.target
        assert b.target > 0 and b.target not in b.numbers
        assert grade(b, b.solution) == "correct" and grade(a, b.solution) == "wrong"
    # The largest wraps around. Other targets advance numerically.
    assert next_target(original[0]).target == 12
    assert next_target(original[1]).target == 234


def test_paired_directional_scores_and_report_cli(tmp_path):
    paths = [fixture(tmp_path / str(s), s) for s in (7, 17)]
    report = targets(paths, report_only=True)
    assert report == targets(paths[::-1], report_only=True)
    assert "Base | 4/16 (25.0%) | 4/16 (25.0%) | +0.0 | 0/4 (0.0%)" in report
    assert "SFT | 16/16 (100.0%) | 0/16 (0.0%) | +100.0 | 4/4 (100.0%)" in report
    assert "GRPO | 0/16 (0.0%) | 16/16 (100.0%) | -100.0 | 0/4 (0.0%)" in report
    assert "SFT → GRPO | 4/16 (25.0%) | 0/16 (0.0%) | +25.0 | 0/4 (0.0%)" in report
    assert "Base | 4/8 (50.0%) | 0/8 (0.0%) | 0/8 (0.0%) | 4/8 (50.0%)" in report
    output = tmp_path / "summary.md"
    subprocess.run(
        [sys.executable, "-m", "countdown.targets", *paths, "--report-only", "--out", output],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    assert output.read_text() == report


def test_expired_deadline_needs_no_weights_or_models(tmp_path):
    folder = fixture(tmp_path / "run", 7)
    path = folder / "targets.jsonl"
    path.unlink()
    result = subprocess.run(
        [sys.executable, "-m", "countdown.targets", folder, "--deadline", "0"],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
    )
    assert result.returncode == 75 and not result.stdout
    assert not path.exists()


@pytest.mark.parametrize("error", ["duplicate", "missing", "stale", "original"])
def test_reject_broken_pairs(tmp_path, error):
    folder = fixture(tmp_path / "run", 7)
    path = folder / ("eval.jsonl" if error == "original" else "targets.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if error == "duplicate":
        rows.append(rows[0])
    elif error == "missing":
        rows.pop()
    elif error == "stale":
        rows[0]["responses"] = ["?", "?"]
        rows[0]["grades"] = ["correct", "correct"]
    else:
        for record in rows:
            record["numbers"].reverse()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError):
        targets([folder], report_only=True)


def test_interrupted_generation_resumes_by_arm_and_id(tmp_path):
    cfg = SimpleNamespace(seed=7, eval_k=2)
    alternatives = [next_target(p) for p in make_splits(42, 0, 0, 2, 0)["test"]]
    calls, loads, releases = [], [], []

    def evaluate(model, tok, examples, config, arm, split, index, puzzle):
        assert config is cfg and split == "test" and puzzle == alternatives[index]
        assert model == (None if arm == "base" else tmp_path / arm / "adapters.safetensors")
        calls.append((arm, index))
        return row(arm, index, puzzle, [puzzle.solution, "?"])

    def load(seed, adapter):
        assert seed == cfg.seed and len(loads) == len(releases)
        loads.append(adapter)
        return adapter, None

    run = SimpleNamespace(
        records=lambda path: None,
        append=append,
        limit_reached=lambda path, deadline: deadline is not None and len(calls) >= deadline,
        load_policy=load,
        evaluate=evaluate,
        mx=SimpleNamespace(clear_cache=lambda: releases.append(True)),
    )
    args = (tmp_path, cfg, [], alternatives)
    with pytest.raises(TimeoutError):
        _collect(*args, 1, run)
    assert calls == [("base", 0)] and len(releases) == 1
    _collect(*args, None, run)
    _collect(*args, None, run)
    assert calls == [(arm, i) for arm in ARMS for i in range(2)]
    assert len(loads) == len(releases) == 5
    assert not (tmp_path / "eval.jsonl").exists()
