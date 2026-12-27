"""Exercise the continuation and its paired report without importing MLX."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import countdown
from countdown.continued import continued
from countdown.report import ARMS, SPLITS


def row(arm, split, hits):
    return {
        "arm": arm,
        "split": split,
        "id": 0,
        "numbers": [2, 3, 7],
        "target": 23,
        "responses": ["x"] * 4,
        "grades": ["correct"] * hits + ["wrong"] * (4 - hits),
    }


def main_run(path, seed):
    path.mkdir()
    config = {
        "seed": seed,
        "data_seed": 42,
        "train_size": 4,
        "val_size": 1,
        "test_size": 1,
        "hard_size": 1,
        "shots": 0,
        "eval_k": 4,
        "grpo_steps": 4,
        "sft_steps": 1,
        "batch_size": 4,
        "sft_lr": 1e-4,
    }
    info = {"model": "m", "revision": "r", "lora": {}, "mlx": "mock", "device": "cpu"}
    (path / "config.json").write_text(json.dumps(config))
    (path / "model.json").write_text(json.dumps(info))
    with (path / "eval.jsonl").open("w") as f:
        for arm in ARMS:
            (path / arm).mkdir()
            (path / arm / "done").touch()
            hits = {"sft": seed - 1, "sft_grpo": 4 * (seed - 1)}.get(arm, 0)
            for split in SPLITS:
                print(json.dumps(row(arm, split, hits)), file=f)
    (path / "sft" / "state.safetensors").write_bytes(b"first epoch")
    return path


def test_paired_diagnostic_read_only(tmp_path, monkeypatch):
    paths = [main_run(tmp_path / str(s), s) for s in (1, 2)]
    out = tmp_path / "continued"
    before = {f: f.read_bytes() for p in paths for f in p.rglob("*") if f.is_file()}

    def evaluate(source, folder, origin, deadline):
        with (folder / "eval.jsonl").open("w") as f:
            for split in reversed(SPLITS):
                print(json.dumps(row("sft", split, origin["config"]["seed"])), file=f)
        return True

    monkeypatch.setattr("countdown.continued._resume", evaluate)
    result = continued(paths, out)
    assert result.count("| SFT | 12.5% | 50.0% |") == 3
    assert result.count("| SFT twice | 37.5% | 100.0% |") == 3
    assert result.count("| SFT → GRPO | 50.0% | 50.0% |") == 3
    assert "SFT → GRPO vs SFT twice | +12.5 [+12.5, +12.5] | -50.0" in result
    assert result == continued(paths[::-1], out, report_only=True)
    assert before == {f: f.read_bytes() for p in paths for f in p.rglob("*") if f.is_file()}
    with (out / "seed-2" / "eval.jsonl").open("a") as f:
        print(json.dumps(row("sft", "test", 2)), file=f)
    with pytest.raises(ValueError, match="mismatched"):
        continued(paths, out, report_only=True)


def test_resume_restarts_only_the_data_cursor(tmp_path, monkeypatch):
    source, out = main_run(tmp_path / "seed-1", 1), tmp_path / "continued"
    with pytest.raises(ValueError, match="Unfinished"):
        continued([source], out, report_only=True)
    assert not out.exists()
    with pytest.raises(ValueError, match="separate"):
        continued([source], tmp_path)

    def save(folder, model, opt, step):
        assert step == 0 and opt.step.item() == 1
        folder.mkdir()
        (folder / "state.safetensors").touch()

    run = Mock()
    run.mx = SimpleNamespace(__version__="mock", device_info=lambda: {"device_name": "cpu"})
    run.Config = SimpleNamespace
    run.make_splits.side_effect = lambda *args: {
        "train": list(range(4)),
        **dict.fromkeys(SPLITS, (0,)),
    }
    run.restore_checkpoint.return_value = 1
    run.optim.Adam.return_value.step.item.return_value = 1
    run.save_checkpoint.side_effect = save
    run.train.return_value = True
    run.limit_reached.side_effect = [False, False, True, False, False, False]
    run.records.side_effect = lambda path: (
        [json.loads(r) for r in path.read_text().splitlines()] if path.exists() else []
    )
    run.evaluate.side_effect = lambda *args: row("sft", args[5], 1)

    def append(path, entry):
        with path.open("a") as f:
            print(json.dumps(entry), file=f)

    run.append.side_effect = append
    policy = Mock(MODEL="m", REVISION="r", LORA={})
    policy.load_policy.return_value = ("adapter", "tokenizer")
    monkeypatch.setattr(countdown, "policy", policy, raising=False)
    monkeypatch.setattr(countdown, "run", run, raising=False)
    with pytest.raises(SystemExit) as stopped:
        continued([source], out, deadline=123)
    assert stopped.value.code == 75
    assert "SFT twice" in continued([source], out)
    assert run.evaluate.call_count == 3
    run.optim.Adam.assert_called_once_with(learning_rate=1e-4, bias_correction=False)
    run.restore_checkpoint.assert_called_once_with(
        source / "sft", "adapter", run.optim.Adam.return_value
    )
    run.save_checkpoint.assert_called_once()
    (source / "sft" / "state.safetensors").write_bytes(b"another run")
    with pytest.raises(ValueError, match="Different source"):
        continued([source], out)
