import json
from dataclasses import asdict

import pytest

from countdown import mixture
from countdown.run import Config


def test_routes_adapters_and_data(tmp_path, monkeypatch):
    cfg = Config(train_size=12, sft_steps=3, grpo_steps=12, test_size=2, hard_size=2)
    source = tmp_path / "main"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(asdict(cfg)))
    out = tmp_path / "study"
    monkeypatch.setattr(mixture, "_load", lambda p: None)
    monkeypatch.setattr(mixture, "prepare", lambda *args: None)
    calls = []

    def fake(dest, adapter, data, splits, cfg, deadline):
        assert splits["test"] and splits["hard"]
        assert len(data) == 12
        calls.append((dest.name, adapter, sum(len(p.numbers) == 4 for p in data)))
        return True

    monkeypatch.setattr(mixture, "stage", fake)
    assert mixture.study([source], out, 3, None)
    mixed = out / "seed-7" / "mixed_sft" / "sft" / "adapters.safetensors"
    original = source / "sft" / "adapters.safetensors"
    assert calls == [
        ("mixed_sft", None, 3),
        ("mixed_warmup", mixed, 0),
        ("mixed_rl", original, 3),
        ("mixed_both", mixed, 3),
    ]
    with pytest.raises(ValueError, match="outside"):
        mixture.study([source], source, 3, None)


def test_interruption_leaves_no_done_marker(tmp_path, monkeypatch):
    cfg = Config()
    dest = tmp_path / "branch"
    args = (dest, None, [], {"val": [1], "test": [2], "hard": [3]}, cfg, None)
    monkeypatch.setattr(mixture.run, "load_policy", lambda *args: (None, None))
    monkeypatch.setattr(mixture.run, "train", lambda *args: True)
    monkeypatch.setattr(
        mixture.run, "evaluate", lambda m, t, e, c, a, s, i, p: {"arm": a, "split": s, "id": i}
    )
    checks = iter([False, False, True])
    monkeypatch.setattr(mixture.run, "limit_reached", lambda *args: next(checks))
    assert not mixture.stage(*args)
    assert not (dest / "done").exists()
    monkeypatch.setattr(mixture.run, "limit_reached", lambda *args: False)
    assert mixture.stage(*args) and mixture.stage(*args)
    assert (dest / "done").is_file()
    assert [r["split"] for r in mixture.run.records(dest / "eval.jsonl")] == ["val", "test", "hard"]


def test_source_checkpoint_is_verified(tmp_path):
    source, folder = tmp_path / "main", tmp_path / "followup"
    folder.mkdir()
    for arm in mixture.ARMS:
        (source / arm).mkdir(parents=True)
        (source / arm / "done").touch()
    info = {
        "model": mixture.MODEL,
        "revision": mixture.REVISION,
        "lora": mixture.LORA,
        "mlx": mixture.run.mx.__version__,
        "device": mixture.run.mx.device_info()["device_name"],
    }
    (source / "model.json").write_text(json.dumps(info))
    adapter = source / "sft" / "adapters.safetensors"
    adapter.write_bytes(b"stub")
    mixture.prepare(source, folder, Config(), 300)
    mixture.prepare(source, folder, Config(), 300)
    with pytest.raises(ValueError, match="changed"):
        mixture.prepare(source, folder, Config(), 301)
    adapter.write_bytes(b"other")
    with pytest.raises(ValueError, match="changed"):
        mixture.prepare(source, folder, Config(), 300)
