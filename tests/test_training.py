"""Local tests use toy inputs and never download weights."""

import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.optimizers as optim
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from countdown import run, training
from countdown.policy import batch, prompt, sample
from countdown.puzzles import Puzzle


def test_train_order_is_prefix_stable():
    ids = training.train_order(5, 11, 12)
    assert sorted(ids[:5]) == sorted(ids[5:10]) == list(range(5))
    assert ids[:7] == training.train_order(5, 11, 7)


def test_batch_mask():
    tokens, mask = batch([([4, 1], [3, 0]), ([2], [0])], 9)
    assert tokens.tolist() == [[4, 1, 3, 0], [2, 0, 9, 9]]
    assert mask.tolist() == [[0, 0, 1, 1], [0, 1, 0, 0]]


def test_prompt_never_exposes_target_solution():
    tok = SimpleNamespace(
        apply_chat_template=lambda m, **_: m,
        encode=lambda text, **_: text,
    )
    example = Puzzle((3, 4, 5), 17, "5+(3*4)")
    target = Puzzle((7, 3, 2), 23, "7*3+2")
    m = prompt(tok, target, [example])
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert m[2]["content"] == example.solution
    assert target.solution not in str(m)
    assert "23" in m[-1]["content"]


def test_stops_per_sequence_and_keeps_truncated_tokens():
    class Model:
        layers = ()

        def __init__(self):
            self.sequence = iter([[2, 1, 1], [1, 3, 0]])

        def __call__(self, inputs, cache):
            ids = mx.array(next(self.sequence))
            return mx.where(ids[:, None, None] == mx.arange(4), 0.0, -mx.inf)

    tokenizer = SimpleNamespace(eos_token_ids={2, 3}, decode=lambda a: "".join(map(str, a)))
    ids, texts = sample(Model(), tokenizer, [7, 8], count=3, limit=2)
    assert ids == [[2], [1, 3], [1, 0]]
    assert texts == ["", "1", "10"]


def test_resume_adam_exact(tmp_path):
    net = nn.Linear(3, 2)
    optimizer = optim.Adam(learning_rate=1e-3)

    def step(model, opt):
        def loss(m):
            return (m(mx.ones((1, 3))) ** 2).sum()

        return training.update(model, opt, nn.value_and_grad(model, loss))

    step(net, optimizer)
    training.save_checkpoint(tmp_path, net, optimizer, 4)
    step(net, optimizer)
    restored = nn.Linear(3, 2)
    new_opt = optim.Adam(learning_rate=1e-3)
    assert training.restore_checkpoint(tmp_path, restored, new_opt) == 4
    step(restored, new_opt)
    for a, b in [(net.parameters(), restored.parameters()), (optimizer.state, new_opt.state)]:
        for key, value in tree_flatten(a):
            assert mx.array_equal(value, dict(tree_flatten(b))[key]).item()


def test_all_tied_skips_adam(monkeypatch):
    monkeypatch.setattr(training, "prompt", lambda *args: [1])
    monkeypatch.setattr(training, "sample", lambda *args: ([[1, 0], [2, 0]], ["7*3+2", "3*7+2"]))
    tok = SimpleNamespace(eos_token_ids={0})
    opt = optim.Adam(1e-3)
    p = Puzzle((3, 7, 2), 23, "7*3+2")
    stats = training.grpo_step(None, tok, opt, p, [], run.Config(group_size=2))
    assert stats["reward"] == 1.0 and stats["skipped"] and opt.step.item() == 0


def test_recover_logs_and_check_config(tmp_path):
    p = tmp_path / "train.jsonl"
    for arm, step in [("sft", 4), ("grpo", 1), ("grpo", 2)]:
        run.append(p, {"arm": arm, "step": step})
    with p.open("a") as f:
        f.write('{"arm":"gr')
    run.rollback(p, "grpo", 1)
    assert run.records(p) == [{"arm": "sft", "step": 4}, {"arm": "grpo", "step": 1}]
    (tmp_path / "config.json").write_text(json.dumps({"seed": 99}))
    with pytest.raises(ValueError, match="different settings"):
        run.run(tmp_path, run.Config(), None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": 1},
        {"train_size": 4, "shots": 4},
        {"test_size": -1},
        {"val_size": 4, "probe_size": 5},
        {"eval_k": 0},
        {"grpo_lr": 0},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        run.Config(**kwargs)


def test_model_mismatch_does_not_resume(tmp_path):
    cfg = run.Config()
    assert not run.run(tmp_path, cfg, 0)
    (tmp_path / "model.json").write_text("{}")
    with pytest.raises(ValueError, match="Model or runtime"):
        run.run(tmp_path, cfg, 0)


def test_interrupted_probe_replays_interval(tmp_path, monkeypatch):
    cfg = run.Config(sft_steps=2, validate_every=1, save_every=1, probe_size=1, batch_size=1)
    model = nn.Linear(1, 1)
    splits = {"train": [None], "val": [None]}
    monkeypatch.setattr(run, "sft_step", lambda *args: {"loss": 0.4})
    monkeypatch.setattr(run, "evaluate", lambda *args: {"grades": ["correct"]})
    checks = iter([False, True])
    monkeypatch.setattr(run, "limit_reached", lambda *args: next(checks))
    args = (tmp_path, "sft", model, None, [], splits, cfg, None)
    assert not run.train(*args)
    monkeypatch.setattr(run, "limit_reached", lambda *args: False)
    assert run.train(*args)
    assert [r["step"] for r in run.records(tmp_path / "train.jsonl")] == [1, 2]
    assert [r["step"] for r in run.records(tmp_path / "validation.jsonl")] == [1]


def test_replay_skips_ties_and_regrades(tmp_path):
    from countdown.play import replay

    path = tmp_path / "train.jsonl"
    for step, response in enumerate(["3*7-2", "3*7+2"], 1):
        run.append(
            path,
            {
                "arm": "grpo",
                "numbers": [2, 3, 7],
                "target": 23,
                "step": step,
                "responses": ["3+7+2", response],
                "mixed": step == 2,
            },
        )
    text = replay(tmp_path, "grpo")
    assert "step 2" in text and "1 of 2" in text and "+1.000" in text
    assert "All rewards tie" in replay(tmp_path, "grpo", 1)
