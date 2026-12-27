"""A tiny random Qwen and a mock isolated grader. No downloads, Docker or PR execution."""

import json
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.qwen2 import Model, ModelArgs
from mlx_lm.tuner.utils import linear_to_lora_layers

from countdown import policy
from countdown.losses import grpo_loss, token_logps
from prlab import generate, generative_rl, pilot, tasks
from prlab.generative_rl import train_functions
from prlab.patches import apply_patch

PATH = "more_itertools/more.py"
TARGET = PATH + ":first"
BEFORE = "def first(xs):\n    return xs[0]\n"
GOOD = "def first(xs):\n    return xs[0] if xs else None\n"
BAD = "def first(xs):\n    return None\n"
PREFIX = [1, 2, 3]


@pytest.fixture
def model():
    mx.random.seed(7)
    net = Model(
        ModelArgs(
            model_type="qwen2",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=128,
            num_key_value_heads=1,
        )
    )
    net.freeze()
    linear_to_lora_layers(net, 1, policy.LORA["lora_parameters"])
    net.eval()
    return net


@pytest.fixture
def tokenizer():
    def chat(messages, **opts):
        assert opts == {"tokenize": False, "add_generation_prompt": True}
        assert messages[1]["content"] == f"```python\n{BEFORE}\n```\n\nRequired fix: Empty input"
        return "chat"

    return SimpleNamespace(
        apply_chat_template=chat,
        encode=lambda text, **opts: PREFIX,
        decode=str,
        eos_token_ids={0},
    )


def snapshot(root, number, **changes):
    task = root / "tasks" / pilot.REPO / str(number)
    public = task / "public"
    tasks.write_json(
        public / "problem.json", {"package": pilot.PACKAGE, "description": "Empty input"}
    )
    (public / pilot.PACKAGE).mkdir()
    (public / PATH).write_text(BEFORE)
    meta = {
        "number": number,
        "repo": pilot.REPO,
        "package": pilot.PACKAGE,
        "merged_at": "2025-01-03T00:00:00Z",
        "snapshot": tasks._snapshot(task),
        **changes,
    }
    meta["checksum"] = tasks._checksum(meta)
    tasks.write_json(task / "verified.json", meta)
    return task


def test_gradient_matches_full_grpo_including_eos_and_unequal_lengths(model):
    answers = [[9, 0], [5, 6, 7, 8]]
    adv = [1.0, -1.0]
    _, actual = generative_rl._group_grad(model, PREFIX, answers, adv)

    # One fresh group, padded and scored with the existing clipped GRPO objective.
    tokens, mask = policy.batch([(PREFIX, answer) for answer in answers], pad=0)
    old = token_logps(model, tokens)
    mx.eval(old)
    _, reference = nn.value_and_grad(model, grpo_loss)(model, tokens, mask, old, mx.array(adv))
    reference = dict(tree_flatten(reference))
    assert any(mx.abs(g).max().item() > 0 for g in reference.values())
    for name, grad in tree_flatten(actual):
        assert mx.allclose(grad, reference[name], atol=1e-5).item()


def test_sample_projects_final_position_and_respects_limit(model, tokenizer, monkeypatch):
    inputs = mx.array([PREFIX])
    last = generate._NextToken(model)(inputs, cache=None)
    assert last.shape == (1, 1, 128)
    assert mx.allclose(last, model(inputs)[:, -1:], atol=1e-5).item()
    monkeypatch.setattr(generate, "MAX_TOKENS", 3)
    tokenizer.eos_token_ids = set()
    ids, texts = generate.sample_functions(model, tokenizer, PREFIX, 2)
    assert len(ids) == len(texts) == 2
    assert all(len(answer) == 3 for answer in ids)


def test_one_update_per_mixed_group_duplicate_rewards_and_adapter(
    tmp_path, model, tokenizer, monkeypatch
):
    first = snapshot(tmp_path, 1)
    second = snapshot(tmp_path, 2)
    out = tmp_path / "run"
    monkeypatch.setattr(generative_rl, "load_policy", lambda seed: (model, tokenizer))
    states = []
    outputs = iter(
        [
            [GOOD, f"```python\n{GOOD}```", BAD, BEFORE],
            ["def ???", BEFORE, "def other(xs):\n    pass", BAD],
        ]
    )

    def sample(net, tok, prefix, count, *, temperature):
        assert net is model and tok is tokenizer and prefix == PREFIX
        assert count == 4 and temperature == 1.0
        states.append(dict(tree_flatten(net.trainable_parameters())))
        return [[9, 0], [10, 9, 0], [11, 0], [12, 13]], next(outputs)

    graded = []

    def grade(root, task, patch, *, execute):
        assert execute and root == tmp_path
        after = apply_patch({PATH: BEFORE}, patch)[PATH]
        graded.append((task, after))
        return {"passed": after == GOOD, "reason": "graded", "key": "mock"}

    monkeypatch.setattr(generate, "sample_functions", sample)
    monkeypatch.setattr(pilot, "cached_grade", grade)
    result = train_functions(tmp_path, [(1, TARGET), (2, TARGET)], out)
    assert json.loads((out / "metrics.json").read_text()) == result
    assert (result["groups"], result["updates"], result["samples"]) == (2, 1, 8)
    assert result["valid"] == 4 and result["passed"] == 2
    assert sorted(graded) == sorted([(first, GOOD), (first, BAD), (second, BAD)])
    mixed, tied = result["rollouts"]
    assert not mixed["skipped"] and mixed["grad_norm"] > 0 and tied["skipped"]
    assert [s["advantage"] for s in mixed["samples"]] == [1, 1, -1, -1]
    assert [s["truncated"] for s in mixed["samples"]] == [False, False, False, True]
    assert [s["patch"] for s in tied["samples"][:3]] == [None, None, None]
    assert all(s["reward"] == 0 for s in tied["samples"])
    assert any(not mx.array_equal(w, states[1][k]).item() for k, w in states[0].items())
    saved = mx.load(str(out / "adapters.safetensors"))
    assert saved.keys() == states[1].keys()
    assert all(mx.array_equal(w, states[1][k]).item() for k, w in saved.items())

    def reload(seed, adapter):
        assert adapter == out / "adapters.safetensors"
        policy.load_adapter(model, mx.load(str(adapter)))
        return model, tokenizer

    def inference(net, tok, prefix, count, *, temperature):
        assert prefix == PREFIX and temperature == 0.85 and count == 1
        return [[9, 0]], [GOOD]

    monkeypatch.setattr(policy, "load_policy", reload)
    monkeypatch.setattr(generate, "sample_functions", inference)
    assert generate.propose(first / "public", TARGET, count=1, adapter=out) == [
        mixed["samples"][0]["patch"]
    ]


def test_grader_infrastructure_error_aborts_group(tmp_path, monkeypatch):
    task = snapshot(tmp_path, 1)
    fn = generate.prepare(task / "public", TARGET)

    def fail(*args, **kwargs):
        raise RuntimeError("grader unavailable")

    monkeypatch.setattr(pilot, "cached_grade", fail)
    with pytest.raises(RuntimeError, match="grader unavailable"):
        generative_rl._grade(tmp_path, task, fn, [GOOD, BEFORE], jobs=2)


@pytest.mark.parametrize(
    "changes",
    [{"merged_at": pilot.CUTOFF + "T00:00:00Z"}, {"merged_at": "malformed"}, {"repo": "other"}],
)
def test_preflight_all_tasks_before_loading(tmp_path, changes, monkeypatch):
    snapshot(tmp_path, 1)
    snapshot(tmp_path, 2, **changes)
    monkeypatch.setattr(generative_rl, "load_policy", lambda seed: pytest.fail("unexpected load"))
    with pytest.raises(ValueError):
        train_functions(tmp_path, [(1, TARGET), (2, TARGET)], tmp_path / "run")


def test_reject_changed_task_before_training(tmp_path):
    task = snapshot(tmp_path, 1)
    (task / "public" / PATH).write_text(GOOD)
    with pytest.raises(ValueError, match="changed"):
        train_functions(tmp_path, [(1, TARGET)], tmp_path / "run")


@pytest.mark.parametrize(
    "settings",
    [{"group_size": 1}, {"group_size": 5}, {"lr": float("nan")}, {"jobs": 0}, {"seed": -1}],
)
def test_bad_settings_do_not_start_sampling(tmp_path, settings):
    with pytest.raises(ValueError):
        train_functions(tmp_path, [(1, TARGET)], tmp_path / "run", **settings)


def test_prompt_too_long_is_rejected_without_truncation(tokenizer):
    tokenizer.encode = lambda *args, **opts: [1] * 2049
    with pytest.raises(ValueError, match="2048"):
        generate.prompt(tokenizer, "Empty input", BEFORE)
