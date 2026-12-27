"""Exercise the actual grouped optimizer on a tiny model, without a download."""

import json
import math
import random

import mlx.core as mx
import pytest
from mlx import nn

from countdown.policy import load_adapter
from prlab import policy
from prlab.policy import Example, predict, train

PROMPT = "Fix the code.\nA) bad\nB) good"


class ToyTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        assert [m["role"] for m in messages] == ["system", "user"]
        return messages[1]["content"]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if len(text) == 1:
            return [{"A": 2, "B": 0}[text]]
        return [0, 1 if "A) good" in text else -1]


class ToyBody(nn.Module):
    """A single trainable preference for the word 'good', independent of position."""

    def __init__(self):
        super().__init__()
        self.scale = mx.zeros((1,))
        self.embed_tokens = nn.Embedding(3, 1)
        self.embed_tokens.weight = mx.array([[-1.0], [100.0], [1.0]])
        self.embed_tokens.freeze()

    def __call__(self, tokens):
        return self.scale * tokens[:, :, None]


@pytest.fixture
def toy(monkeypatch):
    def load(seed, adapter=None):
        model = nn.Module()
        model.model = ToyBody()
        if adapter is not None:
            load_adapter(model, mx.load(str(adapter)))
        return model, ToyTokenizer()

    monkeypatch.setattr(policy, "load_policy", load)


def test_on_policy_updates_and_adapter_reload(toy, tmp_path):
    example = Example("train", PROMPT, (0.0, 1.0))
    heldout = Example("eval", "Other code.\nA) good\nB) bad", (0.8, 0.2))
    result = train([example], [heldout], tmp_path, epochs=3, group_size=32, lr=0.01)
    assert json.loads((tmp_path / "metrics.json").read_text()) == result
    assert result["groups"] == result["updates"] == 3
    probs_good = []
    for row in result["rollouts"]:
        assert row["key"] == "train"
        assert row["rewards"] == [example.rewards[row["order"][i]] for i in row["actions"]]
        probs_good.append(row["probs"][row["order"].index(1)])
    assert probs_good[0] == 0.5 < probs_good[1] < probs_good[2]
    assert result["before"]["train"]["expected"] == 0.5
    assert result["after"]["train"]["expected"] > 0.5
    assert result["after"]["train"]["greedy"] == 1.0
    assert result["after"]["heldout"]["greedy"] == 0.8
    assert result["after"]["heldout"]["expected"] > 0.5
    assert result["after"]["heldout"]["uniform"] == 0.5
    assert predict(PROMPT, 2) == (0, [0.5, 0.5])
    choice, probs = predict(PROMPT, 2, tmp_path)
    assert choice == 1 and sum(probs) == pytest.approx(1)
    assert probs == result["after"]["train"]["predictions"][0]["probs"]
    assert predict(PROMPT, 2, tmp_path / "adapters.safetensors") == (choice, probs)

    # Reversing only the held-out rewards cannot change the optimizer trajectory.
    other = Example("eval", heldout.prompt, (0.2, 0.8))
    rerun = train([example], [other], tmp_path / "rerun", epochs=3, group_size=32, lr=0.01)
    assert rerun["rollouts"] == result["rollouts"]
    assert rerun["after"]["train"] == result["after"]["train"]
    assert rerun["after"]["heldout"]["greedy"] == 0.2


def test_tied_groups_skip_adam(toy, tmp_path):
    result = train([Example("tie", PROMPT, (0.25, 0.25))], [], tmp_path, epochs=1)
    assert result["groups"] == 1 and result["updates"] == 0
    assert result["rollouts"][0]["skipped"]
    assert result["before"] == result["after"]
    assert result["after"]["heldout"]["expected"] is None


def test_shuffle_preserves_header_and_maps_each_edit():
    header = "A) code that is not an option\n\nPick one"
    edits = ["   indented", "one ) two", "x == y"]
    example = Example("task", header + "\nA)    indented\nB) one ) two\nC) x == y", (1, 2, 3))
    prompt, order = policy._shuffle(example, random.Random(42))
    assert sorted(order) == [0, 1, 2] and order != [0, 1, 2]
    assert prompt == header + "\n" + "\n".join(
        f"{letter}) {edits[i]}" for letter, i in zip("ABC", order, strict=True)
    )


@pytest.mark.parametrize("count", [1, 17, 2.0, True])
def test_invalid_count_rejected_before_loading(toy, count):
    with pytest.raises(ValueError, match="choices"):
        predict(PROMPT, count)


@pytest.mark.parametrize("prompt", ["A) only one", "A) x\nC) y", "A) x\nB)  "])
def test_bad_label_list(prompt):
    with pytest.raises(ValueError, match="labeled"):
        Example("task", prompt, (0, 1))


@pytest.mark.parametrize("ids", [[], [1, 2], [7]])
def test_labels_must_be_distinct_single_tokens(monkeypatch, ids):
    tokenizer = ToyTokenizer()
    monkeypatch.setattr(tokenizer, "encode", lambda text, **kwargs: ids)
    with pytest.raises(ValueError, match="distinct single tokens"):
        policy._inputs(tokenizer, PROMPT, 2)


def test_never_truncates_choices(toy, monkeypatch):
    monkeypatch.setattr(policy, "MAX_TOKENS", 1)
    with pytest.raises(ValueError, match="limit"):
        predict(PROMPT, 2)


def test_reject_bad_data_and_overlapping_splits(toy, tmp_path):
    with pytest.raises(ValueError, match="finite"):
        Example("train", PROMPT, (math.nan, 1))
    example = Example("train", PROMPT, (1, 0))
    with pytest.raises(ValueError, match="unique"):
        train([example], [example], tmp_path)
    with pytest.raises(ValueError, match="training"):
        train([], [example], tmp_path)


@pytest.mark.parametrize("kwargs", [{"epochs": 0}, {"group_size": 1}, {"seed": -1}, {"lr": 0}])
def test_invalid_hyperparameters(toy, tmp_path, kwargs):
    with pytest.raises(ValueError):
        train([Example("train", PROMPT, (1, 0))], [], tmp_path, **kwargs)
