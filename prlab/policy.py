"""One-token code repair with grouped, on-policy updates to Qwen's LoRA weights."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn

from countdown.losses import advantages
from countdown.policy import MODEL, REVISION, load_policy
from countdown.training import export_adapter, update

LETTERS = "ABCDEFGHIJKLMNOP"
MAX_TOKENS = 1200
SYSTEM = "Select the code edit that fixes the issue. Reply with only its uppercase letter."


def _options(prompt: str, count: int) -> tuple[list[str], list[str]]:
    """Split off the final labeled lines. Earlier lines can contain arbitrary code."""
    if type(count) is not int or not 2 <= count <= len(LETTERS):
        raise ValueError(f"Expected 2 to {len(LETTERS)} choices")
    lines = prompt.rstrip("\n").split("\n")
    choices = lines[-count:]
    if len(choices) != count or any(
        not line.startswith(f"{letter}) ") or not line[3:].strip()
        for letter, line in zip(LETTERS, choices)
    ):
        raise ValueError("End the prompt with one labeled edit per line, starting with A) and B)")
    return lines[:-count], [line[3:] for line in choices]


@dataclass(frozen=True)
class Example:
    key: str
    prompt: str
    rewards: tuple[float, ...]

    def __post_init__(self):
        _options(self.prompt, len(self.rewards))
        if not self.key or not all(math.isfinite(r) for r in self.rewards):
            raise ValueError("Each example needs a key and finite execution rewards")


def _shuffle(example: Example, rng: random.Random) -> tuple[str, list[int]]:
    """Return a fresh prompt and the original action index for each displayed letter."""
    header, choices = _options(example.prompt, len(example.rewards))
    order = rng.sample(range(len(choices)), len(choices))
    lines = [f"{letter}) {choices[i]}" for letter, i in zip(LETTERS, order)]
    return "\n".join(header + lines), order


def _inputs(tokenizer, prompt: str, count: int) -> tuple[mx.array, mx.array]:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix = tokenizer.encode(chat, add_special_tokens=False)
    if len(prefix) > MAX_TOKENS:
        raise ValueError(f"Prompt has {len(prefix)} tokens, limit is {MAX_TOKENS} including chat")
    labels = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS[:count]]
    if any(len(ids) != 1 for ids in labels) or len({ids[0] for ids in labels}) != count:
        raise ValueError("Action labels must encode as distinct single tokens")
    return mx.array([prefix]), mx.array([ids[0] for ids in labels])


def _logits(model, tokens, labels):
    # Pinned Qwen ties its output projection to the input embeddings. Only the
    # final position and these few rows of that projection can affect the policy.
    hidden = model.model(tokens)[0, -1]
    return (hidden @ model.model.embed_tokens(labels).T).astype(mx.float32)


def _loss(model, tokens, labels, actions, adv):
    # One update per fresh group. At the rollout policy the GRPO ratio is 1,
    # so this log-probability loss has the same gradient as the clipped objective.
    logps = nn.log_softmax(_logits(model, tokens, labels))
    return -(logps[actions] * adv).mean()


def _probabilities(logits):
    probs = mx.softmax(logits).tolist()
    if not all(math.isfinite(p) for p in probs):
        raise FloatingPointError("Invalid action probabilities")
    return probs


def _predict(model, tokenizer, prompt, count):
    probs = _probabilities(_logits(model, *_inputs(tokenizer, prompt, count)))
    return probs.index(max(probs)), probs


def predict(prompt: str, count: int, adapter: Path | None = None) -> tuple[int, list[float]]:
    """Return the best zero-based edit index and probabilities in the given order."""
    _options(prompt, count)
    if adapter is not None and adapter.is_dir():
        adapter = adapter / "adapters.safetensors"
    model, tokenizer = load_policy(0, adapter)
    return _predict(model, tokenizer, prompt, count)


def _evaluate(model, tokenizer, examples):
    rows = []
    for e in examples:
        choice, probs = _predict(model, tokenizer, e.prompt, len(e.rewards))
        rows.append(
            {
                "key": e.key,
                "choice": choice,
                "probs": probs,
                "greedy": e.rewards[choice],
                "expected": math.sumprod(probs, e.rewards),
                "uniform": fmean(e.rewards),
            }
        )
    result = {"count": len(rows), "predictions": rows}
    for metric in ("greedy", "expected", "uniform"):
        result[metric] = fmean(r[metric] for r in rows) if rows else None
    return result


def train(
    examples: list[Example],
    heldout: list[Example],
    out: Path,
    *,
    epochs: int = 4,
    seed: int = 42,
    group_size: int = 12,
    lr: float = 1e-5,
) -> dict:
    """Train for a fixed schedule. The held-out examples enter only the two reports."""
    if not examples:
        raise ValueError("At least one training example is required")
    if len({e.key for e in examples + heldout}) != len(examples) + len(heldout):
        raise ValueError("Example keys must be unique across both splits")
    if type(epochs) is not int or epochs < 1 or type(group_size) is not int or group_size < 2:
        raise ValueError("Need integer epochs >= 1 and group_size >= 2")
    if type(seed) is not int or seed < 0 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Need a nonnegative integer seed and a positive finite lr")

    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_policy(seed)

    def evaluate():
        return {
            "train": _evaluate(model, tokenizer, examples),
            "heldout": _evaluate(model, tokenizer, heldout),
        }

    before = evaluate()
    optimizer = optim.Adam(learning_rate=lr, bias_correction=False)
    grad_fn = nn.value_and_grad(model, _loss)
    rng = random.Random(seed)
    mx.random.seed(seed)
    rollouts = []
    for epoch in range(1, epochs + 1):
        for example in rng.sample(examples, len(examples)):
            prompt, order = _shuffle(example, rng)
            tokens, labels = _inputs(tokenizer, prompt, len(order))
            logits = _logits(model, tokens, labels)
            actions = mx.random.categorical(logits, num_samples=group_size)
            sampled = actions.tolist()
            rewards = [example.rewards[order[i]] for i in sampled]
            adv = advantages(rewards)
            row = {
                "epoch": epoch,
                "key": example.key,
                "order": order,
                "probs": _probabilities(logits),
                "actions": sampled,
                "rewards": rewards,
                "skipped": not any(adv),
            }
            # Ties carry no signal. Even a zero-gradient Adam step can move weights.
            if not row["skipped"]:
                row.update(
                    update(model, optimizer, grad_fn, tokens, labels, actions, mx.array(adv))
                )
            rollouts.append(row)

    metrics = {
        "config": {
            "model": MODEL,
            "revision": REVISION,
            "epochs": epochs,
            "seed": seed,
            "group_size": group_size,
            "lr": lr,
        },
        "before": before,
        "after": evaluate(),
        "groups": len(rollouts),
        "updates": optimizer.step.item(),
        "rollouts": rollouts,
    }
    export_adapter(out, model)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics
