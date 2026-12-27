"""One supervised minibatch or one on-policy GRPO group per step."""

import json
import math
import random
from pathlib import Path
from statistics import fmean

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from .losses import advantages, grpo_loss, sft_loss, token_logps
from .policy import LORA, batch, load_adapter, prompt, sample
from .puzzles import grade


def train_order(count: int, seed: int, size: int) -> list[int]:
    """Uniformly shuffle each epoch, independent of sampling and evaluation."""
    rng = random.Random(seed)
    indices = []
    while len(indices) < size:
        indices.extend(rng.sample(range(count), count))
    return indices[:size]


def update(model, optimizer, grad_fn, *args) -> dict:
    loss, grads = grad_fn(model, *args)
    grads, norm = optim.clip_grad_norm(grads, 1.0)
    mx.eval(loss, norm, grads)
    if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
        raise FloatingPointError("Invalid loss or gradient. Keep the previous checkpoint.")
    optimizer.update(model, grads)
    mx.eval(model.trainable_parameters(), optimizer.state)
    return {"loss": loss.item(), "grad_norm": norm.item()}


def sft_step(model, tokenizer, optimizer, puzzles, examples):
    pairs = []
    for p in puzzles:
        answer = tokenizer.encode(p.solution, add_special_tokens=False)
        pairs.append((prompt(tokenizer, p, examples), answer + [tokenizer.eos_token_id]))
    tokens, mask = batch(pairs, tokenizer.pad_token_id)
    stats = update(model, optimizer, nn.value_and_grad(model, sft_loss), tokens, mask)
    return dict(**stats, reward=None, mixed=None, skipped=False)


def grpo_step(model, tokenizer, optimizer, puzzle, examples, cfg):
    prefix = prompt(tokenizer, puzzle, examples)
    answers, texts = sample(model, tokenizer, prefix, cfg.group_size, cfg.max_tokens)
    grades = [grade(puzzle, text) for text in texts]
    rewards = [float(g == "correct") for g in grades]
    adv = advantages(rewards)
    mixed = any(adv)
    stats = {
        "numbers": puzzle.numbers,
        "target": puzzle.target,
        "responses": texts,
        "grades": grades,
        "reward": fmean(rewards),
        "mixed": mixed,
        "skipped": not mixed,
        "loss": None,
        "truncated": sum(a[-1] not in tokenizer.eos_token_ids for a in answers),
    }
    if not mixed:
        # Even a zero-gradient Adam step would move the weights via momentum.
        return stats

    tokens, mask = batch([(prefix, a) for a in answers], tokenizer.pad_token_id)
    old = token_logps(model, tokens)
    mx.eval(old)
    grad_fn = nn.value_and_grad(model, grpo_loss)
    for _ in range(cfg.inner_steps):
        stats.update(update(model, optimizer, grad_fn, tokens, mask, old, mx.array(adv)))
    return stats


def save_checkpoint(folder: Path, model, optimizer, step: int):
    """Commit adapter and Adam moments as one atomic, resumable snapshot."""
    folder.mkdir(parents=True, exist_ok=True)
    state = {"model": model.trainable_parameters(), "optimizer": optimizer.state}
    tmp = folder / "next.safetensors"
    mx.save_safetensors(tmp, dict(tree_flatten(state)), metadata={"step": str(step)})
    tmp.replace(folder / "state.safetensors")


def restore_checkpoint(folder: Path, model, optimizer) -> int:
    path = folder / "state.safetensors"
    if not path.exists():
        return 0
    arrays, meta = mx.load(path, return_metadata=True)
    load_adapter(
        model, {k.removeprefix("model."): v for k, v in arrays.items() if k.startswith("model.")}
    )
    optimizer.state = tree_unflatten(
        [(k.removeprefix("optimizer."), v) for k, v in arrays.items() if k.startswith("optimizer.")]
    )
    return int(meta["step"])


def export_adapter(folder: Path, model):
    """Save final weights separately in the format understood by mlx_lm.load."""
    tmp = folder / "next.safetensors"
    mx.save_safetensors(tmp, dict(tree_flatten(model.trainable_parameters())))
    tmp.replace(folder / "adapters.safetensors")
    (folder / "adapter_config.json").write_text(json.dumps(LORA, indent=2) + "\n")
