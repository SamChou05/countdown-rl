"""Small MLX objectives for right-padded, causal language-model batches.

Each row is [prompt | answer | EOS | padding]. The mask has the same shape
as the tokens, with ones on the answer and EOS only. Padding must use a real
vocabulary ID because we gather log probabilities before applying the mask.
"""

import statistics

import mlx.core as mx
from mlx import nn


def token_logps(model, tokens: mx.array) -> mx.array:
    """Return [batch, length - 1] log probabilities of the observed next tokens."""
    # Logits at position t predict the token at t + 1. Cross entropy with
    # integer targets gives -log p(target) without constructing one-hot labels.
    logits = model(tokens[:, :-1]).astype(mx.float32)
    return -nn.losses.cross_entropy(logits, tokens[:, 1:], reduction="none")


def sft_loss(model, tokens: mx.array, mask: mx.array) -> mx.array:
    """Average negative log likelihood across all demonstrated response tokens."""
    if mask.shape != tokens.shape:
        raise ValueError("mask must have the same shape as tokens")
    logps = token_logps(model, tokens)
    weights = mask[:, 1:].astype(mx.float32)
    return -(weights * logps).sum() / mx.maximum(weights.sum(), 1)


def advantages(rewards: list[float]) -> list[float]:
    """Standardize rewards for a single prompt using the population std dev."""
    if not rewards:
        raise ValueError("a prompt must have at least one reward")
    std = statistics.pstdev(rewards)
    if std == 0:
        # Tied samples offer no preference signal, even when all are correct.
        return [0.0] * len(rewards)
    mean = statistics.fmean(rewards)
    return [(r - mean) / std for r in rewards]


def grpo_loss(
    model,
    tokens: mx.array,
    mask: mx.array,
    old_logps: mx.array,
    adv: mx.array,
    clip_eps: float = 0.2,
) -> mx.array:
    """Minimize the negative clipped GRPO objective without a KL penalty.

    Cache old_logps with token_logps on the rollout policy. Standardize adv
    separately for each prompt before combining prompts in the same batch.
    """
    if mask.shape != tokens.shape or old_logps.shape != tokens[:, 1:].shape:
        raise ValueError("expected mask [B, L] and old_logps [B, L - 1]")
    if adv.shape != (tokens.shape[0],):
        raise ValueError("expected one advantage per sequence, shape [B]")

    weights = mask[:, 1:].astype(mx.float32)
    log_ratio = token_logps(model, tokens) - mx.stop_gradient(old_logps)
    # Ignore padded positions before exponentiation. Cap extreme positive
    # log ratios to keep even an unusually stale rollout finite in float32.
    ratio = mx.exp(mx.minimum(mx.where(weights > 0, log_ratio, 0), 60.0))
    clipped = mx.clip(ratio, 1 - clip_eps, 1 + clip_eps)
    a = mx.stop_gradient(adv)[:, None]
    surrogate = mx.minimum(ratio * a, clipped * a)

    # Each response gets equal weight, regardless of its token count.
    lengths = mx.maximum(weights.sum(axis=1), 1)
    return -((weights * surrogate).sum(axis=1) / lengths).mean()
