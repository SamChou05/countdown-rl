"""Check the actual MLX objectives with tiny policies and no model download."""

import math

import mlx.core as mx
import pytest

from countdown.losses import advantages, grpo_loss, sft_loss, token_logps


def uniform(ids):
    return mx.zeros((*ids.shape, 3))


def test_logps_follow_next_tokens_and_keep_precision():
    # In this bigram model the rows are next-token distributions.
    logits = mx.log(mx.array([[0.8, 0.2], [0.3, 0.7]])).astype(mx.float16)
    tokens = mx.array([[0, 1, 1, 0]])
    logps = token_logps(lambda ids: logits[ids], tokens)
    assert logps.shape == (1, 3)
    assert logps.dtype == mx.float32
    assert mx.exp(logps[0]).tolist() == pytest.approx([0.2, 0.7, 0.3], abs=1e-3)


def test_sft_gradients_include_eos_but_skip_prompt_and_padding():
    # Token 2 is EOS. Exactly three targets contribute to this batch.
    tokens = mx.array([[0, 0, 1, 2, 0], [1, 0, 2, 0, 0]])
    mask = mx.array([[0, 0, 1, 1, 0], [0, 0, 1, 0, 0]])

    def objective(logits):
        return sft_loss(lambda ids: logits, tokens, mask)

    loss, grad = mx.value_and_grad(objective)(mx.zeros((2, 4, 3)))
    assert loss.item() == pytest.approx(math.log(3))
    assert grad[0, 1, 1].item() == pytest.approx(-2 / 9)
    assert grad[0, 2, 2].item() == pytest.approx(-2 / 9)
    assert grad[1, 1, 2].item() == pytest.approx(-2 / 9)
    assert mx.abs(grad * (1 - mask[:, 1:, None])).sum().item() == 0


def test_advantages_are_local_to_one_prompt():
    assert advantages([1, 0, 0, 0]) == pytest.approx([math.sqrt(3)] + [-1 / math.sqrt(3)] * 3)
    assert advantages([1, 1]) == [0, 0]
    assert advantages([0]) == [0]
    with pytest.raises(ValueError):
        advantages([])


@pytest.mark.parametrize(
    "ratio, advantage, expected_loss",
    [(2, 1, -1.2), (0.5, 1, -0.5), (2, -1, 2), (0.5, -1, 0.8)],
)
def test_grpo_clips_only_improvements(ratio, advantage, expected_loss):
    tokens, mask = mx.array([[0, 2]]), mx.array([[0, 1]])
    old_logps = mx.array([[-math.log(3 * ratio)]])
    loss = grpo_loss(uniform, tokens, mask, old_logps, mx.array([float(advantage)]))
    assert loss.item() == pytest.approx(expected_loss)


def test_grpo_weights_short_and_long_answers_equally():
    tokens = mx.array([[1, 0, 2, 0, 0], [1, 0, 1, 0, 2]])
    mask = mx.array([[0, 0, 1, 0, 0], [0, 0, 1, 1, 1]])
    # Even wildly different cached values outside the answer must have no effect.
    old = mx.where(mask[:, 1:], token_logps(uniform, tokens), -1000.0)
    loss = grpo_loss(uniform, tokens, mask, old, mx.array([1.0, -1.0]))
    assert loss.item() == pytest.approx(0, abs=1e-6)


def test_grpo_on_policy_gradient_rewards_the_better_answer():
    tokens = mx.array([[0, 1], [0, 2]])
    mask = mx.array([[0, 1], [0, 1]])

    def objective(logits):
        def policy(ids):
            return mx.broadcast_to(logits, (*ids.shape, 3))

        # A fresh rollout has ratio 1. Its cached logps must be detached.
        old = token_logps(policy, tokens)
        return grpo_loss(policy, tokens, mask, old, mx.array([1.0, -1.0]))

    loss, grad = mx.value_and_grad(objective)(mx.zeros((3,)))
    assert loss.item() == pytest.approx(0)
    # Gradient descent increases token 1's logit and decreases token 2's.
    assert grad.tolist() == pytest.approx([0.0, -0.5, 0.5])


def test_grpo_stays_finite_for_extreme_log_ratios():
    tokens, mask = mx.array([[0, 1]]), mx.array([[0, 1]])

    def objective(logits):
        return grpo_loss(lambda ids: logits, tokens, mask, mx.array([[-1000.0]]), mx.array([-1.0]))

    loss, grad = mx.value_and_grad(objective)(mx.zeros((1, 1, 3)))
    assert math.isfinite(loss.item())
    assert mx.isfinite(grad).all().item()
