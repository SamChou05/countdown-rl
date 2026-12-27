# Why can a zero loss teach the model?

Follow one update through [the MLX losses](../countdown/losses.py). Run the
[toy policy tests](../tests/test_losses.py) from the repository root with
`uv run pytest -q tests/test_losses.py`. They use a three-token vocabulary and
need no model download.

## 1. Find the targets

Suppose a two-token prompt has a one-token answer. `EOS` marks the end of the
response. [The batch builder](../countdown/policy.py) right-pads the row.

```text
tokens         P₀   P₁   answer   EOS   pad
mask            0    0      1      1     0
model inputs   P₀   P₁   answer   EOS
targets        P₁  answer  EOS    pad
target mask     0    1      1      0
```

`token_logps` scores each next token. Shifting the mask with `mask[:, 1:]`
keeps the prediction of the first answer token from the last prompt position.
Scoring EOS teaches the model when to stop. A rollout cut short by the length
limit has no sampled EOS to score.

Supervised fine-tuning (SFT) minimizes the average negative log probability
across all marked demonstration tokens. A response twice as long contributes
twice as many terms.

## 2. Score four attempts at one puzzle

Use `2, 3, 7` once each to make `23`. Try these responses with the
[verifier](../countdown/puzzles.py).

| Response | Verdict | Binary reward | Advantage |
| --- | --- | ---: | ---: |
| `7*3+2` | correct | 1 | +1.732 |
| `7+3+2` | wrong | 0 | −0.577 |
| `7*3+2+0` | numbers | 0 | −0.577 |
| `23!` | format | 0 | −0.577 |

`advantages([1, 0, 0, 0])` subtracts the group mean of 0.25 and divides by
the population standard deviation of about 0.433. Every token in a response
gets the same advantage. If all attempts tie, the function returns zeros and
the group contributes no learning signal. Count mixed groups when diagnosing
a stalled run. A short SFT warm-up may help if nearly every response fails.

## 3. Work through clipping

Group Relative Policy Optimization (GRPO) compares the current probability of
each sampled token with its probability under the policy that generated it.
For a token whose probability rose from 0.10 to 0.15, the ratio is 1.5.
With `clip_eps=0.2`, the clipped ratio is 1.2.

```text
token score = min(ratio × advantage, clipped ratio × advantage)
winner      = min( 2.598,  2.078) =  2.078
loser       = min(-0.866, -0.693) = -0.866
```

Clipping caps the incentive to keep increasing the winner's probability.
The penalty for increasing the loser's probability still grows. `grpo_loss`
averages token scores within each response, averages responses equally, then
negates the result for gradient descent.

## 4. Predict the gradient

Before the first update, every ratio is one and the advantages average to
zero. The old probabilities stay fixed during differentiation, just like
calling `.detach()` in PyTorch. The current probabilities still change with
the logits. [MLX documents this operation as `stop_gradient`.](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.stop_gradient.html)

In `test_grpo_on_policy_gradient_rewards_the_better_answer`, the two answers
are tokens 1 and 2 with advantages +1 and −1. Starting from uniform logits,
the loss is zero and the gradient is `[0, -0.5, 0.5]`.

1. Apply one SGD step with learning rate 0.1 by hand. Which token gains probability?
2. Swap the two advantages in a copy of the test. Predict the new gradient before running it.
3. Repeat the clipping calculation for a ratio of 0.5. Which incentive hits the limit?

This lab uses a rule-based verifier and omits the reference-policy KL penalty
in the original GRPO objective. [DeepSeekMath, sections 4.1.1–4.1.2](https://arxiv.org/html/2402.03300v1)
Clipping alone provides no guarantee that the model retains unrelated skills.
Check held-out puzzle accuracy separately from format compliance.
