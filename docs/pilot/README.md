# Validation pilot

In this short run, supervised fine-tuning (SFT) followed by GRPO produced **64 correct expressions out of 256**. The SFT model alone produced 38. All four models answered the same 64 validation puzzles four times each. This pilot used training seed 7 and the [pilot settings](../../configs/pilot.json). The test and four-number splits were disabled.

| Training | Correct draws | Valid draws | Correct among valid | Puzzles solved at least once |
|---|---:|---:|---:|---:|
| Original model | 10/256 | 76/256 | 13.2% | 8/64 |
| SFT | 38/256 | 240/256 | 15.8% | 24/64 |
| GRPO | 37/256 | 250/256 | 14.8% | 19/64 |
| SFT → GRPO | 64/256 | 245/256 | 26.1% | 30/64 |

Supervised training helped the model use each input exactly once. Adding GRPO to SFT changed the number of valid draws by only five, while the number of correct draws rose by 26. This makes it worth checking whether the model responds to the requested target on unseen puzzles.

![Supervised loss, mean reward, mixed groups and validation accuracy for the pilot](curves.svg)

## Why the two-stage model got more updates

Each GRPO stage saw 300 puzzles. With eight attempts per puzzle, the original model produced mixed rewards on 76 puzzles. The supervised model did so on 161. The optimizer took two steps on each of those groups. The resulting 152 versus 322 updates are one reason we cannot isolate the effect of initialization alone.

Look at the actual answers on GRPO step 10 by running this command after the pilot.

```bash
uv run python -m countdown.play --run runs/pilot --arm grpo --replay --step 10
```

The model had to make 30 from 6, 11 and 6. One answer was `6 * (11 - 6)`. Another was `6 * (11 - 6) = 6 * 5 = 30`. Both contain correct arithmetic. Only the first earns a reward under the expression-only rule. Think about what would change if the verifier accepted full equations. How would you stop a model from copying the target after an equals sign?

The chart uses a fixed 24-puzzle subset at each checkpoint. See the [full 64-puzzle evaluation](report.md), [paired differences](summary.md) and [main experiment plan](../experiment.md). All numbers on this page are exploratory.
