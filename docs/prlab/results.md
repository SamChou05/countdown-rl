# What the first PR experiment showed

**A working reward loop, with no demonstrated improvement on new bugs.** Qwen generated a patch for an empty-range bug. Both the base and updated generators failed the two later problems we tried. The more constrained exercise also exposed a case where a wrong answer earned full credit.

[Run the experiment](README.md) · [Inspect the task inventory](tasks.csv) · [Check the exact source revisions](../../configs/prlab.json)

## What became an evaluation

We selected 19 merged [more-itertools](https://github.com/more-itertools/more-itertools) PRs with Python source and test changes. All 19 reproduced in the Docker profile. This is a curated sample, so 19/19 says nothing about the acceptance rate for arbitrary GitHub PRs.

Across the tasks, 37 failing test methods reproduced on the old code with the updated tests. The same method can appear on more than one PR. For example, [#1269](https://github.com/more-itertools/more-itertools/pull/1269) and [#1294](https://github.com/more-itertools/more-itertools/pull/1294) both concern zero-cache iterators. We excluded three named thread stress tests throughout. Each updated suite ran 877–940 tests after those exclusions.

The model never received the merged source, reference diff or updated test files. The input did include the target location, and the short public descriptions were written after reading the PRs. The experiment measures localized repairs in one package. It does not measure autonomous repository navigation or rule out pretraining overlap.

## Can the model write a patch?

The whole-function pilot used Qwen2.5-0.5B-Instruct, seed 42, temperature 1, and up to 640 response tokens. We supplied the function signature and asked for a replacement body. Four samples were drawn from the current policy on each training task.

| Training PR | Distinct changes that reached Docker | Passing samples | Updates |
| --- | ---: | ---: | ---: |
| [#1153 · Reverse an empty range](https://github.com/more-itertools/more-itertools/pull/1153) | 1 | 1/4 | 1 |
| [#1309 · Keep a falsey validator](https://github.com/more-itertools/more-itertools/pull/1309) | 0 | 0/4 | 0 |
| [#1193 · Interleave zero inputs](https://github.com/more-itertools/more-itertools/pull/1193) | 0 | 0/4 | 0 |

The third sample on #1153 handled the indexing exception and returned an empty iterator. It came from the base model. The other three samples repeated the original function, which earned zero. In the two remaining groups, every attempt was unchanged or failed parsing or validation. Tied groups have no preference signal. A second run reproduced the same metrics and accepted diff, and a separate grading run passed both suites.

Earlier exploratory attempts had no passing samples. One run stopped when a container exited with status 137. We left the memory cap in place and supplied a short behavior description and the function signature in the final run. This is a development trace, with no claim about the effect of either change in isolation.

We then sampled four times per later PR at temperature 0.85, seed 42, using the same settings for both models. A task counts as solved if any sampled patch passes both suites.

| Later PR | Base model | Updated model |
| --- | ---: | ---: |
| [#1311 · Preserve a falsey key](https://github.com/more-itertools/more-itertools/pull/1311) | 0/4 | 0/4 |
| [#1359 · Reject negative repeats](https://github.com/more-itertools/more-itertools/pull/1359) | 0/4 | 0/4 |

One #1359 sample correctly checked for negative repeats but supplied a different exception message. The upstream test checks wording. With a brief that leaves the message unspecified, a model can implement the visible behavior and still receive zero.

## Can the model choose the right edit?

A separate LoRA adapter started from the same base model. A human supplied four candidate edits for each of 13 PRs. We graded all 52 diffs in Docker and cached those outcomes. Eight PRs merged before October 15, 2026 went to training. Five later PRs went to evaluation. The generator and selector have separate weights, training sets and evaluation protocols.

The selector sampled 12 letters per group for four epochs, shuffling edit positions. Of 32 groups, 22 produced an update. We used seed 42 and a learning rate of 0.00001 for both adapters.

| Greedy selection metric | Base | Updated |
| --- | ---: | ---: |
| Training, one fixed order | 0/8 | 4/8 |
| Later PRs, one fixed order | 4/5 | 3/5 |
| Later PRs, same order plus the independent zero check | 3/5 | 3/5 |
| Later PRs, averaged across all 24 orders with upstream tests | 37.5% | 33.3% |

The updated selector picked D on every training problem in the fixed order. The 120 later presentations are just five different problems in 24 orders. Treating them as 120 independent bugs would be misleading. Similar tasks also recur across the time split, such as [#1305](https://github.com/more-itertools/more-itertools/pull/1305) and [#1342](https://github.com/more-itertools/more-itertools/pull/1342).

## Inspect a reward mistake

In #1359, both `repeat <= 0` and `repeat < 0` passed the original and updated suites. The first rejects zero, which previously returned an empty tuple. [The independent check](../../prlab/audit.py) ran that case against both upstream versions and all four candidate patches. Both upstream versions passed. Only one proposed edit passed all three checks.

The base selector chose the incorrect inclusive comparison. The updated selector chose the strict comparison but lost a different task. This extra check was added after seeing the result. It leaves the recorded rewards and weights unchanged.

**Next experiment.** Freeze a new set of PRs before writing the training prompts. Add boundary checks that both upstream versions agree on, specify any required error messages, and measure how often the generator produces at least two different rewards in a group. With only one mixed group here, the first bottleneck is getting enough successful attempts to learn from.
