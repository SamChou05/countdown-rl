# Does the model learn to expect three numbers?

The first main run exposed a weakness. After supervised training on triples, the model used exactly the supplied numbers in 577 of 600 answers on unseen triples, but only 10 of 600 answers on four-number puzzles. The original model produced 292 valid four-number answers. Validity checks both legal syntax and use of every number exactly once.

This observation motivated a **follow-up study**. It uses the same evaluation puzzles, so these results are exploratory. They do not provide an independent confirmation. The original [main comparison](experiment.md) stays unchanged.

## Design

Replace 300 of the 1,500 training puzzles with four-number puzzles. Keep the other 1,200 at their original indices. Reuse the original data seed, shuffled indices, evaluation prompts, sampling seeds, optimizer settings, and answer length limit. Reserve the first 1,000 generated four-number puzzles for evaluation and draw the training puzzles after them.

| Supervised examples | Reinforcement prompts | Where the results come from |
|---|---|---|
| Triples | None | Main SFT |
| Mixed | None | New mixed SFT |
| Triples | Triples | Main SFT → GRPO |
| Mixed | Triples | Mixed SFT adapter, then GRPO on triples |
| Triples | Mixed | Main SFT adapter, then GRPO on mixed puzzles |
| Mixed | Mixed | Mixed SFT adapter, then GRPO on the same mixed puzzles |

Use each starting adapter for its two GRPO branches with fresh Adam states. Each branch gets exactly 1,500 groups of eight rollouts. The number of optimizer updates depends on the number of mixed-reward groups. Here a **mixed puzzle set** means different numbers of operands. A **mixed-reward group** means the model solved the same puzzle on some attempts and failed on others.

## What to look for

1. Compare the two SFT rows to see if varied demonstrations preserve four-number validity.
2. Hold the SFT adapter fixed and change only the GRPO prompt distribution. How many four-number groups actually lead to updates?
3. Compare four-number validity to four-number accuracy. Listing the right operands and reaching the target are separate skills.
4. Check the cost on three-number accuracy. A wider training distribution replaces some triple examples and can change both accuracy and answer length.

Use all fully completed seeds in the original order. Do not select seeds or checkpoints by observed score. Report any unfinished runs. The mixed arms test generalization to unseen puzzles of a familiar length. Only the original triple-only arms test transfer to an unseen length.

## Run the study

These commands require all five completed main runs, including their SFT adapters. The trailing slash selects directories. The first command supports `--deadline` and checkpoint resume. It writes only in `runs/mixture`. The second command re-grades each model's answers and prints paired comparisons.

```bash
uv run --locked python -m countdown.mixture runs/main/seed-*/ --n-quads 300 --out runs/mixture
uv run --locked python -m countdown.mixture_report --training runs/main/seed-*/ --out runs/mixture > runs/mixture/summary.md
```

## Check on fresh puzzles

The exploratory study used the same four-number test that motivated it. After four seeds finished, we set aside a separate comparison using all 850 remaining four-number puzzles from the reserved prefix. No model has answered them during training, validation or the earlier study. No checkpoint, reward or training data changes are involved.

The primary contrast is **mixed SFT → mixed GRPO versus mixed SFT** on the fraction of attempted answers that solve the puzzle. Use all five final adapters for each recipe, evaluation IDs 150 through 999, four temperature-1 draws per prompt and the ordinary 24-token cap. Report a paired percentile interval over the 850 puzzles, keeping all seeds together. Treat pass@4 and validity as secondary measures.

Also score the two branches that mixed the puzzle lengths in just one of the two stages. Compare both stages mixed against mixed GRPO after triple-only SFT to see whether the warm-up matters. If time runs short, report only complete matched cohorts and flag unfinished work. Counts on the new puzzles stay separate from the earlier 150.

Reproduce this check with the completed mixed runs. The command prints Markdown and saves resumable per-puzzle logs. Add `--report-only` to verify the results again without loading the adapters.

```bash
uv run --locked python -m countdown.holdout runs/mixture/seed-*/ --out runs/holdout
```
