# When do more attempts help?

In the first four main runs, the two-stage model averaged more correct answers but solved fewer distinct puzzles within four attempts than SFT. This prompted an exploratory experiment with the **same trained adapters**. It leaves the main evaluation unchanged.

For each main seed, compare SFT and SFT → GRPO on the same 150 three-number test puzzles at temperatures 0.7, 1.0, 1.3 and 1.6. Raising the temperature flattens the next-token distribution. That may encourage more distinct guesses and may also introduce more invalid expressions.

Draw 16 responses per puzzle at each temperature. Use fresh sampling seeds, shared across models and temperatures for a given puzzle. Retain the 24-token cap and the strict grader. The original run drew four responses, so the estimates at temperature 1 can differ.

- **Accuracy** is the fraction of all draws that succeed.
- **Pass@4** estimates the chance that four draws include a success. For a puzzle with `c` successes among 16 draws, the probability of drawing four failures without replacement is `choose(16 − c, 4) / choose(16, 4)`. Subtract it from one, then average over puzzles and seeds.
- **Pass@16** is the fraction of puzzles solved at least once per seed.
- **Distinct valid expressions** counts unique valid strings after stripping whitespace. Commutative reorderings may count as different.

Compare the two models at each common temperature. Treat this as a sensitivity analysis on previously inspected test puzzles. Use all completed seeds in order. A higher pass rate after raising the temperature could help someone with a verifier and multiple attempts, even if a person who sees just one answer gets worse results.

## Reproduce

After the main runs, generate the extra draws locally and print a Markdown summary.

```bash
uv run --locked python -m countdown.sampling runs/main/seed-*/ --out runs/sampling
```

Use the same command with `--report-only` to regrade saved responses without loading the model. Pass `--deadline` and a Unix timestamp to limit the whole experiment. Rerun with the same input and output directories to resume.
