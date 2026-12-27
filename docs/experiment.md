# Experiment plan

The main question is whether adding GRPO after supervised fine-tuning improves sampled accuracy on new three-number puzzles. The second question is whether any improvement transfers to puzzles with four numbers.

## Before opening the test results

The pilot uses validation only. It checks that the starting policy sometimes succeeds, the SFT loss falls, and some GRPO groups receive mixed rewards. We keep the pilot's zero-shot prompt and learning rates for the main experiment. The pilot seed is reused as one of five runs, so the pilot and main runs overlap. The pilot contributes no observations to the main tables.

The [main configuration](../configs/main.json) and [runner](../scripts/replicate.sh) set the design for all four arms.

- Use data seed 42, with 1,500 training puzzles, 64 validation puzzles, 150 test puzzles, and 150 four-number puzzles. The generator separates operand multisets, so changing the target or permuting a training triple never makes it eligible for evaluation.
- Run five seeds in order, 7, 17, 29, 43 and 61. Keep all complete results, including unfavorable runs. Report interruptions separately. The sampling seed changes along with the training seed.
- Run 375 SFT steps with batches of four. Run 1,500 GRPO groups with eight answers each. Both stages see exactly one pass through the same training prompts in the same shuffled order. The joint arm starts from that seed's SFT adapter, then starts a fresh optimizer.
- Apply two optimizer updates to each mixed group. Skip all-correct and all-incorrect groups. Log all groups. Evaluate the last checkpoint in each arm. Validation checkpoints are for diagnostics only.
- Draw four independent completions per evaluation puzzle at temperature 1 with the same pseudorandom seed across arms. Allow 24 new tokens. Score the returned string, including cutoff responses.
- Stop the compute queue at its supplied deadline. Run one GPU job at a time. Keep raw responses, model snapshots and optimizer states local. Share aggregate reports, selected synthetic examples and the scripts that produced them.

## Primary comparison

For each test puzzle, average the four binary scores across seeds for each arm. Subtract SFT from SFT → GRPO on that puzzle and average these paired differences. Resample puzzles with replacement 5,000 times, keeping the four arms and all seeds paired, to get a 95% percentile interval. An interval spanning zero leaves the sign of the effect uncertain. The interval is conditional on the seeds and ignores dependencies between generated puzzles.

GRPO versus base, pass@4, validity, and the four-number split are secondary diagnostics. No adjustment for multiple comparisons is planned. Report effect sizes and uncertainty, including losses. Avoid treating a higher point estimate on a small sample as proof of general reasoning.

## Follow-up checks if time permits

1. Continue SFT for one more epoch on the same demonstrations. This matches the number of extra training prompts seen by the two-stage arm. It does not match its token budget or GPU time.
2. Change the target while keeping the numbers and their order fixed on held-out triples. Compare the same model's score for the requested target against the score for a different solvable target. This checks whether a policy that produces valid expressions is using the target at all. Keep these diagnostics separate from the primary result.

## Replication commands

Run these after all five seeds have finished. The trailing slash limits the wildcard to directories. The first command validates the main run logs against the original puzzles and re-grades all model answers. It exports counts without the completions.

```bash
uv run --locked python -m countdown.evidence --training --out runs/main runs/main/seed-*/
uv run --locked python -m countdown.continued runs/main/seed-*/ --out runs/continued
uv run --locked python -m countdown.targets runs/main/seed-*/ --out runs/main/targets.md
```

The second and third commands require the original model cache and local adapters. Both accept a Unix timestamp via `--deadline` and resume when rerun. The second command writes to a separate directory and retains Adam's state. The third appends new results to `targets.jsonl` in each seed folder. It cycles to the next larger eligible target or wraps to the smallest. Each alternate prompt uses the original sampling seed.

Rebuild the reports from existing logs without generating new responses. The second SFT report checks the source checkpoint's checksum, so keep the original state file.

```bash
uv run --locked python -m countdown.continued runs/main/seed-*/ --report-only > runs/continued/summary.md
uv run --locked python -m countdown.targets runs/main/seed-*/ --report-only --out runs/main/targets.md
```
