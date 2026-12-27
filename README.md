# Countdown RL

**[New lab · Train a coding model on GitHub PRs](docs/prlab/README.md)** — mine real Python bugs, test candidate patches in Docker and inspect a working Qwen repair. The arithmetic lab below shares the same local model and training utilities.

Can reinforcement learning teach a small language model to solve arithmetic puzzles after it has already seen worked examples?

Try making **23** from **2, 3, 7**. The answer `7*3+2` earns 1. The expression `7*3+2+0` earns 0 because it introduces an extra number. The [verifier](countdown/puzzles.py) parses a restricted expression tree and grades the arithmetic. It accepts any valid solution.

This lab uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) on Apple Silicon. MLX-LM supplies the model, tokenization, cache and LoRA layers. The [training loop](countdown/training.py) and [losses](countdown/losses.py) are short enough to read in one sitting.

**[Start with the 30-minute lab](docs/first-lab.md)** if you already know PyTorch. You'll score a saved rollout, compute its advantages and train a smaller group. The original experiment stays intact.

## What happened on the Mac

Across five seeds, supervised training followed by GRPO raised accuracy from **20.4% to 26.9%** compared with supervised training alone. When we gave each model four tries, the share of puzzles solved at least once fell from **50.4% to 41.9%**. Both results are for three-number puzzles held out of training at temperature 1. A second supervised epoch reached **23.8% accuracy and 54.5% coverage**. The [comparison with extra supervision](docs/results/continued.md) leaves the single-answer advantage of GRPO uncertain.

[Read the results and limitations](docs/results/README.md) or inspect the [puzzle-level counts](docs/results/puzzles.csv).

![Accuracy and coverage on the three-number test](docs/results/outcomes.svg)

## Start here

Use an Apple Silicon Mac with [uv](https://docs.astral.sh/uv/). The lockfile selects Python 3.12 and the tested MLX packages. Unit tests use small local arrays. The first model command downloads roughly 1 GB of weights to the Hugging Face cache. All training and scoring run locally.

```bash
uv sync --locked
uv run pytest -q
uv run python -m countdown.play --numbers 2 3 7 --target 23
uv run python -m countdown.run configs/smoke.json runs/smoke
```

The smoke run checks all four paths on two validation puzzles. Use the pilot for a meaningful first exercise. It uses 64 validation puzzles, with no test or hard puzzles.

```bash
uv run python -m countdown.run configs/pilot.json runs/pilot
uv run python -m countdown.play --run runs/pilot --arm grpo --replay
uv run python -m countdown.play --run runs/pilot --arm sft_grpo --numbers 2 3 7 --target 23
open runs/pilot/curves.svg
```

Replay finds the first group containing both a success and a failure. Add `--step 1` to inspect a specific group, even if all attempts failed. Before reading the [worked GRPO lesson](docs/lesson.md), try to predict which samples have a positive advantage and what changes if every attempt is correct.

See the [validation pilot and learning curves](docs/pilot/README.md) for a worked example.

## The four models

| Arm | Starting point | Training signal |
|---|---|---|
| `base` | Original instruction model | None |
| `sft` | Original instruction model | Next-token prediction on a generated solution |
| `grpo` | Original instruction model | Binary scores of its own sampled answers |
| `sft_grpo` | The exact final SFT adapter | Binary scores with a fresh Adam optimizer |

For **supervised fine-tuning (SFT)**, the loss covers only solution tokens and the end-of-sequence token. For **group relative policy optimization (GRPO)**, the model samples eight answers to the same prompt. The code centers and scales rewards within that group. It skips tied groups, freezes the old log probabilities, and takes two gradient steps on mixed groups. The second step can activate clipping. There is no reference-model KL penalty.

Only 360,448 parameters change. Rank-8 LoRA adapters modify the query and value projections in the final 16 transformer blocks. The original weights stay frozen. We use Adam without bias correction, clip the gradient norm at 1, and use a probability ratio clip of 0.2. See the [GRPO paper](https://arxiv.org/abs/2402.03300) for the original objective.

## How to read the results

- **First try** uses the first random response. **Pass@4** counts a puzzle as solved if any of four responses succeeds. **Sampled accuracy** averages the four binary rewards per puzzle.
- **Valid** requires a legal expression and exactly the supplied multiset of integers. **Correct given valid** helps separate format learning from arithmetic performance. Because validity changes across models, this conditional rate can compare different subsets of answers.
- **Mixed groups** show how often GRPO can update. One GRPO step in the log is one sampled group. Each mixed group triggers `inner_steps` optimizer updates. The logged loss is from the last update. At the first update the loss is usually near zero even with a nonzero gradient.
- **Validation curves** use a fixed prefix of the validation split at each checkpoint. The final Markdown table covers all validation puzzles. The test set uses unseen three-number combinations. The hard set uses four numbers.
- **Sampling** uses full softmax at temperature 1 and a 24-token cap. A complete valid expression at the cap is accepted even without EOS. Prompts are identical across arms. All arms use the same random seed per evaluation puzzle.

The [data generator](countdown/puzzles.py) builds solvable targets by construction. It samples numbers from 1 to 20 with repeats, allows addition, subtraction, multiplication and parentheses, and reserves disjoint multisets for training, validation and test. Changing the training seed changes model sampling, adapter initialization and training order. The data seed keeps puzzles fixed.

The two-stage arm gets both demonstration and reinforcement updates on the training pool. This compares training recipes with different costs. It cannot establish a general improvement in reasoning or whether the extra computation alone would explain a gain.

## Inspect, pause and resume

On the M2 Max, each main seed took about 23–27 minutes. See [verification and adapter loading](docs/verification.md) for the clean checkout, restart checks, and an MLX-LM example.

Every output lives under the run directory. The Git ignore rules exclude generated logs, optimizer states, adapters and local environments.

| File | Contents |
|---|---|
| `config.json`, `model.json` | Effective settings, model revision, device, LoRA details |
| `train.jsonl` | One row per step, including GRPO attempts and grades |
| `validation.jsonl` | Counts for each validation probe |
| `eval.jsonl` | Sampled answers and grades for final comparisons |
| `report.md`, `curves.svg` | Summary tables, matched examples and learning curves |
| `<arm>/state.safetensors` | Latest adapter and Adam state for resuming |
| `<arm>/adapters.safetensors` | Exported adapter once training finishes |

Stop with Ctrl-C and rerun the same command to resume at the latest saved checkpoint. Uncommitted steps replay using fixed seeds. Completed evaluation rows are reused. Keep the code and run configuration fixed when resuming. Use a fresh directory for a different experiment. An optional `--deadline` accepts a Unix timestamp and stops at a step or evaluation boundary with exit code 75.

Refresh an in-progress report without starting a second model.

```bash
uv run python -m countdown.report runs/pilot
uv run python -m countdown.curves runs/pilot
```

To repeat the pilot, change only the seed and compare the matched puzzles. The paired bootstrap measures sampling uncertainty across puzzles for these particular training seeds.

```bash
uv run python -m countdown.run configs/pilot.json runs/pilot-17 --seed 17
uv run python -m countdown.compare runs/pilot runs/pilot-17
```

## Explore the saved answers

On the original Mac, open `runs/main/explorer.html` to compare the four models on each puzzle. No downloads or live model are required. Select **SFT only** to find a puzzle that the supervised model solved and the two-stage model missed. Compare the guesses before revealing the reference solution.

To build the explorer from your own completed logs, use the following commands. The HTML contains the individual answers and stays under the ignored `runs/` folder.

```bash
uv run --locked python -m countdown.explore runs/main/seed-*/ --out runs/main/explorer.html
open runs/main/explorer.html
```

The explorer also works with just a pilot run. Replace `runs/main/seed-*/` with `runs/pilot` and use a separate output path.

## Go further

- [Match the extra prompts](docs/results/continued.md) by running another epoch of supervised training.
- [Change the target](docs/results/targets.md) while keeping the numbers in place.
- [Mix puzzle lengths](docs/mixture.md) to see when the model gets useful rewards. The [observed counts](docs/results/mixture.md) show how often an update was possible. On [850 fresh four-number puzzles](docs/results/holdout.md), mixed SFT scored 2.07% and adding mixed GRPO raised that to 4.16%.
- [Change the sampling temperature](docs/sampling.md) and compare [how many distinct answers](docs/results/sampling.md) each model generated.

The [replication commands](docs/experiment.md#replication-commands) cover the extra supervised epoch, target changes, and evidence export.

## Reproduce the main experiment

Read the [experiment plan](docs/experiment.md) before looking at the held-out answers. A single run trains all four arms. The second command resumes the first seed if it exists, runs the remaining seeds in sequence and updates `runs/main/summary.md` after each completed run.

```bash
uv run --locked python -m countdown.run configs/main.json runs/main/seed-7
./scripts/replicate.sh
```

To impose a time limit, pass a Unix timestamp in the `DEADLINE` environment variable to the script. It exits with status 75 at the next safe boundary. A limit applies to the whole queue.
