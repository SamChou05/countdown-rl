# Reproducing the local run

The reference machine was an Apple M2 Max with 32 GB of unified memory. Python 3.12.11, MLX 0.33.0 and MLX-LM 0.32.2 ran the model on Metal. The [lockfile](../uv.lock) records dependencies. The weights came from [this pinned Qwen revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).

## How much time to set aside

On this Mac, one main seed took about 23–27 minutes. The five-seed queue took about 2 hours 8 minutes. The validation pilot, control studies, extra sampling, and checks below were separate from that queue. The main run reported about 3 GB of peak active MLX memory. System memory, file caches and other processes are additional.

## What was checked

| Check | What matched |
|---|---|
| Clean clone of the private repository | 116 tests passed, plus 35 subtests. Ruff checks and formatting passed. The test used cached dependencies and the pinned model. |
| First lab | Every command ran in the clean checkout. The smoke and pilot training logs, validation probes and evaluation rows matched the earlier runs after omitting elapsed seconds. |
| Pause and resume | Repeated the full seed-7 run with a pause during GRPO. All 3,375 training rows, 1,456 evaluation rows and 15 validation rows matched after ignoring step times. All adapter tensors and Adam state tensors were identical. |
| Adapter loading | Used the standard MLX-LM loader to load each of the 15 trained main adapters. Replaying the original evaluation seeds reproduced all 21,840 saved responses. |
| Follow-up adapters | Loaded the 20 mixed-length adapters and five continued SFT adapters with the same standard loader. All 15,000 responses on the original four-number set matched the saved text. |
| Published files | The [verification script](../scripts/verify-results.sh) rebuilt the ten main and follow-up tables and figures from saved runs. All matched, excluding elapsed seconds. |

These are same-device checks. GPU kernels, tokenizers, model revisions and changes in how random numbers are drawn can make runs differ. The repeated seed is a reproducibility check and contributes no extra observations to the results.

## Use a trained adapter

In the project directory, try a different puzzle and change the seed to draw different answers.

```bash
uv run --locked python -m countdown.play --run runs/main/seed-7 --arm sft_grpo --numbers 3 9 6 --target 162 --seed 13
```

For a direct Python example, use the adapter folder with MLX-LM. The default generation here is greedy. The experiment used randomized sampling.

```python
from mlx_lm import generate, load
from countdown.policy import MODEL, REVISION, prompt
from countdown.puzzles import Puzzle, grade

model, tokenizer = load(
    MODEL,
    revision=REVISION,
    adapter_path="runs/main/seed-7/sft_grpo",
)
puzzle = Puzzle((3, 9, 6), 162, "")
answer = generate(model, tokenizer, prompt=prompt(tokenizer, puzzle), max_tokens=24)
print(answer, grade(puzzle, answer))
```

To inspect the saved attempts instead, run `open runs/main/explorer.html` on the original Mac. The offline explorer uses local logs and needs no model. See the [README](../README.md#explore-the-saved-answers) to rebuild it.
