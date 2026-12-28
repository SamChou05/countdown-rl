# Train a coding model on real pull requests

[Phase 2 · Multi-repository verification](phase2.md) covers SQLGlot, packaging and more-itertools. [The inventory](inventory.json) records revisions and test coverage for every verified task.

[PR #1153](https://github.com/more-itertools/more-itertools/pull/1153) fixed a small but useful bug. Reversing an empty numeric range raised an exception. Can a model repair the old implementation using only a bug report and the original function?

On this Mac, Qwen sampled four attempts. Three repeated the old implementation. One caught the indexing error and returned an empty iterator. The accepted patch passed all 877 checks in the updated suite and all 876 original checks in our test profile. We used the different outcomes to update the model.

The important distinction is timing. **The base model found that repair.** The training run then used it as a positive example. [Results](results.md) cover what happened on later PRs, including one misleading reward.

## Run the first experiment

Use an Apple Silicon Mac with uv and a running Docker daemon. Run from the repository root. The initial download needs GitHub access, the pinned Python container and about 1 GB for [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). An authenticated GitHub CLI helps with API limits. The public API fallback needs no credentials.

```bash
uv sync --locked
docker pull python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
uv run python -m prlab mine --pr 1153
uv run python -m prlab show 1153
uv run python -m prlab train-functions --out runs/prlab/lesson \
  --task 1153:more_itertools/more.py:numeric_range.__reversed__
```

Open `runs/prlab/lesson/metrics.json`. Look for `rollouts[0].samples`. Each sample records the raw completion, the parsed patch if any, its reward, and its advantage within the group. A group with rewards `[0, 0, 1, 0]` gives the third sample a positive advantage of about 1.73 and each other sample about −0.58. If all four rewards agree, there is no update.

The run saves successful diffs alongside the adapter. Use a fresh output folder for each experiment. This command grades the third sample from the first group if it passed.

```bash
uv run python -m prlab grade 1153 --patch runs/prlab/lesson/repair-1153-1-3.patch
```

For the three-group pilot use the following commands. Supply the function to repair. The generator sees its original source, the PR title, and a brief human-written behavior description when available. We start the response with the existing signature. The model writes the body. The parser preserves the original signature and docstring, rejects unchanged or invalid functions, and turns changes into unified diffs.

```bash
uv run python -m prlab mine --pilot --jobs 3
uv run python -m prlab train-functions --out runs/prlab/functions-demo --jobs 3 \
  --task 1153:more_itertools/more.py:numeric_range.__reversed__ \
  --task 1309:more_itertools/more.py:bucket.__init__ \
  --task 1193:more_itertools/more.py:interleave_evenly
uv run python -m prlab generate 1311 --target more_itertools/more.py:all_unique \
  --out runs/prlab/first-baseline
uv run python -m prlab generate 1311 --target more_itertools/more.py:all_unique \
  --adapter runs/prlab/functions-demo --out runs/prlab/first-trained
```

`generate` and `grade` return a nonzero exit code when no proposed patch passes. The generator saves one file per distinct syntactically valid change, plus a results file. A sampled function may be identical to the original or fail to parse.

## Build your own evals

```bash
uv run python -m prlab discover --limit 10
uv run python -m prlab mine --pr 1153 1193
uv run python -m prlab show 1193
uv run python -m prlab grade 1193 --patch path/to/your.patch
```

Discovery lists links for human review and runs no PR code. For another public project add `--repo owner/repo --package package_name` to the discovery, mining, inspection, generation and grading commands. Start with a small, trusted Python library that imports from a top-level package and supports standard-library unittest discovery under `tests/`. The pilot training commands target more-itertools. Phase 2 adds a separate profile for selected pytest files and packages under src/. Projects with build steps or non-Python fixtures still need additional support.

1. [Mine](../../prlab/miner.py) a merged PR. Record the merge commit and its first parent. Compare Python changes across the PR, commit, and pinned snapshots. Download only bounded public archives and extract regular Python files from the package and tests.
2. [Qualify](../../prlab/tasks.py) the pair in disposable containers. The old code must pass the old suite and fail at least one test in the updated suite. The merged implementation must pass both. Check discovery and skip lists to catch missing tests.
3. Give the solver only a copy of `runs/prlab/tasks/OWNER/REPO/NUMBER/public/`. It contains the old source and a problem description. The other directories contain evaluator data. Keep the cache, reference code and regression tests outside the solver workspace.
4. [Grade](../../prlab/patches.py) exact-context unified diffs against that immutable snapshot. Only existing package files are editable. Use paths such as `a/more_itertools/more.py` and `b/more_itertools/more.py`. File creations, renames and edits to tests are rejected. An alternative solution can earn full credit.
5. [Train](../../prlab/generative_rl.py) using groups sampled at temperature 1. Scores are binary. We use one group-relative policy-gradient step per mixed group, equivalent to the first GRPO step at the rollout policy. The objective averages log probabilities over each sampled response, including any sampled EOS. Only the rank-8 LoRA weights change.

`--root PATH` goes before the subcommand. Each root has its own frozen discovery pages, cached snapshots and task folders. Use a new root to refresh discovery or requalify from scratch. [The pilot manifest](../../configs/prlab.json) pins the selected revisions. Rating a new patch needs Docker. Replaying cached edit-selection training needs only the model and local files.

## A smaller exercise with denser rewards

On 13 PRs we also gave the model four possible edits to a human-localized expression. This is a separate experiment. The site, surrounding template and alternatives in [edits.py](../../prlab/edits.py) were written after inspecting the PRs. This exercise tests edit selection and has substantially more help than whole-function generation. The test runner assigns all rewards.

```bash
uv run python -m prlab show 1359 --choices
uv run python -m prlab score --jobs 3
uv run python -m prlab train --out runs/prlab/choices-demo --all-orders
uv run python -m prlab audit --run runs/prlab/choices-demo
uv run python -m prlab solve 1359 --adapter runs/prlab/choices-demo
```

The policy samples letters from a softmax restricted to A–D. Training shuffles the choices each time. The optional order check evaluates all 24 permutations on each later task. Try predicting which two choices pass the upstream tests for #1359, then inspect what the independent zero-repeat check catches.

## Scope and safety

- [The Docker runner](../../prlab/runner.py) uses a pinned image, no network, a non-root user, a read-only root and a read-only copy of the selected Python files. It limits memory, processes, CPU, output and elapsed time. It runs a fixed unittest harness. No repository install scripts or CI commands run on the host.
- Three unrelated 100-thread stress tests exceed the 64-process limit. The more-itertools profile omits those exact IDs on all four checks and all candidate runs. The IDs are in `verified.json` under `exclude`. We make no claim about passing those tests.
- Use reviewed inputs. Python tests, candidate code and the report collector share an interpreter inside Docker. A deliberately hostile submission could spoof its result. A PR title can also reveal a hint. These are local learning exercises for trusted projects.
- The scraper records the repository license identifier. Review project licensing before sharing snapshots or patches. All downloaded source, raw samples, patches, adapters and run data stay under the ignored `runs/` directory by default.
- Run `PRLAB_DOCKER_TESTS=1 uv run pytest -q` to include live Docker smoke checks. Most tests use tiny fixtures and run offline.
