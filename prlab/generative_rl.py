"""One fresh group of whole-function completions per training task."""

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from statistics import fmean

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.nn.utils import checkpoint
from mlx.utils import tree_map
from mlx_lm.models.base import create_attention_mask

from countdown.losses import advantages
from countdown.policy import MODEL, REVISION, load_policy
from countdown.training import export_adapter, update

from . import generate, pilot
from .patches import apply_patch
from .tasks import verified, write_json


def _prepare(root, number, target):
    if type(number) is not int or number < 1:
        raise ValueError("Expected a positive PR number")
    task = root / "tasks" / pilot.REPO / str(number)
    meta = verified(task)
    if (meta["repo"], meta["package"], meta["number"]) != (pilot.REPO, pilot.PACKAGE, number):
        raise ValueError(f"Task identity mismatch for #{number}")
    if date.fromisoformat(meta["merged_at"][:10]) >= date.fromisoformat(pilot.CUTOFF):
        raise ValueError(f"PR #{number} is held out")
    return task, generate.prepare(task / "public", target, brief=pilot.brief(number))


def _grade(root, task, fn, texts, jobs):
    """Grade each unique diff once, retaining every sample for the policy update."""
    samples = []
    for text in texts:
        try:
            patch = fn.patch(text)
            apply_patch({fn.path: fn.before}, patch)
        except (SyntaxError, ValueError, RecursionError) as exc:
            samples.append({"text": text, "patch": None, "reason": str(exc), "reward": 0.0})
        else:
            samples.append({"text": text, "patch": patch})

    def run(patch):
        return pilot.cached_grade(root, task, patch, execute=True)

    # Never race two writes to the same cached grade. Infrastructure errors must
    # abort this group instead of becoming negative training examples.
    patches = list(dict.fromkeys(s["patch"] for s in samples if s["patch"]))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        grades = dict(zip(patches, pool.map(run, patches), strict=True))
    for sample in samples:
        if sample["patch"]:
            grade = grades[sample["patch"]]
            sample.update(
                reward=float(grade["passed"]), reason=grade.get("reason"), key=grade.get("key")
            )
    return samples


def _loss(model, tokens, start, weight):
    """Length-normalized, advantage-weighted NLL of one sampled response, including EOS."""
    # Single-device Qwen forward with activation checkpointing, avoiding retained
    # attention matrices for every layer. Project only positions predicting replies.
    body = model.model
    hidden = body.embed_tokens(tokens[:, :-1])
    mask = create_attention_mask(hidden)
    for layer in body.layers:
        hidden = checkpoint(layer)(hidden, mask=mask)
    hidden = body.norm(hidden[:, start - 1 :])
    logits = body.embed_tokens.as_linear(hidden).astype(mx.float32)
    return weight * nn.losses.cross_entropy(logits, tokens[:, start:], reduction="mean")


def _group_grad(model, prefix, answers, adv):
    # At the rollout policy every GRPO ratio is one. For a single update per
    # group the clipped surrogate has exactly this weighted log-probability gradient.
    grad_fn = nn.value_and_grad(model, _loss)
    total, accumulated = mx.array(0.0), None
    for answer, value in zip(answers, adv, strict=True):
        tokens = mx.array([prefix + answer])
        loss, grad = grad_fn(model, tokens, len(prefix), value / len(answers))
        total = total + loss
        accumulated = grad if accumulated is None else tree_map(mx.add, accumulated, grad)
        mx.eval(total, accumulated)  # Release activations before the next response.
    return total, accumulated


def train_functions(
    root: Path,
    tasks: list[tuple[int, str]],
    out: Path,
    *,
    seed: int = 42,
    group_size: int = 4,
    lr: float = 1e-5,
    jobs: int = 2,
) -> dict:
    """Train in the supplied order, scoring generated patches in the isolated grader."""
    if not tasks:
        raise ValueError("Expected at least one training task")
    if type(group_size) is not int or not 2 <= group_size <= 4:
        raise ValueError("group_size must be between 2 and 4")
    if type(jobs) is not int or jobs < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Expected positive integer jobs and a nonnegative integer seed")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected positive finite lr")

    # Reject any held-out or changed task before sampling or updating the first.
    prepared = [_prepare(root, n, target) for n, target in tasks]
    model, tokenizer = load_policy(seed)
    prefixes = [generate.prompt(tokenizer, fn.description, fn.function) for _, fn in prepared]
    out.mkdir(parents=True, exist_ok=True)
    optimizer = optim.Adam(learning_rate=lr, bias_correction=False)
    mx.random.seed(seed)
    rollouts = []
    for (number, target), (task, fn), prefix in zip(tasks, prepared, prefixes, strict=True):
        answers, texts = generate.sample_functions(
            model, tokenizer, prefix, group_size, temperature=1.0
        )
        samples = _grade(root, task, fn, texts, jobs)
        rewards = [s["reward"] for s in samples]
        adv = advantages(rewards)
        for sample, answer, value in zip(samples, answers, adv, strict=True):
            sample.update(
                tokens=answer, truncated=answer[-1] not in tokenizer.eos_token_ids, advantage=value
            )
        row = {
            "number": number,
            "target": target,
            "description": fn.description,
            "prompt_tokens": len(prefix),
            "reward": fmean(rewards),
            "skipped": not any(adv),
            "samples": samples,
        }
        if not row["skipped"]:
            row.update(update(model, optimizer, _group_grad, prefix, answers, adv))
        rollouts.append(row)
        for index, sample in enumerate(samples):
            if sample["reward"] == 1.0:
                path = out / f"repair-{number}-{len(rollouts)}-{index + 1}.patch"
                path.write_text(sample["patch"])
        write_json(out / "progress.json", rollouts)
        print(f"#{number} {target}  {int(sum(rewards))}/{group_size} passed", flush=True)

    metrics = {
        "config": {
            "model": MODEL,
            "revision": REVISION,
            "seed": seed,
            "group_size": group_size,
            "lr": lr,
            "jobs": jobs,
            "temperature": 1.0,
            "max_input": generate.MAX_INPUT,
            "max_tokens": generate.MAX_TOKENS,
            "cutoff": pilot.CUTOFF,
        },
        "groups": len(rollouts),
        "updates": optimizer.step.item(),
        "samples": len(rollouts) * group_size,
        "valid": sum(s["patch"] is not None for r in rollouts for s in r["samples"]),
        "passed": int(sum(s["reward"] for r in rollouts for s in r["samples"])),
        "rollouts": rollouts,
    }
    export_adapter(out, model)
    write_json(out / "metrics.json", metrics)
    return metrics
