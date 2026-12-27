"""The edit-selection pilot uses precomputed rewards during optimization."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .edits import EXERCISES, menu
from .tasks import evaluate, fingerprint, verified, write_json

REPO = "more-itertools/more-itertools"
PACKAGE = "more_itertools"
CUTOFF = "2026-10-15"


def cached_grade(root: Path, task: Path, patch: str, *, execute: bool):
    key = fingerprint(task, patch)
    path = root / "grades" / f"{key}.json"
    if path.exists():
        row = json.loads(path.read_text())
        if row.get("key") != key or type(row.get("passed")) is not bool:
            raise ValueError("malformed cached grade")
        return row
    if not execute:
        raise ValueError(f"missing rewards for {task.name}, run score first")
    grade = evaluate(task, patch)
    row = {"key": key, "task": task.name, **asdict(grade)}
    if "timed out" in grade.reason:
        raise RuntimeError(f"{task.name} timed out, no reward cached")
    if grade.reason.startswith("invalid patch"):
        raise ValueError(grade.reason)
    write_json(path, row)
    return row


def score(root: Path, numbers, jobs: int):
    def check(n):
        task = root / "tasks" / REPO / str(n)
        verified(task)
        choices = menu(task / "public", n)
        grades = [cached_grade(root, task, p, execute=True) for p in choices.patches]
        successes = sum(row["passed"] for row in grades)
        print(f"#{n}  {successes}/{len(grades)} patches pass", flush=True)
        return successes

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(check, dict.fromkeys(numbers)))


def dataset(root: Path):
    from .policy import Example

    train, heldout = [], []
    for n in EXERCISES:
        task = root / "tasks" / REPO / str(n)
        meta = verified(task)
        choices = menu(task / "public", n)
        rewards = tuple(
            float(cached_grade(root, task, patch, execute=False)["passed"])
            for patch in choices.patches
        )
        example = Example(str(n), choices.prompt, rewards)
        split = train if meta["merged_at"][:10] < CUTOFF else heldout
        split.append(example)
    return train, heldout


def permutations_for(example):
    """Give every edit each letter equally often, preserving the reward mapping."""
    from itertools import permutations
    from string import ascii_uppercase

    from .policy import Example

    n = len(example.rewards)
    if n != 4:
        raise ValueError("the order test is for the four-action pilot only")
    lines = example.prompt.splitlines()
    edits = [line[3:] for line in lines[-n:]]
    for order in permutations(range(n)):
        options = [f"{label}) {edits[i]}" for label, i in zip(ascii_uppercase, order)]
        yield Example(
            example.key, "\n".join(lines[:-n] + options), tuple(example.rewards[i] for i in order)
        )


def order_check(heldout, out: Path):
    from statistics import fmean

    from countdown.policy import load_policy

    from .policy import _evaluate

    report = {}
    for stage, adapter in (("before", None), ("after", out / "adapters.safetensors")):
        model, tokenizer = load_policy(0, adapter)
        scores = {}
        for example in heldout:
            metrics = _evaluate(model, tokenizer, list(permutations_for(example)))
            scores[example.key] = {k: metrics[k] for k in ("greedy", "expected", "uniform")}
        report[stage] = {
            "per_task": scores,
            "mean": {
                k: fmean(row[k] for row in scores.values())
                for k in ("greedy", "expected", "uniform")
            },
        }
        print(f"{stage} all 24 orders  greedy {report[stage]['mean']['greedy']:.1%}")
        del model, tokenizer
    write_json(out / "orders.json", report)
    return report


def brief(number: int) -> str:
    """Public behavior requirements for the generator. Never pass any answer options."""
    extra = {
        1153: "The integer self._len is the number of items. Calling reversed on an empty range should return an empty iterator, without accessing an element.",
        1193: "When iterables is empty, yield nothing. This applies whether lengths is omitted or empty.",
        1223: "If n is negative, raise ValueError with message 'n must be at least 0'. None and zero are still valid sizes.",
        1309: "Preserve the validator object even when bool(validator) is False. Only when validator is None should the default accept every key.",
        1311: "A valid callable may have bool(key) == False. Only when key is None should elements be compared without applying the key.",
    }
    return extra.get(number, EXERCISES[number].issue if number in EXERCISES else "")
