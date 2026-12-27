"""Measure accuracy and coverage at different temperatures with frozen adapters."""

import argparse
import fcntl
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import fmean

from .compare import _load
from .puzzles import Puzzle, grade
from .report import ARMS

TEMPERATURES = (0.7, 1.0, 1.3, 1.6)
POLICIES = ("sft", "sft_grpo")
DRAWS = 16


def metrics(puzzle, texts):
    """Expected coverage when uniformly choosing four of the recorded draws."""
    if len(texts) != DRAWS:
        raise ValueError(f"Expected {DRAWS} samples")
    grades = [grade(puzzle, text) for text in texts]
    correct = grades.count("correct")
    distinct = {
        "".join(text.split())
        for text, g in zip(texts, grades, strict=True)
        if g in ("correct", "wrong")
    }
    return (
        correct / DRAWS,
        1 - comb(DRAWS - correct, 4) / comb(DRAWS, 4),
        float(correct > 0),
        (correct + grades.count("wrong")) / DRAWS,
        len(distinct),
    )


def collect(source, dest, puzzles, deadline):
    from . import policy, run

    cfg = run.Config(**json.loads((source / "config.json").read_text()))
    info = json.loads((source / "model.json").read_text())
    if (
        not policy.cached()
        or info["model"] != policy.MODEL
        or info["revision"] != policy.REVISION
        or info["lora"] != policy.LORA
        or cfg.shots
        or cfg.max_tokens != 24
    ):
        raise ValueError("Use the cached main model with zero-shot, 24-token evaluations")
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in POLICIES:
            log = dest / f"{arm}.jsonl"
            seen = {(r["id"], r["temperature"]) for r in run.records(log)}
            if run.limit_reached(dest, deadline):
                return False
            if len(seen) == len(puzzles) * len(TEMPERATURES):
                continue
            print(f"Decoding seed {cfg.seed} {arm}", file=sys.stderr, flush=True)
            model, tokenizer = policy.load_policy(cfg.seed, source / arm / "adapters.safetensors")
            for i, p in puzzles.items():
                prefix = policy.prompt(tokenizer, p)
                for temp in TEMPERATURES:
                    if (i, temp) in seen:
                        continue
                    if run.limit_reached(dest, deadline):
                        return False
                    run.mx.random.seed(cfg.seed * 1_000_000 + 400000 + i)
                    _, texts = policy.sample(
                        model, tokenizer, prefix, DRAWS, cfg.max_tokens, temperature=temp
                    )
                    run.append(
                        log,
                        {
                            "id": i,
                            "temperature": temp,
                            "numbers": p.numbers,
                            "target": p.target,
                            "seed": cfg.seed,
                            "arm": arm,
                            "responses": texts,
                        },
                    )
            del model, tokenizer
            run.mx.clear_cache()
    return True


def summary(sources, out, deadline=None, report_only=False):
    runs, keys, _, _ = _load(sources)
    puzzles = {i: Puzzle(numbers, t, "") for split, i, numbers, t in keys if split == "test"}
    if not puzzles:
        raise ValueError("An unseen three-number test set is required")
    results = defaultdict(list)
    for source in sources:
        seed = json.loads((source / "config.json").read_text())["seed"]
        dest = out / f"seed-{seed}"
        if not report_only and not collect(source, dest, puzzles, deadline):
            raise TimeoutError("Paused at the time limit")
        for arm in POLICIES:
            seen = set()
            for line in (dest / f"{arm}.jsonl").read_text().splitlines():
                r = json.loads(line)
                i, temp = r["id"], r["temperature"]
                p = puzzles[i]
                if (
                    tuple(r["numbers"]) != p.numbers
                    or r["target"] != p.target
                    or r["seed"] != seed
                    or r["arm"] != arm
                    or temp not in TEMPERATURES
                    or (i, temp) in seen
                ):
                    raise ValueError(f"Unmatched or duplicate record in {dest}")
                results[arm, temp].append(metrics(p, r["responses"]))
                seen.add((i, temp))
            if len(seen) != len(puzzles) * len(TEMPERATURES):
                raise ValueError(f"Incomplete results in {dest}")
    lines = [
        "# How does temperature affect puzzle coverage?",
        "",
        f"Exploratory comparison on {len(puzzles)} held-out triples. Seeds "
        + ", ".join(map(str, sorted(runs)))
        + f". Each condition drew {len(runs) * len(puzzles) * DRAWS:,} responses.",
        "",
        (
            "Pass@4 averages the chance of at least one success in four uniformly selected draws "
            "out of 16. Pass@16 counts puzzle and seed pairs with any success. Distinct counts unique "
            "valid strings per 16 draws, ignoring whitespace. All conditions use new draws."
        ),
        "",
        "| Model | Temperature | Accuracy | Pass@4 | Pass@16 | Valid | Distinct |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for temp in TEMPERATURES:
        for arm in POLICIES:
            a, b, c, v, d = map(fmean, zip(*results[arm, temp], strict=True))
            lines.append(
                f"| {ARMS[arm]} | {temp:.1f} | {a:.1%} | {b:.1%} | {c:.1%} | {v:.1%} | {d:.2f} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("runs/sampling"))
    parser.add_argument("--deadline", type=int)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    try:
        print(summary(args.sources, args.out, args.deadline, args.report_only), end="")
    except TimeoutError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(75) from None
