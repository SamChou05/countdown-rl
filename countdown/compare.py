"""Compare complete Countdown runs that differ only in training seed."""

import argparse
import json
from pathlib import Path

import numpy as np

from .report import ARMS, SPLITS, _read


def _load(paths: list[Path]):
    design, reference, k = None, None, None
    runs = {}
    for path in paths:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if not isinstance(config, dict) or any(
            type(config.get(field)) is not int for field in ("seed", "data_seed")
        ):
            raise ValueError(f"{path} requires integer seed and data_seed")
        seed = config.pop("seed")
        if seed in runs:
            raise ValueError(f"Duplicate training seed {seed}")
        model_path = path / "model.json"
        if model_path.exists():
            model = json.loads(model_path.read_text(encoding="utf-8"))
            if not isinstance(model, dict):
                raise ValueError(f"Invalid model metadata in {path}")
            config["model_metadata"] = {
                name: model.get(name) for name in ("model", "revision", "lora")
            }
        if design is None:
            design = config
            k = config.get("eval_k")
        elif design != config:
            raise ValueError(f"{path} has a different configuration beyond training seed")

        notes = []
        rows = _read(path / "eval.jsonl", notes)
        if not rows or notes:
            raise ValueError(f"{path} needs complete, unique evaluation records. {' '.join(notes)}")

        runs[seed] = {arm: {} for arm in ARMS}
        for row in rows:
            grades = row["grades"]
            if k is None:
                k = len(grades)
            if len(grades) != k:
                raise ValueError(f"{path} expected {k} draws per puzzle")
            key = (row["split"], row["id"], tuple(row["numbers"]), row["target"])
            hits = grades.count("correct")
            runs[seed][row["arm"]][key] = (hits / k, float(hits > 0))
        for arm, scores in runs[seed].items():
            if reference is None:
                reference = scores.keys()
            if scores.keys() != reference:
                raise ValueError(f"{path} has missing or mismatched puzzles for {arm}")

    if not reference:
        raise ValueError("Provide at least one complete run")
    for split in SPLITS:
        count = sum(key[0] == split for key in reference)
        expected = design.get(f"{split}_size", count)
        if count != expected:
            raise ValueError(f"Expected {expected} {split} puzzles, found {count}")
    return runs, sorted(reference), k, design["data_seed"]


def _intervals(delta: np.ndarray) -> str:
    """Each row is one puzzle's seed-averaged contrast for both metrics."""
    rng = np.random.default_rng(42)
    n = len(delta)
    draws = rng.integers(n, size=(5000, n))
    bootstrap = delta[draws].mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    return " | ".join(
        f"{100 * mean:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        for mean, lo, hi in zip(delta.mean(axis=0), low, high, strict=True)
    )


def compare(paths: list[Path]) -> str:
    runs, keys, k, data_seed = _load(paths)
    seeds = sorted(runs)
    lines = [
        "# Paired comparison",
        "",
        (
            f"Data seed {data_seed}. Sampled accuracy averages the fraction of {k} draws correct "
            f"per puzzle. Pass@{k} counts puzzles solved at least once in those draws. "
            "Each puzzle and training seed has equal weight."
        ),
        "",
        (
            "Differences are in percentage points with 95% percentile bootstrap intervals. "
            "Each of 5,000 resamples draws puzzles with replacement, keeping all models and seeds "
            "paired (bootstrap seed 42). Intervals are conditional on these training seeds. "
            "A zero-width interval can occur when every observed difference is identical."
        ),
    ]
    for split, label in SPLITS.items():
        puzzles = [key for key in keys if key[0] == split]
        if not puzzles:
            continue
        columns = ["Model", "Mean accuracy", f"Pass@{k}"] + [f"Seed {s} accuracy" for s in seeds]
        lines += [
            "",
            f"## {label} ({len(puzzles)} {'puzzle' if len(puzzles) == 1 else 'puzzles'})",
            "",
            "| " + " | ".join(columns) + " |",
            "|---|" + "---:|" * (len(columns) - 1),
        ]
        by_puzzle = {}
        for arm, name in ARMS.items():
            values = np.array([[runs[s][arm][p] for p in puzzles] for s in seeds])
            by_puzzle[arm] = values.mean(axis=0)
            metrics = [*by_puzzle[arm].mean(axis=0), *values[:, :, 0].mean(axis=1)]
            lines.append(f"| {name} | " + " | ".join(f"{v:.1%}" for v in metrics) + " |")
        lines += [
            "",
            f"| Contrast | Δ accuracy (pp) [95% CI] | Δ pass@{k} (pp) [95% CI] |",
            "|---|---:|---:|",
        ]
        for a, b in [("sft_grpo", "sft"), ("grpo", "base")]:
            stats = _intervals(by_puzzle[a] - by_puzzle[b])
            lines.append(f"| {ARMS[a]} vs {ARMS[b]} | {stats} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    try:
        print(compare(args.run_dirs), end="")
    except (OSError, ValueError) as error:
        parser.error(str(error))
