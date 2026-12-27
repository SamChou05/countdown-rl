"""Print a paired report from completed main and mixed-length evaluations."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .compare import _intervals, _load
from .evidence import _records, _verify
from .mixture_data import mixed_train
from .puzzles import Puzzle, grade, make_splits
from .report import ARMS

# Directory, expected evaluation arm, supervised prompts, reinforcement prompts.
RECIPES = {
    "A": (None, "sft", "Three", "—"),
    "B": (None, "sft_grpo", "Three", "Three"),
    "C": ("mixed_sft", "sft", "Mixed", "—"),
    "D": ("mixed_warmup", "sft_grpo", "Mixed", "Three"),
    "E": ("mixed_rl", "sft_grpo", "Three", "Mixed"),
    "F": ("mixed_both", "sft_grpo", "Mixed", "Mixed"),
}
CONTRASTS = {
    "CA": "Mix SFT without GRPO",
    "DB": "Mix SFT before three-number GRPO",
    "EB": "Mix GRPO after three-number SFT",
    "FB": "Mix both stages",
    "FD": "Mix GRPO after mixed SFT",
}


def _scores(folder, expected, keys, k):
    """Verify grades and match on prompt order, target, split and puzzle index."""
    results = {arm: {} for arm in expected}
    for row in _records(folder / "eval.jsonl"):
        arm, numbers = row["arm"], tuple(row["numbers"])
        key = row["split"], row["id"], numbers, row["target"]
        if arm not in results or key not in keys or len(row["grades"]) != k:
            raise ValueError(f"Mismatched arm, puzzle or draw count in {folder}")
        puzzle = Puzzle(numbers, row["target"], "")
        grades = [grade(puzzle, text) for text in row["responses"]]
        if grades != row["grades"]:
            raise ValueError(f"Incorrect logged grades for {arm} {key} in {folder}")
        correct = grades.count("correct")
        valid = correct + grades.count("wrong")
        results[arm][key] = (correct / k, valid / k, float(correct > 0))
    if any(scores.keys() != keys for scores in results.values()):
        raise ValueError(f"Incomplete paired evaluation in {folder}")
    return results


def mixture_report(main_paths: list[Path], out: Path) -> str:
    """Compare recipes with paired puzzle resamples, keeping every seed together."""
    _, keys, k, data_seed = _load(main_paths)
    reference = set(keys)
    runs = {}
    n_quads = None
    for path in main_paths:
        config = json.loads((path / "config.json").read_text())
        seed = config["seed"]
        folder = out / f"seed-{seed}"
        study = json.loads((folder / "study.json").read_text())
        if not isinstance(study, dict) or study.get("config") != config:
            raise ValueError(f"Mismatched study configuration in {folder}")
        if "model" in study and study["model"] != json.loads((path / "model.json").read_text()):
            raise ValueError(f"Mismatched model metadata in {folder}")
        count = study.get("n_quads")
        size = config["train_size"] - config.get("shots", 0)
        if type(count) is not int or not 0 < count < size or n_quads not in (None, count):
            raise ValueError(f"Invalid or inconsistent n_quads in {folder}")
        n_quads = count
        main = _scores(path, ARMS, reference, k)
        runs[seed] = {}
        for name, (variant, arm, _, _) in RECIPES.items():
            source = main if variant is None else _scores(folder / variant, [arm], reference, k)
            runs[seed][name] = source[arm]

    seeds = sorted(runs)
    lines = [
        "# Does training on four numbers help?",
        "",
        (
            "Stages marked **Three** use only three-number puzzles. "
            f"In **Mixed** stages, four-number puzzles replace {n_quads:,} of {size:,} prompts. "
            "Only A and B face a new puzzle length on the four-number test. "
            f"Data seed {data_seed}. Training seeds {', '.join(map(str, seeds))}."
        ),
        "",
        (
            "Accuracy counts correct draws. Validity counts legal expressions using all supplied "
            f"numbers exactly once, even if the result is wrong. Pass@{k} counts puzzles solved "
            f"at least once in {k} draws per seed. Puzzles and seeds receive equal weight."
        ),
        "",
        (
            "Differences are in percentage points. The 95% percentile intervals use 5,000 "
            "paired puzzle resamples with the training seeds held fixed. These exploratory "
            "intervals have no adjustment for multiple comparisons. Prompt counts within a "
            "stage are matched, but token counts and optimizer updates can differ."
        ),
    ]
    for split, label in (("test", "Three-number test"), ("hard", "Four-number test")):
        puzzles = [key for key in keys if key[0] == split]
        if not puzzles:
            raise ValueError(f"No {split} puzzles in the main runs")
        draws = len(puzzles) * k * len(seeds)
        lines += [
            "",
            f"## {label}",
            "",
            f"{len(puzzles):,} {'puzzle' if len(puzzles) == 1 else 'puzzles'} · {draws:,} draws per recipe",
            "",
            f"| Recipe | SFT | GRPO | Accuracy | Validity | Pass@{k} |",
            "|---|---|---|---:|---:|---:|",
        ]
        paired = {}
        for name, (_, _, sft, rl) in RECIPES.items():
            scores = np.array([[runs[s][name][p] for p in puzzles] for s in seeds])
            paired[name] = scores.mean(axis=0)
            acc, valid, solved = paired[name].mean(axis=0)
            lines.append(f"| {name} | {sft} | {rl} | {acc:.1%} | {valid:.1%} | {solved:.1%} |")
        lines += [
            "",
            "| Contrast | Change | Δ accuracy (pp) [95% CI] | Δ validity (pp) [95% CI] |",
            "|---|---|---:|---:|",
        ]
        for (a, b), change in CONTRASTS.items():
            stats = _intervals((paired[a] - paired[b])[:, :2])
            lines.append(f"| {a} − {b} | {change} | {stats} |")
    return "\n".join(lines) + "\n"


def _signals(rows, order, puzzles, k):
    """Check each rollout against the actual puzzle and matched position."""
    totals = defaultdict(Counter)
    if sorted(order) != list(range(len(puzzles))):
        raise ValueError("Expected one complete pass over training puzzles")
    for step, (row, i) in enumerate(zip(rows, order, strict=True), 1):
        puzzle = puzzles[i]
        if row["step"] != step or row["ids"] != [i] or row["arm"] != "sft_grpo":
            raise ValueError("Training order differs between branches")
        scores = _verify(row, puzzle, k, f"Training step {step}")
        mixed = 0 < scores["correct"] < k
        if (row["mixed"], row["skipped"], row["reward"]) != (
            mixed,
            not mixed,
            scores["correct"] / k,
        ):
            raise ValueError("Inconsistent rollout rewards")
        totals[len(puzzle.numbers)].update(scores, groups=1, mixed=int(mixed))
    return totals


def feedback(main_paths, out):
    """Summarize scored GRPO groups separately by training length."""
    counts = defaultdict(Counter)
    for path in main_paths:
        cfg = SimpleNamespace(**json.loads((path / "config.json").read_text()))
        folder = out / f"seed-{cfg.seed}"
        n = json.loads((folder / "study.json").read_text())["n_quads"]
        pools = {
            "Three": make_splits(cfg.data_seed, cfg.train_size, 0, 0, 0)["train"],
            "Mixed": mixed_train(cfg, n),
        }
        reference = [r for r in _records(path / "train.jsonl") if r["arm"] == "sft_grpo"]
        order = [r["ids"][0] for r in reference]
        for label in ("B", "D", "E", "F"):
            variant, _, _, data = RECIPES[label]
            rows = _records(folder / variant / "train.jsonl") if variant else reference
            for size, totals in _signals(rows, order, pools[data], cfg.group_size).items():
                counts[label, size].update(totals)
    lines = [
        "",
        "## Which training puzzles gave a learning signal?",
        "",
        (
            "A group contributes an update only if it contains both correct and incorrect "
            "answers. Counts include every training group, even those skipped by the optimizer."
        ),
        "",
        "| Recipe | Operands | Groups | Mixed rewards | Valid draws | Correct draws |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for (label, size), c in sorted(counts.items()):
        lines.append(
            f"| {label} | {size} | {c['groups']:,} | {c['mixed']:,} ({c['mixed'] / c['groups']:.1%}) "
            f"| {c['valid']:,}/{c['draws']:,} | {c['correct']:,}/{c['draws']:,} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_paths", nargs="+", type=Path, metavar="MAIN_RUN")
    parser.add_argument("--out", type=Path, default=Path("runs/mixture"), help="Study directory")
    parser.add_argument("--training", action="store_true", help="Regrade training groups by length")
    args = parser.parse_args()
    try:
        report = mixture_report(args.main_paths, args.out)
        if args.training:
            report += feedback(args.main_paths, args.out)
        print(report, end="")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
