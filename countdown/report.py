"""Create a Markdown snapshot of a run. No model, network or GPU needed."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ARMS = {"base": "Base", "sft": "SFT", "grpo": "GRPO", "sft_grpo": "SFT → GRPO"}
SPLITS = {"val": "Validation", "test": "Test", "hard": "Hard"}
GRADES = {"correct", "wrong", "numbers", "format"}


def wilson(hits: int, n: int) -> tuple[float, float]:
    """Approximate 95% interval for a proportion, even with zero or n hits."""
    z = 1.96
    p = hits / n
    center = p + z**2 / (2 * n)
    radius = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    scale = 1 + z**2 / n
    return max(0.0, (center - radius) / scale), min(1.0, (center + radius) / scale)


def _key(row: dict, training: bool) -> tuple:
    """Validate complete records before allowing them to replace earlier ones."""
    if row["arm"] not in ARMS:
        raise ValueError
    if training:
        if not isinstance(row["step"], int) or not math.isfinite(row["seconds"]):
            raise ValueError
        for metric in ("loss", "reward", "mixed"):
            if row.get(metric) is not None and not math.isfinite(row[metric]):
                raise ValueError
        return row["arm"], row["step"]
    if not (
        row["split"] in SPLITS
        and isinstance(row["id"], int)
        and isinstance(row["target"], int)
        and isinstance(row["numbers"], list)
        and all(isinstance(i, int) for i in row["numbers"])
        and isinstance(row["responses"], list)
        and all(isinstance(r, str) for r in row["responses"])
        and isinstance(row["grades"], list)
        and len(row["responses"]) == len(row["grades"]) > 0
        and all(g in GRADES for g in row["grades"])
    ):
        raise ValueError
    return row["arm"], row["split"], row["id"]


def _read(path: Path, notes: list[str]) -> list[dict]:
    """A live writer may be halfway through the last line when we open the file."""
    if not path.exists():
        return []
    rows = {}
    bad = duplicates = 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = _key(row, path.name == "train.jsonl")
            except (ValueError, KeyError, TypeError, OverflowError):
                bad += 1
                continue
            duplicates += key in rows
            rows[key] = row
    if bad:
        notes.append(f"Skipped {bad} incomplete or invalid records in `{path.name}`.")
    if duplicates:
        notes.append(
            f"Found {duplicates} repeats in `{path.name}`. Kept the latest complete record."
        )
    return list(rows.values())


def _rate(hits: int, n: int) -> str:
    return f"{hits}/{n} ({hits / n:.1%})" if n else "—"


def _scores(arm: str, rows: list[dict]) -> str:
    n = len(rows)
    first = sum(r["grades"][0] == "correct" for r in rows)
    low, high = wilson(first, n)
    solved = sum("correct" in r["grades"] for r in rows)
    grades = [g for r in rows for g in r["grades"]]
    correct = grades.count("correct")
    valid = correct + grades.count("wrong")
    return (
        f"| {ARMS[arm]} | {_rate(first, n)} | {low:.1%}–{high:.1%} | {_rate(solved, n)} "
        f"| {_rate(valid, len(grades))} | {_rate(correct, valid)} |"
    )


def _evaluation(rows: list[dict]) -> list[str]:
    if not rows:
        return ["No complete evaluation records yet."]
    lines = [
        (
            "First try counts the first sampled response per puzzle. Pass@k counts puzzles solved "
            "at least once in k draws. The 95% Wilson interval covers first-try accuracy across "
            "puzzles within this run. It does not measure variation across training seeds."
        ),
        "",
        (
            "Validity requires a legal expression using exactly the supplied numbers. "
            "The last two columns count all draws. A dash means no eligible draws."
        ),
    ]
    for split, label in SPLITS.items():
        split_rows = [r for r in rows if r["split"] == split]
        for k in sorted({len(r["grades"]) for r in split_rows}):
            groups = defaultdict(list)
            for row in split_rows:
                if len(row["grades"]) == k:
                    groups[row["arm"]].append(row)
            lines += [
                "",
                f"### {label}",
                "",
                f"| Model | First try | 95% interval | Pass@{k} | Valid | Correct given valid |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            lines.extend(_scores(arm, groups[arm]) for arm in ARMS if arm in groups)

            # Use the same puzzle in each example, chosen independently of grades.
            puzzles = [
                {(r["id"], tuple(r["numbers"]), r["target"]) for r in group}
                for group in groups.values()
            ]
            if any(p != puzzles[0] for p in puzzles):
                lines += ["", "**Partial comparison.** The models have different puzzle sets."]
            shared = set.intersection(*puzzles)
            if shared:
                index, numbers, target = min(shared)
                lines += ["", f"First draws on puzzle {index} with {list(numbers)} → {target}", ""]
                for arm, name in ARMS.items():
                    if arm in groups:
                        row = next(r for r in groups[arm] if r["id"] == index)
                        # Keep model text inside one indented Markdown code line.
                        response = " ".join(row["responses"][0].split()) or "(empty)"
                        lines.append(f"    {name:12} {row['grades'][0]:8} {response[:120]}")
    return lines


def _training(rows: list[dict]) -> list[str]:
    if not rows:
        return ["No complete training records yet."]
    lines = [
        (
            "Averages by step. Skipped steps count toward time and rewards, but not loss. "
            "Mixed groups contain more than one reward. A dash means no observations."
        ),
        "",
        "| Model | Steps logged | Skipped | Seconds | Window | Loss | Reward | Mixed groups |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for arm, name in ARMS.items():
        steps = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["step"])
        if not steps:
            continue
        skipped = sum(bool(r.get("skipped")) for r in steps)
        seconds = sum(r["seconds"] for r in steps)
        size = min(20, len(steps) // 2)
        windows = [steps[:size], steps[-size:]] if size else [steps]
        for i, window in enumerate(windows):
            totals = f"{name} | {len(steps)} | {skipped} | {seconds:.1f}" if i == 0 else " | | | "
            span = f"{window[0]['step']}–{window[-1]['step']}"
            values = []
            for metric, fmt in (("loss", ".4f"), ("reward", ".1%"), ("mixed", ".1%")):
                observed = [
                    r[metric]
                    for r in window
                    if r.get(metric) is not None and not (metric == "loss" and r.get("skipped"))
                ]
                values.append(format(fmean(observed), fmt) if observed else "—")
            lines.append(f"| {totals} | {span} | " + " | ".join(values) + " |")
    return lines


def write_report(run_dir: Path) -> Path:
    """Read just the two logs and replace the report with a fresh snapshot."""
    notes = []
    evaluations = _read(run_dir / "eval.jsonl", notes)
    training = _read(run_dir / "train.jsonl", notes)
    lines = ["# Countdown experiment", ""]
    if notes:
        lines += [f"- {note}" for note in notes] + [""]
    lines += [
        "## Evaluation",
        "",
        *_evaluation(evaluations),
        "",
        "## Training",
        "",
        *_training(training),
    ]
    path = run_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error(f"Missing run directory {args.run_dir}")
    print(write_report(args.run_dir))
