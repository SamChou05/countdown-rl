"""Verify completed runs and export aggregate counts without raw responses or weights.

    python -m countdown.evidence --out results --training runs/main/seed-*/

puzzles.csv has one row per seed, arm, split and puzzle ID. Numbers are a JSON
array in prompt order. First_correct is a 0/1 indicator. Valid answers include
both correct and wrong arithmetic. Truncated is the logged count of answers
that hit the token cap and can overlap any grade. It cannot be inferred from text.

The optional training.csv summarizes each training stage separately. Updates
count optimizer calls, including all inner steps per mixed group. Seconds sum
the logged training times only. SFT has no rollout counts. The two-stage row
covers its GRPO phase, since its starting adapter is already counted under SFT.
"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from .compare import _load
from .puzzles import Puzzle, grade, make_splits
from .report import ARMS, SPLITS, _read

COUNTS = ["draws", "correct", "valid", "format_errors", "number_errors"]
EVAL_FIELDS = [
    "seed",
    "arm",
    "split",
    "id",
    "numbers",
    "target",
    *COUNTS,
    "first_correct",
    "truncated",
]
TRAIN_FIELDS = [
    "seed",
    "arm",
    "steps",
    "updates",
    "mixed",
    "skipped",
    "seconds",
    *COUNTS,
    "truncated",
]


def _verify(row: dict, puzzle: Puzzle, k: int, where: str) -> dict:
    if row.get("numbers") != list(puzzle.numbers) or row.get("target") != puzzle.target:
        raise ValueError(f"{where} does not match the generated puzzle")
    texts = row.get("responses")
    if not isinstance(texts, list) or len(texts) != k or not all(isinstance(t, str) for t in texts):
        raise ValueError(f"{where} needs {k} responses")
    grades = [grade(puzzle, text) for text in texts]
    if grades != row.get("grades"):
        raise ValueError(f"{where} logged grades disagree with the verifier")
    truncated = row.get("truncated")
    if type(truncated) is not int or not 0 <= truncated <= k:
        raise ValueError(f"{where} has an invalid truncation count")
    correct = grades.count("correct")
    return {
        "draws": k,
        "correct": correct,
        "valid": correct + grades.count("wrong"),
        "format_errors": grades.count("format"),
        "number_errors": grades.count("numbers"),
        "first_correct": int(grades[0] == "correct"),
        "truncated": truncated,
    }


def _records(path: Path) -> list[dict]:
    notes = []
    rows = _read(path, notes)
    if notes or not rows:
        raise ValueError(f"{path} needs complete, unique records. {' '.join(notes)}")
    return rows


def _evaluation(path, seed, splits, k):
    rows = _records(path / "eval.jsonl")
    rows.sort(key=lambda r: (list(ARMS).index(r["arm"]), list(SPLITS).index(r["split"]), r["id"]))
    for row in rows:
        arm, split, i = row["arm"], row["split"], row["id"]
        where = f"Seed {seed} {arm} {split} puzzle {i}"
        if type(i) is not int or not 0 <= i < len(splits[split]):
            raise ValueError(f"{where} has an invalid puzzle ID")
        puzzle = splits[split][i]
        yield {
            "seed": seed,
            "arm": arm,
            "split": split,
            "id": i,
            "numbers": json.dumps(puzzle.numbers, separators=(",", ":")),
            "target": puzzle.target,
            **_verify(row, puzzle, k, where),
        }


def _training(path, cfg, puzzles):
    rows = _records(path / "train.jsonl")
    if any(r["arm"] == "base" or r["seconds"] < 0 for r in rows):
        raise ValueError(f"{path} has an invalid training arm or duration")
    for arm in ("sft", "grpo", "sft_grpo"):
        supervised = arm == "sft"
        steps = [r for r in rows if r["arm"] == arm]
        n = cfg["sft_steps" if supervised else "grpo_steps"]
        if sorted(r["step"] for r in steps) != list(range(1, n + 1)):
            raise ValueError(f"{path} needs consecutive {arm} steps from 1 to {n}")
        totals = Counter()
        mixed = 0
        for row in steps:
            where = f"Seed {cfg['seed']} {arm} step {row['step']}"
            ids = row.get("ids")
            batch = cfg["batch_size"] if supervised else 1
            if (
                not isinstance(ids, list)
                or len(ids) != batch
                or any(type(i) is not int or not 0 <= i < len(puzzles) for i in ids)
            ):
                raise ValueError(f"{where} has invalid training IDs")
            if supervised:
                if row.get("skipped") is not False or "grades" in row:
                    raise ValueError(f"{where} is not an SFT update")
                continue
            counts = _verify(row, puzzles[ids[0]], cfg["group_size"], where)
            reward = counts["correct"] / counts["draws"]
            useful = 0 < reward < 1
            flags = row.get("mixed"), row.get("skipped")
            if row.get("reward") != reward or flags != (useful, not useful):
                raise ValueError(f"{where} has inconsistent rewards or update flags")
            mixed += useful
            counts.pop("first_correct")
            totals.update(counts)
        yield {
            "seed": cfg["seed"],
            "arm": arm,
            "steps": n,
            "updates": n if supervised else mixed * cfg["inner_steps"],
            "mixed": None if supervised else mixed,
            "skipped": 0 if supervised else n - mixed,
            "seconds": round(math.fsum(r["seconds"] for r in steps), 6),
            **totals,
        }


def write_evidence(paths: list[Path], out: Path, *, training: bool = False) -> list[Path]:
    """Check all logged grades before writing either file. Return the output paths."""
    _, keys, k, data_seed = _load(paths)
    runs = [(json.loads((path / "config.json").read_text()), path) for path in paths]
    cfg = runs[0][0]
    sizes = Counter(key[0] for key in keys)
    splits = make_splits(
        data_seed, cfg.get("train_size", 0), sizes["val"], sizes["test"], sizes["hard"]
    )
    train = splits["train"][cfg.get("shots", 0) :]
    scores, stages = [], []
    for cfg, path in sorted(runs, key=lambda run: run[0]["seed"]):
        scores.extend(_evaluation(path, cfg["seed"], splits, k))
        if training or (path / "train.jsonl").exists():
            stages.extend(_training(path, cfg, train))

    out.mkdir(parents=True, exist_ok=True)
    files = [(out / "puzzles.csv", EVAL_FIELDS, scores)]
    if training:
        files.append((out / "training.csv", TRAIN_FIELDS, stages))
    for destination, fields, rows in files:
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return [destination for destination, _, _ in files]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument("--out", required=True, type=Path, help="Destination directory")
    parser.add_argument("--training", action="store_true", help="Also export training.csv")
    args = parser.parse_args()
    try:
        for result in write_evidence(args.runs, args.out, training=args.training):
            print(result)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
