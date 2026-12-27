"""Evaluate the same test operands with a second solvable target."""

import argparse
import fcntl
import json
import sys
import time
from collections import Counter
from pathlib import Path

from .compare import _load
from .puzzles import Puzzle, _combine, grade, make_splits
from .report import ARMS, _rate, _read


def next_target(puzzle: Puzzle) -> Puzzle:
    """Cycle through distinct eligible targets in ascending numeric order."""
    solutions = dict(_combine([(n, str(n)) for n in puzzle.numbers]))
    targets = sorted(set(solutions).difference(puzzle.numbers))
    if len(targets) < 2:
        raise ValueError(f"No alternate target for {puzzle.numbers}")
    target = targets[(targets.index(puzzle.target) + 1) % len(targets)]
    return Puzzle(puzzle.numbers, target, solutions[target][1:-1])


def _responses(path, puzzles, k, partial=False):
    notes = []
    rows = _read(path, notes)
    if notes:
        raise ValueError(f"{path} has invalid or repeated records")
    results = {}
    for row in rows:
        if row["split"] != "test" and path.name == "eval.jsonl":
            continue
        i = row["id"]
        if row["split"] != "test" or not 0 <= i < len(puzzles):
            raise ValueError(f"Unexpected test puzzle in {path}")
        puzzle = puzzles[i]
        if (
            puzzle.numbers != tuple(row["numbers"])
            or puzzle.target != row["target"]
            or len(row["responses"]) != k
            or row["grades"] != [grade(puzzle, text) for text in row["responses"]]
        ):
            raise ValueError(f"Mismatched puzzle or grades for {row['arm']} test {i} in {path}")
        results[row["arm"], i] = row["responses"]
    if not partial and len(results) != len(ARMS) * len(puzzles):
        raise ValueError(f"Incomplete paired evaluation in {path}")
    return results


def _collect(folder, cfg, examples, alternatives, deadline, run):
    """Resume missing rows under the run lock. Keep the original eval log read-only."""
    path = folder / "targets.jsonl"
    run.records(path)  # Repair a torn final line before resuming.
    seen = _responses(path, alternatives, cfg.eval_k, partial=True)
    for arm in ARMS:
        missing = [i for i in range(len(alternatives)) if (arm, i) not in seen]
        if not missing:
            continue
        if run.limit_reached(folder, deadline):
            raise TimeoutError
        adapter = None if arm == "base" else folder / arm / "adapters.safetensors"
        print(f"{folder} {arm} · {len(missing)} alternate targets", file=sys.stderr, flush=True)
        model, tokenizer = run.load_policy(cfg.seed, adapter)
        try:
            for i in missing:
                if run.limit_reached(folder, deadline):
                    raise TimeoutError
                # Keeping the original split and index reuses its sampling seed.
                row = run.evaluate(model, tokenizer, examples, cfg, arm, "test", i, alternatives[i])
                run.append(path, row)
        finally:
            del model, tokenizer
            run.mx.clear_cache()


def _generate(folder, examples, alternatives, deadline):
    # Report-only mode does not import MLX or need access to the weights.
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError
    from . import run
    from .policy import cached

    cfg = run.Config(**json.loads((folder / "config.json").read_text()))
    info = json.loads((folder / "model.json").read_text())
    if any(
        info[name] != expected
        for name, expected in (("model", run.MODEL), ("revision", run.REVISION), ("lora", run.LORA))
    ):
        raise ValueError(f"Model or adapter configuration changed since {folder}")
    if not cached():
        raise ValueError("The original model must be present in the local cache")
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in ARMS:
            if not (folder / arm / "done").is_file():
                raise ValueError(f"Finish {folder}/{arm} before evaluating alternate targets")
        _collect(folder, cfg, examples, alternatives, deadline, run)


def _hits(puzzle, responses):
    return sum(grade(puzzle, text) == "correct" for text in responses)


def targets(paths: list[Path], *, report_only=False, deadline=None) -> str:
    # Require unique training seeds, identical designs, and complete, matching logs.
    runs, keys, k, data_seed = _load(paths)
    size = sum(key[0] == "test" for key in keys)
    if not size:
        raise ValueError("This check needs a nonempty held-out test split")
    config = json.loads((paths[0] / "config.json").read_text())
    splits = make_splits(data_seed, config.get("shots", 0), 0, size, 0)
    original = splits["test"]
    alternatives = [next_target(p) for p in original]
    counts = {arm: Counter() for arm in ARMS}
    for folder in paths:
        first = _responses(folder / "eval.jsonl", original, k)
        if not report_only:
            _generate(folder, splits["train"], alternatives, deadline)
        second = _responses(folder / "targets.jsonl", alternatives, k)
        for (arm, i), first_draws in first.items():
            other_draws = second[arm, i]
            a, b = original[i], alternatives[i]
            aa, bb = _hits(a, first_draws), _hits(b, other_draws)
            counts[arm].update(
                aa=aa,
                ab=_hits(b, first_draws),
                bb=bb,
                ba=_hits(a, other_draws),
                both=int(aa > 0 and bb > 0),
            )

    pairs = size * len(runs)
    draws = pairs * k
    seeds = ", ".join(map(str, sorted(runs)))
    lines = [
        "# Exploratory target sensitivity",
        "",
        (
            f"Data seed {data_seed}, training and sampling seeds {seeds}. "
            f"Each seed contributes {size} test pairs. A is the original target. "
            "B is the next eligible target in increasing order, wrapping to the smallest. "
            "Both prompts use identical numbers, order and sampling seed."
        ),
        "",
        (
            f"Each model gets {k} draws per prompt. We score all {2 * draws:,} draws twice, "
            "once against the requested target and once against the other target. "
            "The gap is the first rate minus the second in percentage points. "
            "Identical answers to both prompts would produce a zero gap. "
            "A pair counts as solved only if both prompts get at least one correct answer "
            "within the same seed."
        ),
        "",
        f"| Model | Requested | Other | Gap (pp) | Both within {k} |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, c in counts.items():
        requested, other = c["aa"] + c["bb"], c["ab"] + c["ba"]
        lines.append(
            f"| {ARMS[arm]} | {_rate(requested, 2 * draws)} | {_rate(other, 2 * draws)} "
            f"| {100 * (requested - other) / (2 * draws):+.1f} | {_rate(c['both'], pairs)} |"
        )
    lines += [
        "",
        "## Prompt → scoring target",
        "",
        "| Model | A → A | A → B | B → B | B → A |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, c in counts.items():
        rates = " | ".join(_rate(c[key], draws) for key in ("aa", "ab", "bb", "ba"))
        lines.append(f"| {ARMS[arm]} | {rates} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", metavar="RUN_DIR")
    parser.add_argument(
        "--deadline", type=int, help="Stop after the current prompt at this Unix time"
    )
    parser.add_argument("--report-only", action="store_true", help="Read completed logs only")
    parser.add_argument("--out", type=Path, help="Markdown destination (default stdout)")
    args = parser.parse_args()
    try:
        summary = targets(args.runs, report_only=args.report_only, deadline=args.deadline)
        if args.out:
            args.out.write_text(summary, encoding="utf-8")
        else:
            print(summary, end="")
    except TimeoutError:
        print("Deadline reached. Rerun to resume missing target pairs.", file=sys.stderr)
        raise SystemExit(75) from None
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
