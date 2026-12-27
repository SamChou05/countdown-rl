"""Build an offline puzzle explorer from completed four-draw evaluations.

    python -m countdown.explore runs/main/seed-*/ --out runs/main/explorer.html

The resulting HTML contains individual model answers. Keep it with the local
run files. No checkpoints, training logs, network requests or GPU are needed.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .compare import _load
from .puzzles import grade, make_splits
from .report import ARMS, _read

TEMPLATE = Path(__file__).with_name("explorer.html")
MARKER = "__COUNTDOWN_DATA__"


def _data(paths: list[Path]) -> dict:
    runs, keys, k, data_seed = _load(paths)
    if k != 4:
        raise ValueError("The explorer requires four responses per puzzle")
    sizes = Counter(key[0] for key in keys)
    splits = make_splits(data_seed, 0, sizes["val"], sizes["test"], sizes["hard"])
    seeds = sorted(runs)
    puzzles = {}
    for split in ("test", "hard", "val"):
        puzzles[split] = [
            {
                "id": i,
                "numbers": list(p.numbers),
                "target": p.target,
                "solution": p.solution,
                "runs": {str(seed): dict.fromkeys(ARMS) for seed in seeds},
            }
            for i, p in enumerate(splits[split])
        ]

    # The comparison checks matching sets and configs. Re-read only the final
    # evaluation answers and check them against the regenerated puzzles.
    for path in paths:
        seed = json.loads((path / "config.json").read_text(encoding="utf-8"))["seed"]
        notes = []
        rows = _read(path / "eval.jsonl", notes)
        if notes or len(rows) != len(keys) * len(ARMS):
            raise ValueError(f"Incomplete evaluation in {path}")
        for row in rows:
            split, i, arm = row["split"], row["id"], row["arm"]
            if type(i) is not int or not 0 <= i < len(splits[split]):
                raise ValueError(f"Invalid {split} puzzle ID in {path}")
            entry = puzzles[split][i]
            if (
                row["numbers"] != entry["numbers"]
                or row["target"] != entry["target"]
                or any(type(n) is not int for n in [*row["numbers"], row["target"]])
            ):
                raise ValueError(f"Generated {split} puzzle {i} disagrees with {path}")
            answers = row["responses"]
            grades = [grade(splits[split][i], answer) for answer in answers]
            if len(answers) != 4 or grades != row["grades"]:
                raise ValueError(
                    f"Invalid grades or draw count for {arm} {split} puzzle {i} in {path}"
                )
            entry["runs"][str(seed)][arm] = list(zip(answers, grades, strict=True))
    return {"seeds": seeds, "puzzles": puzzles}


def write_explorer(paths: list[Path], out: Path) -> Path:
    """Embed JSON safely in the template's application/json script element."""
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(MARKER) != 1 or out.resolve() == TEMPLATE.resolve():
        raise ValueError("Use a separate template with exactly one data placeholder")
    # ASCII encoding escapes U+2028 and U+2029. Escaping angle brackets also
    # prevents a model answer containing </script> from ending the data element.
    payload = json.dumps(_data(paths), ensure_ascii=True, separators=(",", ":"))
    payload = payload.translate(str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026"}))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace(MARKER, payload), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", metavar="RUN_DIR")
    parser.add_argument("--out", type=Path, required=True, help="Destination HTML file")
    args = parser.parse_args()
    try:
        print(write_explorer(args.paths, args.out))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
