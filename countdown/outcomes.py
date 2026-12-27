"""Compare SFT and SFT → GRPO using only the exported puzzles.csv."""

import argparse
import csv
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from .curves import COLORS, RULE, _node, _text
from .report import ARMS

MODELS = ("sft", "sft_grpo")


def _read(path: Path):
    scores = {arm: {} for arm in MODELS}
    puzzles = {}
    seeds = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            arm = row["arm"]
            if row["split"] != "test" or arm not in scores:
                continue
            seed, i = int(row["seed"]), int(row["id"])
            hits = int(row["correct"])
            if int(row["draws"]) != 4 or not 0 <= hits <= int(row.get("valid", 4)) <= 4:
                raise ValueError(
                    f"Expected 0–4 successes in four draws for {arm}, seed {seed}, ID {i}"
                )
            if (seed, i) in scores[arm]:
                raise ValueError(f"Duplicate observation for {arm}, seed {seed}, ID {i}")
            numbers = json.loads(row["numbers"])
            puzzle = numbers, int(row["target"])
            if (
                not isinstance(numbers, list)
                or len(numbers) != 3
                or any(type(n) is not int for n in numbers)
                or puzzles.setdefault(i, puzzle) != puzzle
            ):
                raise ValueError(f"Mismatched three-number puzzle at ID {i}")
            seeds.add(seed)
            scores[arm][seed, i] = hits
    n = len(seeds) * len(puzzles)
    if not n or any(len(obs) != n for obs in scores.values()):
        raise ValueError("Both methods need the same test puzzles for every seed")
    return scores, len(puzzles), sorted(seeds)


def _chart(path, caption, hist, rates, n):
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 1080 680",
        width="1080",
        height="680",
        role="img",
        attrib={"font-family": "system-ui, Helvetica, Arial, sans-serif"},
    )
    title = "Correct answers in four attempts"
    _node(svg, "title").text = title
    _node(svg, "desc").text = (
        caption
        + ". Group counts for zero to four correct answers. "
        + " ".join(
            f"{ARMS[a]} had " + ", ".join(str(hist[a][i]) for i in range(5)) + "." for a in MODELS
        )
    )
    _node(svg, "rect", width=1080, height=680, fill="white")
    _text(svg, 36, 50, title, 30, heading=True)
    _text(svg, 36, 80, caption, 17)
    _text(svg, 36, 116, "Share of groups", 16, heading=True)
    for x, arm in zip((765, 871), MODELS, strict=True):
        _node(svg, "rect", x=x, y=32, width=18, height=18, fill=COLORS[arm])
        _text(svg, x + 27, 48, ARMS[arm], 18, heading=True)

    # The vertical scale starts at zero and is shared by both methods.
    peak = max(max(h.values()) for h in hist.values()) / n
    tick = 5 if peak <= 0.30 else 10 if peak <= 0.60 else 20
    top = tick * math.ceil(100 * peak / tick)
    for percent in range(0, top + 1, tick):
        y = 399 - 251 * percent / top
        _text(svg, 75, y + 5, f"{percent}%", 15, anchor="end")
        _node(svg, "line", x1=88, x2=1043, y1=y, y2=y, stroke=RULE)
    for hits in range(5):
        center = 183 + hits * 191
        _text(svg, center, 427, f"{hits} correct", 18, heading=True, anchor="middle")
        for arm, offset in zip(MODELS, (-36, 36), strict=True):
            count = hist[arm][hits]
            share = count / n
            x, height = center + offset, 251 * 100 * share / top
            y = 399 - height
            bar = _node(svg, "rect", x=x - 32, y=y, width=64, height=height, fill=COLORS[arm])
            _node(bar, "title").text = f"{ARMS[arm]} · {hits} correct · {count}/{n} groups"
            _node(svg, "rect", x=x - 34, y=y - 27, width=68, height=23, fill="white")
            _text(svg, x, y - 10, f"{share:.1%}", 17, heading=True, anchor="middle")

    columns = (
        (366, "Sampled accuracy", "Correct draws"),
        (636, "Pass@4", "Groups with ≥1 correct"),
        (915, "Four for four", "Groups with 4 correct"),
    )
    for y in (457, 527, 620):
        _node(svg, "line", x1=36, y1=y, x2=1043, y2=y, stroke=RULE)
    for j, (x, name, note) in enumerate(columns):
        _text(svg, x, 488, name, 19, heading=True, anchor="middle")
        _text(svg, x, 511, note, 16, anchor="middle")
        delta = rates["sft_grpo"][j] - rates["sft"][j]
        _text(svg, x, 652, f"{delta * 100:+.1f} pp", 19, heading=True, anchor="middle")
    for arm, y in zip(MODELS, (563, 602), strict=True):
        _node(svg, "rect", x=36, y=y - 15, width=16, height=16, fill=COLORS[arm])
        _text(svg, 64, y, ARMS[arm], 18, heading=True)
        for (x, _, _), rate in zip(columns, rates[arm], strict=True):
            _text(svg, x, y, f"{rate:.1%}", 20, anchor="middle")
    _text(svg, 36, 652, "Change after GRPO", 18, heading=True)
    ET.indent(svg)
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)


def write_outcomes(folder: Path) -> tuple[Path, Path]:
    """One matched group is a puzzle evaluated under the same seed in both arms."""
    scores, puzzles, seeds = _read(folder / "puzzles.csv")
    n = puzzles * len(seeds)
    hist = {arm: Counter(obs.values()) for arm, obs in scores.items()}
    counts = {arm: (sum(scores[arm].values()), n - h[0], h[4]) for arm, h in hist.items()}
    denominators = (4 * n, n, n)
    rates = {
        arm: [num / den for num, den in zip(nums, denominators, strict=True)]
        for arm, nums in counts.items()
    }
    caption = (
        f"Three-number test · {puzzles:,} {'puzzle' if puzzles == 1 else 'puzzles'} × {len(seeds)} "
        f"{'seed' if len(seeds) == 1 else 'seeds'} = {n:,} {'group' if n == 1 else 'groups'} "
        f"· {4 * n:,} draws per model"
    )
    svg, md = folder / "outcomes.svg", folder / "outcomes.md"
    _chart(svg, caption, hist, rates, n)

    a, b = (scores[arm] for arm in MODELS)
    overlap = Counter((a[key] > 0, b[key] > 0) for key in a)
    left, right = (hist[arm][4] for arm in MODELS)
    ratio = f"{right / left:.2f}×" if left else "undefined because SFT had no four-for-four groups"
    lines = [
        "# Four attempts on the three-number test",
        "",
        caption,
        "",
        "![Share of groups with zero to four correct answers](outcomes.svg)",
        "",
        (
            f"Each group pairs one puzzle with one seed ({', '.join(map(str, seeds))}). "
            "Accuracy gives credit for every correct answer. Pass@4 gives credit once per group, "
            "whether the model succeeds once or all four times."
        ),
        "",
        (
            f"Compared with SFT, SFT → GRPO recorded **{sum(b.values()) - sum(a.values()):+,}** "
            f"correct draws and **{overlap[False, True] - overlap[True, False]:+,}** "
            "groups solved at least once."
        ),
        "",
        "| Method | Sampled accuracy | Pass@4 | Four for four |",
        "|---|---:|---:|---:|",
    ]
    for arm in MODELS:
        cells = [
            f"{num:,}/{den:,} ({num / den:.1%})"
            for num, den in zip(counts[arm], denominators, strict=True)
        ]
        lines.append(f"| {ARMS[arm]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"The ratio of four-for-four rates (SFT → GRPO divided by SFT) is {ratio}.",
        "",
        "## Which groups had at least one correct answer?",
        "",
        "| SFT only | SFT → GRPO only | Both | Neither |",
        "|---:|---:|---:|---:|",
        f"| {overlap[True, False]} | {overlap[False, True]} | {overlap[True, True]} | {overlap[False, False]} |",
        "",
        "The chart shows changes in percentage points (pp) calculated before rounding.",
    ]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return svg, md


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        for path in write_outcomes(args.folder):
            print(path)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
