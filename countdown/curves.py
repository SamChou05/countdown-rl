"""Draw training and validation curves from local logs with only the standard library."""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import fmean

from .report import ARMS

INK, MUTED, RULE = "#182537", "#506075", "#d9e1e8"
COLORS = {"base": "#626177", "sft": "#1767ac", "grpo": "#bd520e", "sft_grpo": "#00775d"}
PANELS = {
    "loss": ("SFT loss", "Cross-entropy per answer token"),
    "reward": ("Mean reward", "Fraction of correct draws, including skipped steps"),
    "mixed": ("Mixed groups", "Groups with both right and wrong answers"),
    "accuracy": ("Validation accuracy", "Correct draws at each sampled checkpoint"),
}


def _read(path: Path) -> list[dict]:
    """Ignore unfinished lines. A resumed run may repeat an earlier step."""
    checkpoints = {}
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    if row["arm"] in COLORS and isinstance(row["step"], int) and row["step"] >= 0:
                        checkpoints[row["arm"], row["step"]] = row
                except (ValueError, KeyError, TypeError):
                    continue
    return sorted(checkpoints.values(), key=lambda row: row["step"])


def _series(rows: list[dict], metric: str) -> dict:
    """Collect observed (step, value) pairs. Tied groups still contribute rewards."""
    result = defaultdict(list)
    for row in rows:
        arm = row["arm"]
        if metric == "accuracy":
            hits, n = row.get("correct"), row.get("total")
            if not (isinstance(hits, int) and isinstance(n, int) and n > 0 and 0 <= hits <= n):
                continue
            value = hits / n
        else:
            if arm == "base" or (arm == "sft") != (metric == "loss"):
                continue
            if metric == "loss" and row.get("skipped"):
                continue
            value = row.get(metric)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                continue
            if metric != "loss" and value > 1:
                continue
        result[arm].append((row["step"], value))
    return result


def _segments(points: list[tuple], width: int):
    """Bin contiguous training steps. Never average or draw across a gap."""
    # step minus position is constant over a run of consecutive integers.
    for _, run in groupby(enumerate(points), key=lambda p: p[1][0] - p[0]):
        segment = []
        for _, bucket in groupby(run, key=lambda p: (p[1][0] - 1) // width):
            steps, values = zip(*(p for _, p in bucket), strict=True)
            segment.append((steps[0], steps[-1], fmean(values)))
        yield segment


def _round_up(x: float) -> float:
    """Round an axis interval or bin width up to a readable multiple."""
    scale = 10 ** math.floor(math.log10(x))
    return next(scale * i for i in (1, 2, 2.5, 5, 10) if scale * i >= x)


def _node(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def _text(parent, x, y, label, size=14, *, heading=False, anchor="start"):
    node = _node(
        parent,
        "text",
        x=x,
        y=y,
        font_size=size,
        text_anchor=anchor,
        font_weight=600 if heading else 400,
        fill=INK if heading else MUTED,
    )
    node.text = label


def _dot(parent, arm, x, y, radius):
    group = _node(
        parent,
        "g",
        transform=f"translate({x:.2f},{y:.2f}) scale({radius})",
        fill=COLORS[arm],
        stroke="white",
        stroke_width=0.22,
    )
    if arm == "base":
        _node(group, "path", d="M0 -1.1 L1.2 0.9 L-1.2 0.9 Z")
    elif arm == "sft":
        _node(group, "circle", r=1.1)
    elif arm == "grpo":
        _node(group, "rect", x=-0.83, y=-0.83, width=1.66, height=1.66)
    else:
        _node(group, "path", d="M0 -1.2 L1.2 0 L0 1.2 L-1.2 0 Z")
    return group


def _panel(svg, x, y, metric, rows):
    title, description = PANELS[metric]
    series = _series(rows, metric)
    group = _node(svg, "g", id=metric, transform=f"translate({x},{y})")
    _text(group, 0, 0, title, 22, heading=True)
    checkpoints = metric == "accuracy"
    if checkpoints and series:
        sizes = {r["total"] for r in rows if isinstance(r.get("total"), int) and r["total"] > 0}
        if len(sizes) == 1:
            description = f"Fraction correct across {sizes.pop()} sampled answers per checkpoint"
    longest = max((len(points) for points in series.values()), default=0)
    width = 1 if checkpoints else math.ceil(_round_up(max(1, longest / 28)))
    if width > 1:
        description += f"  ·  {width}-step bins"
    _text(group, 0, 25, description, 15)
    if not series:
        _text(group, 255, 142, "No observations yet", 16, anchor="middle")
        return

    # Use the horizontal midpoint of each bin. Each arm has its own step counter.
    extent = max(1, max(points[-1][0] for points in series.values()))
    segments = {arm: list(_segments(points, width)) for arm, points in series.items()}
    peak = max(v for runs in segments.values() for run in runs for _, _, v in run)
    y_step = _round_up(max(0.01, peak / 4))

    def px(step):
        return 61 + 432 * step / extent

    def py(value):
        return 232 - 44 * value / y_step

    for i in range(5):
        value = i * y_step
        label = f"{value:g}" if metric == "loss" else f"{100 * value:g}%"
        _text(group, 48, py(value) + 5, label, anchor="end")
        _node(group, "line", x1=61, y1=py(value), x2=493, y2=py(value), stroke=RULE)
    tick = math.ceil(_round_up(max(1, extent / 5)))
    ticks = [step for step in range(0, extent, tick) if extent - step > 0.12 * extent]
    for step in [*ticks, extent]:
        _text(group, px(step), 258, str(step), anchor="middle")

    # Nest coincident marks so tied scores stay visible without shifting steps.
    ties = Counter((a, b, v) for runs in segments.values() for run in runs for a, b, v in run)
    for arm, color in COLORS.items():
        for run in segments.get(arm, []):
            marks = [(px((a + b) / 2), py(v)) for a, b, v in run]
            if not checkpoints and len(marks) > 1:
                _node(
                    group,
                    "polyline",
                    fill="none",
                    stroke=color,
                    stroke_width=2.4,
                    stroke_linejoin="round",
                    stroke_dasharray="8 4" if arm == "grpo" else "none",
                    points=" ".join(f"{u:.2f},{v:.2f}" for u, v in marks),
                )
            for (u, v), (start, end, value) in zip(marks, run, strict=True):
                ties[start, end, value] -= 1
                radius = (6 if checkpoints else 4.5) + ties[start, end, value] * 3
                mark = _dot(group, arm, u, v, radius)
                span = f"Steps {start}–{end}" if start != end else f"Step {start}"
                score = f"{value:.4g}" if metric == "loss" else f"{value:.2%}"
                _node(mark, "title").text = f"{ARMS[arm]} · {span} · {score}"


def write_curves(run_dir: Path) -> Path:
    """Write an SVG snapshot without importing the model or using the GPU."""
    train = _read(run_dir / "train.jsonl")
    validation = _read(run_dir / "validation.jsonl")
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 1160 800",
        width="1160",
        height="800",
        role="img",
        attrib={"font-family": "system-ui, Helvetica, Arial, sans-serif"},
    )
    _node(svg, "title").text = "Countdown learning curves"
    _node(svg, "desc").text = (
        "Supervised loss, mean reward, mixed reward groups and validation accuracy by step. "
        "Triangles mark the base model, circles SFT, squares GRPO and diamonds GRPO after SFT."
    )
    _node(svg, "rect", width=1160, height=800, fill="white")
    _text(svg, 40, 54, "Countdown learning curves", 29, heading=True)
    for x, arm in zip((620, 735, 845, 965), COLORS, strict=True):
        _dot(svg, arm, x, 46, 6)
        _text(svg, x + 16, 52, ARMS[arm], 16, heading=True)
    for y in (82, 410, 734):
        _node(svg, "line", x1=40, x2=1120, y1=y, y2=y, stroke=RULE)
    for i, metric in enumerate(PANELS):
        rows = validation if metric == "accuracy" else train
        _panel(svg, 40 + i % 2 * 560, 120 + i // 2 * 327, metric, rows)
    _text(
        svg,
        40,
        771,
        "Horizontal axes show steps within each training stage. Lines break at missing steps. "
        "Validation points show individual checkpoints.",
        15,
    )
    path = run_dir / "curves.svg"
    ET.indent(svg)
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error(f"Missing run directory {args.run_dir}")
    print(write_curves(args.run_dir))
