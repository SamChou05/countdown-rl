import csv
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from countdown.outcomes import write_outcomes


def rows():
    records = []
    for seed, arm, hits in [
        (7, "sft", [0, 1, 1, 4]),
        (7, "sft_grpo", [0, 0, 4, 4]),
        (17, "sft", [0, 1, 2, 1]),
        (17, "sft_grpo", [4, 0, 0, 4]),
    ]:
        for i, count in enumerate(hits):
            records.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "split": "test",
                    "id": i,
                    "numbers": f"[2,3,{7 + i}]",
                    "target": 23 + 3 * i,
                    "draws": 4,
                    "correct": count,
                    "valid": 4,
                }
            )
    return records


def save(folder, records):
    with (folder / "puzzles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def test_paired_outcomes_with_opposite_changes(tmp_path):
    data = rows()
    data += [data[0] | {"arm": "base"}, data[1] | {"split": "hard"}]
    save(tmp_path, data)
    svg, md = write_outcomes(tmp_path)
    report = md.read_text()
    assert "4 puzzles × 2 seeds = 8 groups" in report
    assert "| SFT | 10/32 (31.2%) | 6/8 (75.0%) | 1/8 (12.5%) |" in report
    assert "| SFT → GRPO | 16/32 (50.0%) | 4/8 (50.0%) | 4/8 (50.0%) |" in report
    assert "| 3 | 1 | 3 | 1 |" in report
    assert "4.00×" in report
    assert "**+6**" in report and "**-2**" in report
    chart = ET.parse(svg).getroot()
    labels = [t.text for t in chart.findall(".//{*}text")]
    assert "+18.8 pp" in labels and "-25.0 pp" in labels
    bars = [t.text for t in chart.findall(".//{*}rect/{*}title")]
    assert len(bars) == 10
    assert "SFT · 1 correct · 4/8 groups" in bars
    assert "SFT → GRPO · 3 correct · 0/8 groups" in bars
    original = svg.read_bytes()
    save(tmp_path, data[::-1])
    write_outcomes(tmp_path)
    assert svg.read_bytes() == original and md.read_text() == report


def test_cli_with_zero_four_for_four_baseline(tmp_path):
    save(tmp_path, [row | {"correct": 0} for row in rows()])
    subprocess.run(
        [sys.executable, "-m", "countdown.outcomes", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    report = (tmp_path / "outcomes.md").read_text()
    assert "undefined" in report and "| 0 | 0 | 0 | 8 |" in report
    assert "100.0%" in (tmp_path / "outcomes.svg").read_text()


@pytest.mark.parametrize("invalid", ["incomplete", "duplicate", "count", "k", "identity", "grid"])
def test_invalid_input(tmp_path, invalid):
    data = rows()
    if invalid == "incomplete":
        data.pop()
    elif invalid == "duplicate":
        data.append(data[0])
    elif invalid == "grid":
        # The same missing puzzle in both arms of one seed is still unbalanced.
        data = [r for r in data if not (r["seed"] == 7 and r["id"] == 0)]
    else:
        data[0].update(
            {"count": {"correct": 5}, "k": {"draws": 2}, "identity": {"target": 99}}[invalid]
        )
    save(tmp_path, data)
    with pytest.raises(ValueError):
        write_outcomes(tmp_path)
    assert not (tmp_path / "outcomes.svg").exists()
