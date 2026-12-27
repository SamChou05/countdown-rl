import json
import xml.etree.ElementTree as ET

from countdown.curves import _segments, _series, write_curves


def save(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_bins_do_not_cross_gaps():
    points = [(1, 1), (2, 0), (4, 1), (5, 0), (6, 1), (7, 1), (8, 1)]
    assert list(_segments(points, width=4)) == [
        [(1, 2, 0.5)],
        [(4, 4, 1), (5, 8, 0.75)],
    ]


def test_skipped_groups_contribute_to_mean_reward_and_mixed_fraction():
    rows = [
        {"arm": "grpo", "step": 1, "mixed": False, "reward": 0, "skipped": True},
        {"arm": "grpo", "step": 2, "mixed": True, "reward": 0.5, "loss": 0.0},
        {"arm": "sft", "step": 1, "loss": 2.0},
        {"arm": "sft", "step": 2, "loss": None, "skipped": True},
    ]
    assert list(_segments(_series(rows, "reward")["grpo"], 2)) == [[(1, 2, 0.25)]]
    assert list(_segments(_series(rows, "mixed")["grpo"], 2)) == [[(1, 2, 0.5)]]
    assert _series(rows, "loss") == {"sft": [(1, 2.0)]}


def test_empty_run(tmp_path):
    path = write_curves(tmp_path)
    assert path == tmp_path / "curves.svg"
    assert path.read_text().count("No observations yet") == 4
    assert ET.parse(path).getroot().tag == "{http://www.w3.org/2000/svg}svg"


def test_resume_and_partial_records(tmp_path):
    train = tmp_path / "train.jsonl"
    save(
        train,
        [
            {"arm": "sft", "step": 4, "loss": 1.25},
            {"arm": "sft", "step": 1, "loss": 2.0},
            {"arm": "sft", "step": 1, "loss": 1.75},
            {"arm": "sft", "step": 2, "loss": 1.5},
            {"arm": "grpo", "step": 3, "reward": float("nan"), "mixed": None},
        ],
    )
    with train.open("ab") as stream:
        stream.write(b'{"arm":')
    chart = ET.parse(write_curves(tmp_path)).getroot()
    lines = chart.findall(".//{*}polyline")
    assert len(lines) == 1
    assert len(lines[0].get("points").split()) == 2
    labels = [t.text for t in chart.findall(".//{*}title")]
    assert "SFT · Step 1 · 1.75" in labels
    assert "SFT · Step 1 · 2" not in labels
    assert "SFT · Step 4 · 1.25" in labels


def test_checkpoint_rate_uses_all_draws_and_no_interpolation(tmp_path):
    save(
        tmp_path / "validation.jsonl",
        [
            {"arm": "base", "step": 0, "correct": 0, "valid": 1, "total": 10},
            {"arm": "sft", "step": 1, "correct": 2, "valid": 4, "total": 10},
            {"arm": "grpo", "step": 1, "correct": 1, "valid": 2, "total": 10},
            {"arm": "grpo", "step": 2, "correct": 0, "valid": 0, "total": 0},
            {"arm": "grpo", "step": 3, "correct": 4, "valid": 8, "total": 10},
            {"arm": "sft_grpo", "step": 3, "correct": 4, "valid": 6, "total": 10},
        ],
    )
    chart = ET.parse(write_curves(tmp_path)).getroot()
    panel = chart.find(".//{*}g[@id='accuracy']")
    assert not panel.findall(".//{*}polyline")
    assert "10 sampled answers per checkpoint" in "".join(panel.itertext())
    labels = [t.text for t in panel.findall(".//{*}title")]
    assert labels == [
        "Base · Step 0 · 0.00%",
        "SFT · Step 1 · 20.00%",
        "GRPO · Step 1 · 10.00%",
        "GRPO · Step 3 · 40.00%",
        "SFT → GRPO · Step 3 · 40.00%",
    ]
