import json
import sys

import pytest

from countdown import explore
from countdown.puzzles import grade, make_splits
from countdown.report import ARMS, SPLITS

UNUSUAL = '</sCrIpT><!-- <script> & "quotes" \n\u2028\u2029 🧩'
OPEN = '<script type="application/json">'
CLOSE = "</script>"


@pytest.fixture
def template(tmp_path, monkeypatch):
    path = tmp_path / "template.html"
    path.write_text(OPEN + "__COUNTDOWN_DATA__" + CLOSE, encoding="utf-8")
    monkeypatch.setattr(explore, "TEMPLATE", path)
    return path


def save(folder, rows):
    (folder / "eval.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def run(tmp, seed, k=4):
    folder = tmp / f"seed-{seed}"
    folder.mkdir()
    cfg = {
        "seed": seed,
        "data_seed": 42,
        "val_size": 1,
        "test_size": 2,
        "hard_size": 1,
        "eval_k": k,
    }
    (folder / "config.json").write_text(json.dumps(cfg))
    (folder / "train.jsonl").write_text("not an evaluation record")
    puzzles = make_splits(42, 0, 1, 2, 1)
    rows = []
    for arm in ARMS:
        for split in SPLITS:
            for i, p in enumerate(puzzles[split]):
                responses = [p.solution, "0", UNUSUAL, f"{seed}-{arm}"][:k]
                rows.append(
                    {
                        "arm": arm,
                        "split": split,
                        "id": i,
                        "numbers": p.numbers,
                        "target": p.target,
                        "responses": responses,
                        "grades": [grade(p, text) for text in responses],
                    }
                )
    save(folder, reversed(rows))
    return folder


def test_export_round_trip_and_script_safety(template, tmp_path, monkeypatch, capsys):
    a, b = run(tmp_path, 17), run(tmp_path, 7)
    out = tmp_path / "local" / "index.html"
    monkeypatch.setattr(sys, "argv", ["countdown.explore", str(a), str(b), "--out", str(out)])
    explore.main()
    assert capsys.readouterr().out.strip() == str(out)
    html = out.read_text()
    assert html.startswith(OPEN) and html.endswith(CLOSE)
    payload = html[len(OPEN) : -len(CLOSE)]
    assert not any(ch in payload for ch in "<>&\u2028\u2029")
    data = json.loads(payload)
    assert data["seeds"] == [7, 17]
    assert list(data["puzzles"]) == ["test", "hard", "val"]
    assert [item["id"] for item in data["puzzles"]["test"]] == [0, 1]
    original = make_splits(42, 0, 1, 2, 1)
    for split, entries in data["puzzles"].items():
        for entry, p in zip(entries, original[split], strict=True):
            assert entry["numbers"] == list(p.numbers)
            assert (entry["solution"], entry["target"]) == (p.solution, p.target)
            assert list(entry["runs"]) == ["7", "17"]
            for seed, arms in entry["runs"].items():
                assert list(arms) == list(ARMS)
                for arm, samples in arms.items():
                    assert samples == [
                        [p.solution, "correct"],
                        ["0", "numbers"],
                        [UNUSUAL, "format"],
                        [f"{seed}-{arm}", "format"],
                    ]
    assert explore.write_explorer([b, a], out).read_text() == html


@pytest.mark.parametrize("error", ["grade", "id", "puzzle", "missing", "duplicate", "draws"])
def test_refuse_bad_evaluations(template, tmp_path, error):
    folder = run(tmp_path, 7, k=2 if error == "draws" else 4)
    rows = [json.loads(line) for line in (folder / "eval.jsonl").read_text().splitlines()]
    if error == "grade":
        rows[0]["grades"][0] = "wrong"
    elif error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows.append(rows[0])
    elif error in ("id", "puzzle"):
        # All four arms agree with one another but disagree with the generator.
        for row in rows:
            if row["split"] == "val":
                row["id" if error == "id" else "target"] = -1
    save(folder, rows)
    out = tmp_path / "result.html"
    with pytest.raises(ValueError):
        explore.write_explorer([folder], out)
    assert not out.exists()


@pytest.mark.parametrize("n", [0, 2])
def test_placeholder_must_be_unique(template, tmp_path, n):
    template.write_text("__COUNTDOWN_DATA__" * n)
    with pytest.raises(ValueError, match="placeholder"):
        explore.write_explorer([], tmp_path / "result.html")
