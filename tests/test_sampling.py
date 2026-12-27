import json

import pytest

from countdown import sampling
from countdown.puzzles import Puzzle


def test_pass_at_four_subsets():
    p = Puzzle((3, 7, 2), 23, "3*7+2")
    a, b, c, v, d = sampling.metrics(p, [p.solution] + ["3+7+2", "3 + 7 + 2"] + ["23"] * 13)
    assert (a, b, c, v, d) == (1 / 16, 4 / 16, 1, 3 / 16, 2)
    assert sampling.metrics(p, ["wrong"] * 16) == (0, 0, 0, 0, 0)
    assert sampling.metrics(p, [p.solution] * 16) == (1, 1, 1, 1, 1)
    with pytest.raises(ValueError):
        sampling.metrics(p, ["7"])


def test_regrade_and_reject_duplicate(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sampling, "_load", lambda sources: ({7: {}}, [("test", 0, (3, 7, 2), 23)], 4, 42)
    )
    (tmp_path / "config.json").write_text('{"seed": 7}')
    dest = tmp_path / "seed-7"
    dest.mkdir()
    for arm in sampling.POLICIES:
        path = dest / f"{arm}.jsonl"
        with path.open("w") as stream:
            for temp in sampling.TEMPERATURES:
                line = (
                    json.dumps(
                        {
                            "arm": arm,
                            "temperature": temp,
                            "seed": 7,
                            "numbers": [3, 7, 2],
                            "id": 0,
                            "target": 23,
                            "responses": ["7*3+2"] * 16,
                        }
                    )
                    + "\n"
                )
                stream.write(line)
    report = sampling.summary([tmp_path], tmp_path, report_only=True)
    assert report.count("100.0%") == 32
    with path.open("a") as f:
        f.write(line)
    with pytest.raises(ValueError, match="duplicate"):
        sampling.summary([tmp_path], tmp_path, report_only=True)
