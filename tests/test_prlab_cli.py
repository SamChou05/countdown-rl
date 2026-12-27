import json
from types import SimpleNamespace

import pytest

from prlab import __main__ as cli
from prlab import pilot
from prlab.tasks import Grade


def test_pilot_manifest_complete_and_unique():
    manifest = json.loads(cli.PINS.read_text())
    numbers = [pin["number"] for pin in manifest["pins"]]
    assert manifest["repo"] == pilot.REPO
    assert manifest["package"] == pilot.PACKAGE
    assert len(numbers) == len(set(numbers))
    assert set(pilot.EXERCISES) <= set(numbers)
    for pin in manifest["pins"]:
        assert all(len(pin[key]) == 40 for key in ("base_sha", "fixed_sha"))
        assert pin["base_sha"] != pin["fixed_sha"]


def test_discovery_does_not_fetch_or_run_pr(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.Miner, "discover", lambda self, page: [page, 2])
    assert cli.main(["--root", str(tmp_path), "discover", "--page", "9", "--limit", "1"]) == 0
    assert capsys.readouterr().out.strip() == f"https://github.com/{pilot.REPO}/pull/9"


def test_mismatched_pins_fail_before_tests(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.Miner, "fetch", lambda *_: SimpleNamespace(base_sha="x", fixed_sha="y"))
    monkeypatch.setattr(cli, "qualify", lambda *_: pytest.fail("tested wrong version"))
    with pytest.raises(ValueError, match="pins"):
        cli.main(["--root", str(tmp_path), "mine", "--pilot"])


@pytest.mark.parametrize("passed", [True, False])
def test_grade_returns_machine_readable_result(tmp_path, monkeypatch, passed, capsys):
    meta = {"repo": pilot.REPO, "package": pilot.PACKAGE, "number": 9}
    monkeypatch.setattr(cli, "verified", lambda _: meta)
    patch = tmp_path / "edit.patch"
    patch.write_text("change")

    def evaluate(task, text):
        assert text == "change"
        assert task == tmp_path / "tasks" / pilot.REPO / "9"
        return Grade(passed, "reason")

    monkeypatch.setattr(cli, "evaluate", evaluate)
    assert cli.main(["--root", str(tmp_path), "grade", "9", "--patch", str(patch)]) == int(
        not passed
    )
    assert json.loads(capsys.readouterr().out)["passed"] == passed


def test_refuse_output_clobber(tmp_path):
    sentinel = tmp_path / "existing"
    sentinel.write_text("keep")
    with pytest.raises(ValueError, match="empty output folder"):
        cli.main(["train", "--out", str(tmp_path)])
    assert sentinel.read_text() == "keep"
