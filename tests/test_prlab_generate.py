import json

import pytest

from prlab import generate
from prlab.patches import apply_patch


@pytest.fixture
def public(tmp_path):
    root = tmp_path / "public"
    (root / "pkg").mkdir(parents=True)
    (root / "problem.json").write_text(
        json.dumps({"description": "Handle empty input", "package": "pkg"})
    )
    (root / "pkg/mod.py").write_text(
        '''raise AssertionError("source must never run")

class Example:
    @staticmethod
    def first(items):
        """Keep this docstring."""
        return items[0]

def untouched():
    return 1
'''
    )
    return root


def test_public_method_proposal_is_local_and_unique(public, monkeypatch):
    def sample(description, function, seed, count):
        assert description == "Handle empty input"
        assert (seed, count) == (91, 3)
        assert function.startswith("def first(items):")
        assert "untouched" not in function
        good = '''Here is a solution.
```python
def first(items):
    """Do not copy this."""
    if items:
        return items[0]
    return None
```
'''
        return [good, good, function]

    monkeypatch.setattr(generate, "_sample", sample)
    before = (public / "pkg/mod.py").read_text()
    (patch,) = generate.propose(public, "pkg/mod.py:Example.first", seed=91, count=3)
    after = apply_patch({"pkg/mod.py": before}, patch)
    assert after["pkg/mod.py"] == before.replace(
        "return items[0]", "if items:\n            return items[0]\n        return None"
    )
    assert (public / "pkg/mod.py").read_text() == before


def test_rejects_bad_completions_and_no_ops(public, monkeypatch):
    monkeypatch.setattr(
        generate,
        "_sample",
        lambda *_: [
            "def untouched():\n    return 1  # unchanged",
            "def untouched():\n    return ???",
            "def different():\n    return 2",
            "def untouched(x):\n    return x",
            "def untouched():\n    return 2\nraise Exception()",
            "def untouched():\n    'only a docstring'",
            "no code at all",
        ],
    )
    assert generate.propose(public, "pkg/mod.py:untouched", count=7) == []


@pytest.mark.parametrize(
    "target",
    [
        "/pkg/mod.py:untouched",
        "pkg/../tests/test.py:f",
        "tests/test.py:f",
        "pkg/mod.py:Example",
        "pkg/mod.py:first",
        "pkg/mod.py:Example.first()",
        "pkg/mod.py:missing",
        "pkg/mod.py",
    ],
)
def test_bad_target_rejected_before_sampling(public, target, monkeypatch):
    monkeypatch.setattr(generate, "_sample", lambda *_: pytest.fail("sampled invalid input"))
    with pytest.raises(ValueError):
        generate.propose(public, target)


def test_reject_link_or_large_source(public):
    (public / "pkg/link.py").symlink_to(public / "pkg/mod.py")
    (public / "pkg/big.py").write_bytes(b" " * (512 * 1024 + 1))
    for path in ("link", "big"):
        with pytest.raises(ValueError, match="regular"):
            generate.propose(public, f"pkg/{path}.py:untouched")


def test_prefilled_body_preserves_existing_signature(public):
    fn = generate.prepare(public, "pkg/mod.py:Example.first", brief="Return None for no items.")
    assert fn.description.endswith("Return None for no items.")
    assert generate.prefill(fn.function) == "```python\ndef first(items):\n"
    patch = fn.patch("    if not items:\n        return None\n    return items[0]\n```")
    after = apply_patch({fn.path: fn.before}, patch)
    assert after[fn.path] == fn.before.replace(
        "return items[0]", "if not items:\n            return None\n        return items[0]"
    )
