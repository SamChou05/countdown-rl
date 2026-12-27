"""The patch parser edits a snapshot only when every path and hunk matches."""

import pytest

from prlab.patches import apply_patch, make_patch

PATH = "pkg/core.py"
HEADER = f"--- a/{PATH}\n+++ b/{PATH}\n"
FILES = {PATH: "one\ntwo\nthree\n"}
EDIT = HEADER + "@@ -2 +2 @@\n-two\n+new\n"


def test_generated_multi_hunk_and_multi_file_patch():
    before = "".join(f"line {n}\n" for n in range(20))
    after = before.replace("line 1\n", "first\nsecond\n").replace("line 18\n", "")
    patch = make_patch(PATH, before, after)
    assert patch.count("\n@@ ") == 2
    files = {PATH: before, "pkg/next.py": "old\n", "pkg/other.py": "unchanged\n"}
    second = make_patch("pkg/next.py", "old\n", "new\n")
    git_header = f"diff --git a/{PATH} b/{PATH}\nindex abc..def 100644\n"
    assert apply_patch(files, git_header + patch + second) == {
        PATH: after,
        "pkg/next.py": "new\n",
        "pkg/other.py": "unchanged\n",
    }
    assert files[PATH] == before and files["pkg/next.py"] == "old\n"


def test_zero_length_ranges_at_start_middle_and_end():
    patch = (
        HEADER
        + "@@ -0,0 +1 @@\n+zero\n"
        + "@@ -2 +2,0 @@ section\n-two\n"
        + "@@ -3,0 +4 @@\n+four\n"
    )
    assert apply_patch(FILES, patch) == {PATH: "zero\none\nthree\nfour\n"}


def test_hunk_contents_can_look_like_headers():
    before = "-- old\n\n"
    after = "++ new\n@@ section\n\n"
    assert apply_patch({PATH: before}, make_patch(PATH, before, after)) == {PATH: after}


@pytest.mark.parametrize("before, after", [("one", "two\n"), ("one\n", "two")])
def test_make_patch_requires_final_newlines(before, after):
    with pytest.raises(ValueError, match="newline"):
        make_patch(PATH, before, after)


@pytest.mark.parametrize(
    "patch",
    [
        "",
        EDIT.rstrip("\n"),
        EDIT.replace("new", "nul\x00byte"),
        EDIT.replace(PATH, "tests/test_core.py"),
        EDIT.replace(PATH, "../pkg/core.py"),
        EDIT.replace(PATH, "pkg/new.py"),
        EDIT.replace(f"--- a/{PATH}", "--- /dev/null"),
        EDIT.replace(f"+++ b/{PATH}", "+++ b/pkg/rename.py"),
        "diff --git a/other.py b/other.py\n" + EDIT,
        "diff --git a/pkg/core.py b/pkg/core.py\nold mode 100644\nnew mode 100755\n" + EDIT,
        EDIT + EDIT,
        HEADER,
        EDIT + "trailing junk\n",
    ],
)
def test_reject_invalid_framing_or_paths(patch):
    with pytest.raises(ValueError):
        apply_patch(FILES, patch)


def test_limit_is_in_bytes():
    patch = EDIT.replace("new", "é" * 65536)
    assert len(patch) < 128 * 1024
    with pytest.raises(ValueError, match="128"):
        apply_patch(FILES, patch)


@pytest.mark.parametrize(
    "hunk",
    [
        "@@ -0 +1 @@\n-one\n+new\n",  # Invalid nonempty old range.
        "@@ -4 +4 @@\n-four\n+new\n",  # Beyond EOF.
        "@@ -2 +1 @@\n-two\n+new\n",  # Inconsistent new offset.
        "@@ -2 +2 @@\n-one\n+new\n",  # No fuzzy matching.
        "@@ -1,2 +1,2 @@\n wrong context\n-two\n+new\n",
        "@@ -1,2 +1,2 @@\n one\n-two\n",  # Truncated replacement.
        "@@ -1 +1 @@\n-one\n-two\n+new\n",  # More deletes than declared.
        "@@ -1 +1 @@\n?one\n+new\n",
        "@@ -1 +1 @@\n one\n",  # Unchanged.
        "@@ -1 +1 @@\n-one\n+new\n@@ -1 +1 @@\n-one\n+again\n",
        "@@ -1 +1,2 @@\n one\n+extra\n@@ -3 +3 @@\n-three\n+last\n",
    ],
)
def test_reject_malformed_or_noop_hunks(hunk):
    with pytest.raises(ValueError):
        apply_patch(FILES, HEADER + hunk)


def test_invalid_second_file_leaves_first_unchanged():
    files = {**FILES, "pkg/other.py": "other\n"}
    with pytest.raises(ValueError, match="context"):
        apply_patch(files, EDIT + EDIT.replace(PATH, "pkg/other.py"))
    assert files == {**FILES, "pkg/other.py": "other\n"}
