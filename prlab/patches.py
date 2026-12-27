"""Exact-context unified diffs. Apply only to existing files in an in-memory snapshot."""

import difflib
import re

HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*")


def make_patch(path: str, before: str, after: str) -> str:
    if not before.endswith("\n") or not after.endswith("\n"):
        raise ValueError("files must have a final newline")
    return "".join(
        difflib.unified_diff(
            before.splitlines(True), after.splitlines(True), f"a/{path}", f"b/{path}"
        )
    )


def apply_patch(files: dict[str, str], patch: str) -> dict[str, str]:
    """No git, shell, fuzzy offsets, creates, renames, modes, binary or test edits."""
    if not patch or len(patch.encode()) > 128 * 1024 or "\x00" in patch or not patch.endswith("\n"):
        raise ValueError("expected a newline-terminated text patch of at most 128 KiB")
    lines = patch.splitlines(keepends=True)
    result = dict(files)
    touched = set()
    i = 0
    while i < len(lines):
        header = None
        if lines[i].startswith("diff --git "):
            header = lines[i]
            i += 1
            if i < len(lines) and lines[i].startswith("index "):
                i += 1
        if i + 1 >= len(lines) or not lines[i].startswith("--- a/"):
            raise ValueError("expected --- a/path and +++ b/path")
        path = lines[i][6:-1]
        if (
            path not in files
            or path in touched
            or lines[i + 1] != f"+++ b/{path}\n"
            or (header and header != f"diff --git a/{path} b/{path}\n")
        ):
            raise ValueError("patch must edit existing source paths once each")
        i += 2
        touched.add(path)
        old = files[path].splitlines(True)
        out = []
        pos = 0
        hunks = 0
        while i < len(lines) and (match := HUNK.fullmatch(lines[i].rstrip("\n"))):
            hunks += 1
            start, n_old, new_start, n_new = (int(v or 1) for v in match.groups())
            offset = start - int(n_old > 0)
            if not pos <= offset <= len(old):
                raise ValueError("invalid or overlapping hunks")
            out.extend(old[pos:offset])
            if new_start - int(n_new > 0) != len(out):
                raise ValueError("new hunk offset does not match")
            pos = offset
            i += 1
            while n_old or n_new:
                if i >= len(lines) or lines[i][0] not in " +-":
                    raise ValueError("invalid hunk")
                op, text = lines[i][0], lines[i][1:]
                if op != "+":
                    if pos >= len(old) or old[pos] != text:
                        raise ValueError("patch context mismatch")
                    n_old -= 1
                    pos += 1
                if op != "-":
                    out.append(text)
                    n_new -= 1
                if min(n_old, n_new) < 0:
                    raise ValueError("incorrect hunk length")
                i += 1
        if not hunks:
            raise ValueError("missing hunk")
        result[path] = "".join(out + old[pos:])
    if result == files:
        raise ValueError("patch has no effect")
    return result
