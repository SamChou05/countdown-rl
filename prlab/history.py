"""Discover public PRs with a bare Git history, then verify them against GitHub.

Only sync() and first fetch() use the network. Discovery timestamps come from the
committer. The final PullRequest uses the API's title and merge timestamp. The
directory pr.base.parent is disposable once qualification has completed.
"""

import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import miner
from .miner import MiningError, PullRequest, SkipPR

_DEPTH = 5000
_MAX_REPO_KIB = 256 * 1024
_MERGE = re.compile(r"Merge pull request #([1-9][0-9]{0,9})\b")
_SQUASH = re.compile(r"\(#([1-9][0-9]{0,9})\)\s*$")


@dataclass(frozen=True)
class Candidate:
    number: int
    title: str
    base_sha: str
    fixed_sha: str
    merged_at: str
    sources: tuple[str, ...]
    tests: tuple[str, ...]


def _git(cwd: Path, *args: str, data: bytes = b"") -> bytes:
    # No inherited Git config, credentials, hooks, user filters or local transports.
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ALLOW_PROTOCOL": "https",
        "LC_ALL": "C",
    }
    command = [
        "git",
        "--no-replace-objects",
        "-c",
        f"core.hooksPath={os.devnull}",
        "-c",
        "credential.helper=",
        "-c",
        "http.followRedirects=false",
        "-c",
        "fetch.fsckObjects=true",
        *args,
    ]
    try:
        with tempfile.TemporaryFile() as output:
            subprocess.run(
                command,
                cwd=cwd,
                env=env,
                input=data,
                stdout=output,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=120,
            )
            if output.tell() > 32 * 1024 * 1024:
                raise MiningError(f"git {args[0]} exceeds output limit")
            output.seek(0)
            return output.read()
    except (OSError, subprocess.SubprocessError) as exc:
        raise MiningError(f"git {args[0]} failed in {cwd} ({type(exc).__name__})") from None


class History:
    """source_dir is a prefix, e.g. 'src' for src/mypackage. tests_dir is repo-relative."""

    def __init__(
        self, root: Path, repo: str, package: str, *, source_dir: str = "", tests_dir: str = "tests"
    ):
        self.repo = repo
        self.package = package
        self._miner = miner.Miner(Path(root) / "history", repo, package)
        self.git = self._miner.cache.parent / "git"
        self.sources = f"{source_dir}/{package}" if source_dir else package
        self.tests = tests_dir
        for prefix in (self.sources, self.tests):
            if not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", p) for p in prefix.split("/")):
                raise ValueError("Expected relative source and test directories")
        if self.sources == tests_dir or self.sources.startswith(tests_dir + "/"):
            raise ValueError("Source directory must be distinct from tests")
        layout = hashlib.sha256(f"{self.sources}\0{self.tests}".encode()).hexdigest()[:16]
        self.cache = self.git.parent / "snapshots" / package / layout

    def sync(self) -> None:
        """Fetch only public default-branch history, capped by reported size and depth."""
        project = miner._api(f"repos/{self.repo}")
        try:
            if not self._miner._public({"base": {"repo": project}}):
                raise SkipPR("Expected the requested public repository")
            if not 0 < project["size"] <= _MAX_REPO_KIB:
                raise SkipPR("Repository outside size limit")
            if self.git.is_symlink():
                raise MiningError("Unsafe bare repository")
            if not self.git.exists():
                self.git.mkdir(parents=True)
                _git(self.git, "init", "--bare", "--template=", "--initial-branch=prlab")
            if _git(self.git, "rev-parse", "--is-bare-repository").strip() != b"true":
                raise MiningError("Expected a bare repository")
            _git(
                self.git,
                "fetch",
                "--no-tags",
                "--no-recurse-submodules",
                "--no-auto-maintenance",
                "--no-write-fetch-head",
                f"--depth={_DEPTH}",
                f"https://github.com/{self.repo}.git",
                "+HEAD:refs/heads/prlab",
            )
            _git(self.git, "symbolic-ref", "HEAD", "refs/heads/prlab")
        except SkipPR:
            raise
        except (KeyError, TypeError, OSError, ValueError) as exc:
            raise MiningError(f"Cannot sync {self.repo} ({type(exc).__name__})") from None

    def _normalize(self, name: str) -> str | None:
        if not name.endswith(".py"):
            return None
        if name.startswith(self.tests + "/"):
            result = "tests/" + name[len(self.tests) + 1 :]
        elif name.startswith(self.sources + "/"):
            result = self.package + "/" + name[len(self.sources) + 1 :]
        else:
            raise SkipPR("Python change outside package and tests")
        if not all(p.isascii() and p.isidentifier() for p in result[:-3].split("/")):
            raise SkipPR("Unsafe Python path")
        return result

    def _changes(self, files: list[dict]) -> dict:
        normalized = []
        for file in files:
            name = file["filename"]
            if file.get("previous_filename", "").endswith(".py"):
                raise SkipPR("Python rename")
            path = self._normalize(name)
            if path is not None:
                if miner._SENSITIVE.search(name.replace("_", " ")):
                    raise SkipPR("Sensitive file change")
                normalized.append({**file, "filename": path})
        return miner._changes(normalized, self.package)

    def discover(self, limit: int = 1000) -> list[Candidate]:
        """Read at most 5000 first-parent commits. Candidates remain unverified."""
        if type(limit) is not int or limit < 1:
            raise ValueError("Expected a positive candidate limit")
        log = _git(
            self.git,
            "log",
            "--first-parent",
            "--diff-merges=first-parent",
            "--no-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--name-status",
            "-z",
            f"--max-count={_DEPTH}",
            "--format=%x00%H %P%x00%ct%x00!%B",
            "HEAD",
        )
        # NULs cannot occur in Git paths. The ! ensures even empty messages
        # remain non-empty fields, leaving double NUL as a record boundary.
        result = []
        seen = set()
        for raw in log[1:].rstrip(b"\0").split(b"\0\0"):
            try:
                ids, stamp, message, *fields = raw.decode().split("\0")
                parents = ids.split()
                if len(parents) not in (2, 3) or not fields or len(fields) > 200:
                    continue
                subject, _, body = message[1:].partition("\n")
                match = _MERGE.match(subject) if len(parents) == 3 else _SQUASH.search(subject)
                if not match:
                    continue
                number = int(match[1])
                title = (
                    (body.strip().partition("\n")[0] or subject)
                    if len(parents) == 3
                    else subject[: match.start()].strip()
                )
                if number in seen or miner._excluded({"title": title, "body": message}):
                    continue
                files = [
                    {
                        "filename": name,
                        "status": {"A": "added", "M": "modified"}.get(status.strip()),
                        "additions": 0,
                        "deletions": 0,
                    }
                    for status, name in zip(fields[::2], fields[1::2], strict=True)
                    if name.endswith(".py")
                ]
                self._changes(files)
                names = [f["filename"] for f in files]
                tests = tuple(n for n in names if n.startswith(self.tests + "/"))
                sources = tuple(n for n in names if n not in tests)
                when = datetime.fromtimestamp(int(stamp), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                result.append(
                    Candidate(number, title, parents[1], parents[0], when, sources, tests)
                )
                seen.add(number)
                if len(result) == limit:
                    break
            except (SkipPR, UnicodeDecodeError, OverflowError):
                continue
        return result

    def _snapshot(self, sha: str, dest: Path) -> dict[str, str]:
        listing = _git(self.git, "ls-tree", "-rlz", sha, "--", self.sources + "/", self.tests + "/")
        blobs = {}
        total = 0
        for entry in listing.split(b"\0"):
            if not entry.endswith(b".py"):
                continue
            info, name = entry.split(b"\t", 1)
            mode, kind, oid, size = info.split()
            path = self._normalize(name.decode())
            if mode not in (b"100644", b"100755") or kind != b"blob" or path in blobs:
                raise SkipPR("Unsafe or duplicate Git file")
            total += int(size)
            if (
                int(size) > miner._MAX_FILE
                or total > miner._MAX_DOWNLOAD
                or len(blobs) >= miner._MAX_FILES
            ):
                raise SkipPR("Python snapshot exceeds size limit")
            blobs[path] = (oid, int(size))
        if not any(name.startswith("tests/") for name in blobs):
            raise SkipPR("Missing tests")
        request = b"".join(oid + b"\n" for oid, _ in blobs.values())
        stream = io.BytesIO(_git(self.git, "cat-file", "--batch", data=request))
        hashes = {}
        for name, (oid, size) in blobs.items():
            if stream.readline().split() != [oid, b"blob", str(size).encode()]:
                raise MiningError("Incorrect Git object")
            data = stream.read(size)
            if len(data) != size or stream.read(1) != b"\n":
                raise MiningError("Incomplete Git object")
            path = dest / name
            if path.exists():
                raise SkipPR("Duplicate path")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        return hashes

    def _collect(self, c: Candidate, staging: Path) -> None:
        endpoint = f"repos/{self.repo}/pulls/{c.number}"
        pr = miner._api(endpoint)
        if pr["number"] != c.number or not self._miner._public(pr):
            raise SkipPR("Expected the requested public PR")
        if pr["merged"] is not True or not pr["merged_at"] or pr["merge_commit_sha"] != c.fixed_sha:
            raise SkipPR("PR does not match merge commit")
        if miner._excluded(pr) or not 1 <= pr["changed_files"] <= 100:
            raise SkipPR("Ineligible PR topic or number of files")
        ids = _git(self.git, "rev-list", "--parents", "-n1", c.fixed_sha).decode().split()
        if len(ids) not in (2, 3) or ids[:2] != [c.fixed_sha, c.base_sha]:
            raise SkipPR("Invalid merge or first parent")
        if len(ids) == 3 and ids[2] != pr["head"]["sha"]:
            raise SkipPR("PR head does not match second parent")
        files = miner._api(f"{endpoint}/files?per_page=100")
        if len(files) != pr["changed_files"]:
            raise MiningError("Incomplete GitHub PR file list")
        changes = self._changes(files)
        if len(ids) == 2:
            diff = _git(
                self.git,
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--numstat",
                "-z",
                c.base_sha,
                c.fixed_sha,
                "--",
            )
            counts = {}
            for entry in diff.split(b"\0"):
                if entry.endswith(b".py"):
                    added, deleted, name = entry.decode().split("\t", 2)
                    if "-" in (added, deleted):
                        raise SkipPR("Binary Python diff")
                    counts[self._normalize(name)] = int(added), int(deleted)
            if counts != {name: row[1:] for name, row in changes.items()}:
                raise SkipPR("Possible partial rebase")
        base = self._snapshot(c.base_sha, staging / "base")
        fixed = self._snapshot(c.fixed_sha, staging / "fixed")
        actual = {
            name: "modified" if name in base else "added"
            for name in fixed
            if base.get(name) != fixed[name]
        }
        if base.keys() - fixed.keys() or actual != {k: v[0] for k, v in changes.items()}:
            raise SkipPR("Snapshots do not match PR changes")
        metadata = {
            "title": pr["title"],
            "merged_at": pr["merged_at"],
            "base_sha": c.base_sha,
            "fixed_sha": c.fixed_sha,
            "license": (pr["base"]["repo"].get("license") or {}).get("spdx_id") or "NOASSERTION",
        }
        (staging / "record.json").write_text(
            json.dumps({"metadata": metadata, "base": base, "fixed": fixed})
        )

    def fetch(self, candidate: Candidate) -> PullRequest:
        """Pin a merged PR. SkipPR means ineligible, MiningError means a failed read."""
        c = candidate
        if (
            type(c.number) is not int
            or c.number < 1
            or not all(miner._SHA.fullmatch(sha) for sha in (c.base_sha, c.fixed_sha))
        ):
            raise ValueError("Invalid candidate")
        folder = self.cache / str(c.number)
        try:
            if not folder.exists():
                self.cache.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=self.cache) as tmp:
                    staging = Path(tmp)
                    self._collect(c, staging)
                    staging.rename(folder)
            record = json.loads((folder / "record.json").read_text())
            meta = record["metadata"]
            if (c.base_sha, c.fixed_sha) != (meta["base_sha"], meta["fixed_sha"]):
                raise MiningError("Cached revisions differ from candidate")
            for label in ("base", "fixed"):
                miner._check_snapshot(folder / label, record[label])
            return PullRequest(
                repo=self.repo,
                package=self.package,
                number=c.number,
                base=folder / "base",
                fixed=folder / "fixed",
                url=f"https://github.com/{self.repo}/pull/{c.number}",
                **meta,
            )
        except SkipPR:
            raise
        except (OSError, TypeError, KeyError, ValueError) as exc:
            raise MiningError(
                f"Cannot load {self.repo}#{c.number} ({type(exc).__name__})"
            ) from None
