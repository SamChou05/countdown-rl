"""Read public GitHub PR metadata and bounded, pinned source snapshots. Never run repo code."""

import io
import json
import re
import stat
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path

_MAX_DOWNLOAD = 16 * 1024 * 1024
_MAX_FILE = 2 * 1024 * 1024
_MAX_FILES = 512
_SHA = re.compile(r"[0-9a-f]{40}")
_EXCLUDE = re.compile(
    r"\b(?:revert(?:s|ed)?|docs?|document(?:s|ing|ation)?|docstrings?|changelog|typos?)\b"
    r"|^(?:release|version)\s+v?\d+\.",
    re.IGNORECASE,
)
_SENSITIVE = re.compile(
    r"\b(?:security|vulnerabilit\w*|cve|ghsa|exploit\w*|malware|credential\w*|password\w*|"
    r"crypt\w*|encrypt\w*|decrypt\w*|cipher\w*|rsa|aes|sha-?\d+|"
    r"pollard|factorization|factorisation|discrete log\w*)\b|\bfactor\s*\(",
    re.IGNORECASE,
)


class SkipPR(ValueError):
    """The PR does not qualify for this dataset."""


class MiningError(RuntimeError):
    """Metadata, download or cache failure. Do not count this as a rejected PR."""


@dataclass(frozen=True)
class PullRequest:
    repo: str
    package: str
    number: int
    title: str
    merged_at: str
    base_sha: str
    fixed_sha: str
    base: Path
    fixed: Path
    url: str
    license: str


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise MiningError("Unexpected redirect from GitHub")


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "prlab"})
    try:
        with urllib.request.build_opener(_NoRedirect()).open(request, timeout=30) as response:
            data = response.read(_MAX_DOWNLOAD + 1)
    except urllib.error.HTTPError as exc:
        raise MiningError(f"GitHub returned HTTP {exc.code} for {url}") from None
    except (OSError, HTTPException) as exc:
        raise MiningError(f"Cannot download {url} ({type(exc).__name__})") from None
    if len(data) > _MAX_DOWNLOAD:
        raise MiningError(f"GitHub download exceeds {_MAX_DOWNLOAD} bytes")
    return data


def _api(endpoint: str):
    # Leave credentials with gh. Discard stderr and never cache raw responses.
    try:
        result = subprocess.run(
            ["gh", "api", "--hostname", "github.com", endpoint],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        result = None
    if result and result.returncode == 0:
        raw = result.stdout
        if len(raw) > _MAX_DOWNLOAD:
            raise MiningError("GitHub response exceeds size limit")
    else:
        raw = _download(f"https://api.github.com/{endpoint}")
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        raise MiningError(f"Invalid GitHub response for {endpoint}") from None


def _excluded(pr: dict) -> bool:
    labels = [label["name"] for label in pr.get("labels", [])]
    summary = " ".join([pr["title"], *labels])
    details = " ".join([summary, pr.get("body") or "", pr.get("head", {}).get("ref", "")])
    return bool(_EXCLUDE.search(summary) or _SENSITIVE.search(details.replace("_", " ")))


def _changes(files: list[dict], package: str) -> dict[str, tuple[str, int, int]]:
    changes = {}
    production = False
    tests = False
    for file in files:
        name = file["filename"]
        if not name.endswith(".py") and not file.get("previous_filename", "").endswith(".py"):
            continue
        status = file["status"]
        if status not in ("added", "modified") or _SENSITIVE.search(name.replace("_", " ")):
            raise SkipPR("Unsupported Python file change")
        if name.startswith(f"{package}/"):
            if status != "modified":
                raise SkipPR("Only changes to existing production files are supported")
            production = True
        elif name.startswith("tests/"):
            tests = True
        else:
            raise SkipPR("Python change outside the package or tests")
        changes[name] = (status, file["additions"], file["deletions"])
    if not (production and tests):
        raise SkipPR("Need an existing production file change and a test change")
    return changes


def _extract(blob: bytes, dest: Path, package: str, sha: str) -> dict[str, str]:
    """Copy only regular Python files into a fresh, private staging directory."""
    hashes = {}
    total = 0
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        if archive.comment != sha.encode():
            raise MiningError("GitHub archive does not match the requested commit")
        for item in archive.infolist():
            root, _, name = item.orig_filename.partition("/")
            if not root.endswith(f"-{sha}") or "/" not in item.orig_filename:
                raise SkipPR("Unexpected GitHub archive root")
            if not name.startswith((f"{package}/", "tests/")) or not name.endswith(".py"):
                continue
            parts = name[:-3].split("/")
            mode = stat.S_IFMT(item.external_attr >> 16)
            # GitHub's ordinary ZIP files may carry no Unix type bits.
            if (
                mode not in (0, stat.S_IFREG)
                or item.flag_bits & 1
                or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or not all(part.isascii() and part.isidentifier() for part in parts)
            ):
                raise SkipPR("Unsafe Python archive member")
            total += item.file_size
            if item.file_size > _MAX_FILE or total > _MAX_DOWNLOAD or len(hashes) >= _MAX_FILES:
                raise SkipPR("Python snapshot exceeds size limit")
            path = dest / name
            if path.exists():
                raise SkipPR("Duplicate archive path")
            with archive.open(item) as source:
                data = source.read(_MAX_FILE + 1)
            if len(data) != item.file_size:
                raise MiningError("Incomplete GitHub archive member")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            hashes[name] = sha256(data).hexdigest()
    return hashes


def _check_snapshot(path: Path, expected: dict[str, str]) -> None:
    actual = {}
    if not path.is_symlink():
        for file in path.rglob("*"):
            if file.is_symlink() or not (file.is_file() or file.is_dir()):
                raise MiningError(f"Unsafe cached source at {file}")
            if file.is_file():
                actual[file.relative_to(path).as_posix()] = sha256(file.read_bytes()).hexdigest()
    if not actual or expected != actual:
        raise MiningError(f"Cached source changed at {path}")


class Miner:
    def __init__(
        self,
        cache: Path,
        repo: str = "more-itertools/more-itertools",
        package: str = "more_itertools",
    ):
        if not re.fullmatch(r"[\w-]+/[\w-][\w.-]*", repo, re.ASCII):
            raise ValueError("Expected a GitHub owner/repository")
        if not package.isascii() or not package.isidentifier() or package.lower() == "tests":
            raise ValueError("Expected a top-level Python package name")
        self.repo = repo
        self.package = package
        self.cache = Path(cache) / repo / package

    def _public(self, pr: dict) -> bool:
        repo = pr["base"]["repo"]
        return (
            repo["private"] is False
            and repo.get("visibility", "public") == "public"
            and repo["full_name"].lower() == self.repo.lower()
        )

    def discover(self, page: int = 1, per_page: int = 100) -> list[int]:
        """Freeze each updated-order page in the cache for reproducible sampling."""
        if (
            type(page) is not int
            or type(per_page) is not int
            or page < 1
            or not 1 <= per_page <= 100
        ):
            raise ValueError("Expected page >= 1 and 1 <= per_page <= 100")
        listing = self.cache / f"page-{page}-{per_page}.json"
        try:
            if listing.is_file():
                return json.loads(listing.read_text())
            prs = _api(
                f"repos/{self.repo}/pulls?state=closed&sort=updated&direction=desc"
                f"&page={page}&per_page={per_page}"
            )
            numbers = [
                pr["number"]
                for pr in prs
                if pr["merged_at"] and self._public(pr) and not _excluded(pr)
            ]
            listing.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.cache) as temp:
                staged = Path(temp) / listing.name
                staged.write_text(json.dumps(numbers))
                staged.replace(listing)
            return numbers
        except (KeyError, TypeError, OSError, ValueError) as exc:
            raise MiningError(f"Cannot read PR listing {listing} ({type(exc).__name__})") from None

    def _collect(self, number: int, staging: Path) -> None:
        endpoint = f"repos/{self.repo}"
        pr = _api(f"{endpoint}/pulls/{number}")
        if pr["number"] != number:
            raise MiningError("Incorrect PR number in GitHub response")
        if not self._public(pr) or not pr["merged_at"] or _excluded(pr):
            raise SkipPR("Requires a public merged PR on an eligible topic")
        if pr["changed_files"] > 100:
            raise SkipPR("Too many changes for a single page of files")
        fixed_sha = pr["merge_commit_sha"]
        if not _SHA.fullmatch(fixed_sha):
            raise MiningError("Invalid merge commit identifier")
        files = _api(f"{endpoint}/pulls/{number}/files?per_page=100")
        if len(files) != pr["changed_files"]:
            raise MiningError("Incomplete PR file list")
        changes = _changes(files, self.package)
        commit = _api(f"{endpoint}/commits/{fixed_sha}?per_page=100")
        if commit["sha"] != fixed_sha or not commit["parents"]:
            raise MiningError("Merge commit or parent unavailable")
        merged = _changes(commit["files"], self.package)
        # A rebase may leave only the final commit of a multi-commit PR at fixed_sha.
        # Two-parent merges may reconcile concurrent edits and change the line counts.
        if len(commit["parents"]) == 1 and changes != merged:
            raise SkipPR("Possible partial rebase")
        statuses = {name: change[0] for name, change in changes.items()}
        if statuses != {name: change[0] for name, change in merged.items()}:
            raise SkipPR("PR and merge commit have different Python changes")
        base_sha = commit["parents"][0]["sha"]
        if not _SHA.fullmatch(base_sha) or base_sha == fixed_sha:
            raise MiningError("Invalid first parent identifier")
        snapshots = {}
        for label, sha in (("base", base_sha), ("fixed", fixed_sha)):
            blob = _download(f"https://codeload.github.com/{self.repo}/zip/{sha}")
            snapshots[label] = _extract(blob, staging / label, self.package, sha)
        base, fixed = snapshots["base"], snapshots["fixed"]
        actual = {
            name: "modified" if name in base else "added"
            for name, digest in fixed.items()
            if base.get(name) != digest
        }
        if base.keys() - fixed.keys() or statuses != actual:
            raise SkipPR("Pinned source snapshots do not match the PR")
        metadata = {
            "title": pr["title"],
            "merged_at": pr["merged_at"],
            "base_sha": base_sha,
            "fixed_sha": fixed_sha,
            "license": (pr["base"]["repo"].get("license") or {}).get("spdx_id") or "NOASSERTION",
        }
        (staging / "record.json").write_text(json.dumps({"metadata": metadata, **snapshots}))

    def fetch(self, number: int) -> PullRequest:
        if type(number) is not int or number < 1:
            raise ValueError("Expected a positive PR number")
        folder = self.cache / str(number)
        try:
            if not folder.exists():
                self.cache.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=self.cache) as temp:
                    staging = Path(temp)
                    self._collect(number, staging)
                    staging.rename(folder)
            record = json.loads((folder / "record.json").read_text())
            for label in ("base", "fixed"):
                _check_snapshot(folder / label, record[label])
            return PullRequest(
                repo=self.repo,
                package=self.package,
                number=number,
                base=folder / "base",
                fixed=folder / "fixed",
                url=f"https://github.com/{self.repo}/pull/{number}",
                **record["metadata"],
            )
        except SkipPR:
            raise
        except (KeyError, TypeError, OSError, ValueError, zipfile.BadZipFile, zlib.error) as exc:
            raise MiningError(f"Cannot load {self.repo}#{number} ({type(exc).__name__})") from None
