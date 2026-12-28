"""Resume an explicitly bounded batch of merged pull requests from local Git history."""

import argparse
import json
import re
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

from .miner import MiningError, SkipPR
from .tasks import Rejected, qualify, verified, write_json


@dataclass(frozen=True)
class Profile:
    repo: str
    package: str
    engine: str
    directory: str
    test_pattern: str


PROFILES = {
    "sqlglot": Profile(
        "tobymao/sqlglot",
        "sqlglot",
        "unittest",
        "",
        r"tests/dialects/test_(?!bigquery\.py$)\w+\.py",
    ),
    "packaging": Profile(
        "pypa/packaging",
        "packaging",
        "pytest",
        "src",
        r"tests/test_(?:utils|version|markers|requirements|specifiers|licenses)\.py",
    ),
    "more-itertools": Profile(
        "more-itertools/more-itertools",
        "more_itertools",
        "unittest",
        "",
        r"tests/test_(?:more|recipes)\.py",
    ),
}


def eligible(profile, candidate):
    return (
        bool(candidate.tests)
        and all(re.fullmatch(profile.test_pattern, p) for p in candidate.tests)
        and not re.search(
            r"(?i)\b(?:malicious|injection|unsafe|denial of service|auth|hash|md5|bypass|attacks?|secrets?)\b",
            candidate.title,
        )
    )


def inventory(root: Path):
    """Index intact receipts, once per PR and once per merged commit."""
    records = []
    commits = set()
    for path in sorted((root / "tasks").glob("*/*/*/verified.json")):
        if not path.parent.name.isdecimal():
            continue
        meta = verified(path.parent)
        key = (meta["repo"].casefold(), meta["fixed_sha"])
        if path.parent != root / "tasks" / meta["repo"] / str(meta["number"]):
            raise ValueError(f"receipt is in the wrong directory: {path}")
        if key in commits:
            continue
        commits.add(key)
        red = meta["regression"]
        if (
            red["status"] != "fail"
            or not red["failures"]
            or not set(red["failures"])
            <= set(meta["reference"]["ids"]) - set(meta["reference"]["skipped"])
        ):
            raise ValueError(f"no verified failure: {path}")
        for base, fixed in (("original", "compatibility"), ("regression", "reference")):
            old, new = meta[base], meta[fixed]
            if (
                not new["passed"]
                or not new["count"]
                or (base == "original" and not old["passed"])
                or any(Counter(old[k]) != Counter(new[k]) for k in ("ids", "skipped"))
            ):
                raise ValueError(f"inconsistent test evidence: {path}")
        row = {
            k: meta[k]
            for k in (
                "repo",
                "number",
                "url",
                "merged_at",
                "base_sha",
                "fixed_sha",
                "package",
                "license",
                "image",
                "exclude",
            )
        }
        row.update(
            profile=meta.get("profile", "unittest"),
            paths=meta.get("paths", []),
            source_dir=meta.get("source_dir", ""),
            original_tests=meta["original"]["count"],
            updated_tests=red["count"],
            reproduced_failures=len(red["failures"]),
        )
        records.append(row)
    return records


def _attempt(root, profile, history, candidate):
    key = f"{profile.repo}#{candidate.number}"
    try:
        pr = history.fetch(candidate)
        if (pr.number, pr.repo, pr.package, pr.base_sha, pr.fixed_sha) != (
            candidate.number,
            profile.repo,
            profile.package,
            candidate.base_sha,
            candidate.fixed_sha,
        ):
            raise MiningError("inconsistent snapshot metadata")
        paths = tuple(sorted(candidate.tests))
        if any(
            not (snapshot / path).is_file() for snapshot in (pr.base, pr.fixed) for path in paths
        ):
            raise Rejected("selected modules must exist at both revisions")
        qualify(
            pr,
            root / "tasks" / pr.repo / str(pr.number),
            profile=profile.engine,
            paths=paths,
            source_dir=profile.directory,
        )
        status, reason = "verified", ""
    except (SkipPR, Rejected, UnicodeDecodeError) as exc:
        status, reason = "rejected", str(exc)
    except (RuntimeError, OSError) as exc:
        status, reason = "error", str(exc)
    row = {"key": key, "fixed_sha": candidate.fixed_sha, "status": status, "reason": reason[:600]}
    write_json(root / "phase2" / "attempts" / profile.repo / f"{candidate.number}.json", row)
    print(f"{key}  {status}", flush=True)
    return row


def _batch(root, streams, *, known, target, jobs, limit, deadline, retry):
    """Round robin across repositories. Never submit more work than the remaining quota."""
    total = len(known)
    counts = Counter()
    pending = set()
    scheduled = set()
    candidates = (item for group in zip_longest(*streams) for item in group if item)
    exhausted = False
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while not exhausted or pending:
            while len(pending) < jobs and not exhausted:
                if (
                    total + len(pending) >= target
                    or len(scheduled) >= limit
                    or time.time() >= deadline
                ):
                    exhausted = (
                        total >= target or len(scheduled) >= limit or time.time() >= deadline
                    )
                    break
                if shutil.disk_usage(root).free < 5 * 1024**3:
                    raise RuntimeError("paused below 5 GiB free space")
                item = next(candidates, None)
                if not item:
                    exhausted = True
                    break
                profile, history, candidate = item
                key = (profile.repo, candidate.number)
                if key in known or key in scheduled:
                    continue
                receipt = root / "phase2" / "attempts" / profile.repo / f"{candidate.number}.json"
                if receipt.exists() and not retry:
                    prev = json.loads(receipt.read_text())
                    if prev["fixed_sha"] == candidate.fixed_sha and prev["status"] == "rejected":
                        continue
                scheduled.add(key)
                pending.add(pool.submit(_attempt, root, profile, history, candidate))
            if pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    status = future.result()["status"]
                    counts[status] += 1
                    total += int(status == "verified")
                if counts["error"] >= 10 and counts["error"] * 2 > sum(counts.values()):
                    print("Stopping after repeated infrastructure errors.", file=sys.stderr)
                    exhausted = True
    return counts


def _stream(root, profile, requested):
    from .history import History

    history = History(root, profile.repo, profile.package, source_dir=profile.directory)
    history.sync()
    items = history.discover(limit=5000)
    queue = [
        candidate
        for candidate in items
        if eligible(profile, candidate)
        and (
            candidate.number in requested
            if requested
            else re.search(
                r"(?i)\b(?:fix(?:es)?|correct|handle|reject|preserve|avoid)\b", candidate.title
            )
        )
    ]
    print(f"{profile.repo}  {len(queue)} candidate PRs", flush=True)
    if requested and set(requested) - {item.number for item in queue}:
        raise ValueError("requested PR outside supported profile or discovery range")
    return [(profile, history, candidate) for candidate in queue]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/prlab"))
    cli.add_argument("--projects", nargs="+", choices=sorted(PROFILES), default=list(PROFILES))
    cli.add_argument("--pr", nargs="+", type=int, help="specific numbers, single project only")
    cli.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
    cli.add_argument("--target", type=int, default=500)
    cli.add_argument("--max-attempts", type=int, default=10)
    cli.add_argument("--minutes", type=int, default=30)
    cli.add_argument("--retry-rejected", action="store_true")
    cli.add_argument("--inventory-only", action="store_true")
    args = cli.parse_args(argv)
    if args.pr and len(args.projects) != 1:
        cli.error("--pr requires exactly one project")
    if min(args.target, args.minutes, args.max_attempts) < 1:
        cli.error("target, minutes and max-attempts must be positive")
    root = args.root
    deadline = time.time() + args.minutes * 60
    rows = inventory(root)
    if not args.inventory_only and len(rows) < args.target:
        streams = [_stream(root, PROFILES[name], args.pr) for name in dict.fromkeys(args.projects)]
        counts = _batch(
            root,
            streams,
            known={(r["repo"], r["number"]) for r in rows},
            target=args.target,
            jobs=args.jobs,
            limit=args.max_attempts,
            deadline=deadline,
            retry=args.retry_rejected,
        )
        print("Attempts", dict(counts))
        rows = inventory(root)
    write_json(root / "phase2" / "inventory.json", rows)
    print(f"{len(rows)}/{args.target} verified", dict(Counter(r["repo"] for r in rows)))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as err:
        sys.exit(f"prlab.scale: {err}")
