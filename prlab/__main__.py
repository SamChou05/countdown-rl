"""Terminal entry point for scraping, verifying, grading and training locally."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from . import pilot
from .edits import EXERCISES, menu
from .miner import Miner, SkipPR
from .tasks import Rejected, evaluate, qualify, verified, write_json

PINS = Path(__file__).resolve().parents[1] / "configs" / "prlab.json"


def parser():
    p = argparse.ArgumentParser(prog="python -m prlab", description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/prlab"))
    commands = p.add_subparsers(dest="command", required=True)

    def add(name, help, *, repo=False, jobs=False, task=False):
        cmd = commands.add_parser(name, help=help, description=help)
        if repo:
            cmd.add_argument("--repo", default=pilot.REPO, help="GitHub owner/repo")
            cmd.add_argument("--package", default=pilot.PACKAGE, help="top-level package directory")
        if jobs:
            cmd.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
        if task:
            cmd.add_argument("number", type=int, help="previously verified PR number")
        return cmd

    discover = add("discover", "List candidate PR links without executing any code", repo=True)
    discover.add_argument("--page", type=int, default=1)
    discover.add_argument("--limit", type=int, default=20)
    mine = add("mine", "Fetch selected PRs and qualify them in Docker", repo=True, jobs=True)
    selection = mine.add_mutually_exclusive_group(required=True)
    selection.add_argument("--pr", type=int, nargs="+", help="one or more reviewed PR numbers")
    selection.add_argument("--pilot", action="store_true", help="use the checked-in commit pins")
    show = add(
        "show", "Print a verified task's public problem and source location", repo=True, task=True
    )
    show.add_argument("--choices", action="store_true", help="include the pilot repair exercise")
    grade = add("grade", "Test an existing-source unified diff in Docker", repo=True, task=True)
    grade.add_argument("--patch", type=Path, required=True)
    scoring = add("score", "Test the localized pilot edits and cache binary rewards", jobs=True)
    scoring.add_argument("--pr", type=int, nargs="+", choices=sorted(EXERCISES))
    train = add("train", "Train the Qwen edit selector using cached Docker rewards")
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=4)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--group-size", type=int, default=12)
    train.add_argument("--lr", type=float, default=1e-5)
    train.add_argument("--all-orders", action="store_true", help="check all held-out choice orders")
    audit = add("audit", "Check the repeat=0 boundary separately on a completed selector run")
    audit.add_argument("--run", type=Path, required=True)
    solve = add("solve", "Choose a pilot edit and grade the actual patch in Docker", task=True)
    solve.add_argument("--adapter", type=Path)
    solve.add_argument("--save", type=Path, help="write chosen unified diff")
    generate = add(
        "generate", "Write and test whole function bodies with Qwen", repo=True, task=True
    )
    generate.add_argument(
        "--target", required=True, help="package/file.py:Class.method or :function"
    )
    generate.add_argument("--count", type=int, default=4)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--adapter", type=Path)
    generate.add_argument("--out", type=Path, required=True)
    whole = add(
        "train-functions", "Train on sampled whole-function patches for older PRs", jobs=True
    )
    whole.add_argument("--task", action="append", required=True, help="PR:package/file.py:function")
    whole.add_argument("--group-size", type=int, default=4)
    whole.add_argument("--out", type=Path, required=True)
    whole.add_argument("--seed", type=int, default=42)
    whole.add_argument("--lr", type=float, default=1e-5)
    return p


def _mine(args, miner):
    pins = {}
    if args.pilot:
        manifest = json.loads(PINS.read_text())
        if (args.repo, args.package) != (manifest["repo"], manifest["package"]):
            raise ValueError("pilot requires the default repository and package")
        pins = {row["number"]: row for row in manifest["pins"]}

    def one(n):
        try:
            pr = miner.fetch(n)
            if n in pins and (pr.base_sha, pr.fixed_sha) != (
                pins[n]["base_sha"],
                pins[n]["fixed_sha"],
            ):
                raise ValueError(f"#{n} revisions differ from pilot pins")
            dest = args.root / "tasks" / pr.repo / str(n)
            meta = qualify(pr, dest)
            print(
                f"#{n} verified  {meta['regression']['count']} tests  "
                f"{len(meta['regression']['failures'])} reproduced failures",
                flush=True,
            )
            return True
        except (SkipPR, Rejected) as err:
            print(f"#{n} skipped  {err}", flush=True)
            return False

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        successes = list(pool.map(one, pins or dict.fromkeys(args.pr)))
    print(f"{sum(successes)}/{len(successes)} verified")
    return 0 if any(successes) else 1


def _new(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"choose an empty output folder, {path} is in use")


def _train(args):
    from .policy import train

    _new(args.out)
    training, heldout = pilot.dataset(args.root)
    metrics = train(
        training,
        heldout,
        args.out,
        epochs=args.epochs,
        seed=args.seed,
        lr=args.lr,
        group_size=args.group_size,
    )
    for stage in ("before", "after"):
        for split in ("train", "heldout"):
            row = metrics[stage][split]
            print(
                f"{stage} {split} n={row['count']}  greedy {row['greedy']:.1%}  "
                f"expected {row['expected']:.1%}  uniform {row['uniform']:.1%}"
            )
    print(f"{metrics['updates']} updates across {metrics['groups']} sampled groups")
    if args.all_orders:
        pilot.order_check(heldout, args.out)


def main(argv=None):
    args = parser().parse_args(argv)
    root = args.root
    cmd = args.command
    if cmd == "audit":
        from .audit import audit

        print(json.dumps(audit(root, args.run), indent=2))
        return 0
    if cmd == "score":
        pilot.score(root, args.pr or EXERCISES, args.jobs)
        return 0
    if cmd == "train":
        _train(args)
        return 0
    if cmd == "train-functions":
        from .generative_rl import train_functions

        _new(args.out)
        tasks = []
        for item in args.task:
            pr, _, target = item.partition(":")
            tasks.append((int(pr), target))
        metrics = train_functions(
            root,
            tasks,
            args.out,
            seed=args.seed,
            group_size=args.group_size,
            lr=args.lr,
            jobs=args.jobs,
        )
        print(f"{metrics['updates']} updates across {metrics['groups']} sampled groups")
        return 0

    miner = Miner(
        root / "cache", getattr(args, "repo", pilot.REPO), getattr(args, "package", pilot.PACKAGE)
    )
    if cmd == "discover":
        if not 1 <= args.limit <= 100:
            raise ValueError("limit should be 1-100")
        for n in miner.discover(args.page)[: args.limit]:
            print(f"https://github.com/{miner.repo}/pull/{n}")
        return 0
    if cmd == "mine":
        return _mine(args, miner)
    task = root / "tasks" / miner.repo / str(args.number)
    meta = verified(task)
    if (meta["repo"], meta["package"], meta["number"]) != (miner.repo, miner.package, args.number):
        raise ValueError("task identity mismatch")
    public = task / "public"
    if cmd == "show":
        print((public / "problem.json").read_text().strip())
        print(public.resolve())
        if not args.choices:
            return 0
    if cmd == "generate":
        from .generate import propose

        _new(args.out)
        patches = propose(
            public,
            args.target,
            count=args.count,
            seed=args.seed,
            adapter=args.adapter,
            brief=pilot.brief(args.number) if miner.repo == pilot.REPO else "",
        )
        args.out.mkdir(parents=True, exist_ok=True)
        results = []
        for i, patch in enumerate(patches, 1):
            (args.out / f"{i}.patch").write_text(patch)
            grade = evaluate(task, patch)
            results.append(asdict(grade))
            print(f"patch {i}  {grade.reason}")
        print(
            f"{sum(r['passed'] for r in results)} passed, {len(results)} unique valid changes "
            f"from {args.count} samples"
        )
        write_json(
            args.out / "results.json",
            {
                "target": args.target,
                "pr": args.number,
                "seed": args.seed,
                "samples": args.count,
                "results": results,
            },
        )
        return 0 if any(r["passed"] for r in results) else 1
    if cmd == "grade":
        patch = args.patch.read_text()
    else:
        if miner.repo != pilot.REPO or args.number not in EXERCISES:
            raise ValueError("no hand-localized exercise for this task")
        choices = menu(public, args.number)
        print(choices.prompt)
        if cmd == "show":
            return 0
        from .policy import predict

        idx, probs = predict(choices.prompt, len(choices.patches), args.adapter)
        print(f"Chose {chr(65 + idx)} with probability {probs[idx]:.1%}")
        patch = choices.patches[idx]
        print(patch)
        if args.save:
            with args.save.open("x") as file:
                file.write(patch)

    grade = evaluate(task, patch)
    print(json.dumps(asdict(grade), indent=2))
    return 0 if grade.passed else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"prlab: {exc}")
