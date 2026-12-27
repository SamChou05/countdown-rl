"""Evaluate frozen mixture adapters on the unused portion of the four-number reserve."""

import argparse
import fcntl
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .compare import _intervals
from .mixture_data import HARD_RESERVE, mixed_train
from .mixture_report import RECIPES, _scores
from .puzzles import make_splits

# Finish one seed at a time. The first two policies form the primary contrast.
ORDER = ("C", "F", "D", "E")


def reserved(cfg):
    if cfg.hard_size != 150 or cfg.eval_k != 4 or cfg.max_tokens != 24 or cfg.shots:
        raise ValueError("Use the main 150-puzzle, four-draw study configuration")
    quads = make_splits(cfg.data_seed, 0, 0, 0, HARD_RESERVE)["hard"]
    return dict(enumerate(quads[cfg.hard_size :], start=cfg.hard_size))


def generate(source, dest, cfg, study, puzzles, deadline):
    from . import policy, run

    dest.mkdir(exist_ok=True, parents=True)
    if not policy.cached():
        raise ValueError("Use the same local model cache as the main experiment")
    info = study["model"]
    if (info["revision"], info["lora"], info["model"]) != (
        policy.REVISION,
        policy.LORA,
        policy.MODEL,
    ):
        raise ValueError("Model or adapter settings changed")
    adapters = {}
    provenance = {"study": study, "adapters": {}}
    for label in ORDER:
        variant, arm, _, _ = RECIPES[label]
        if not (source / variant / "done").is_file():
            raise ValueError(f"Unfinished mixture run in {source / variant}")
        path = source / variant / arm / "adapters.safetensors"
        with path.open("rb") as weights:
            provenance["adapters"][label] = hashlib.file_digest(weights, "sha256").hexdigest()
        adapters[label] = path

    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = dest / "origin.json"
        if manifest.exists() and json.loads(manifest.read_text()) != provenance:
            raise ValueError("Frozen adapter or source configuration changed")
        if not manifest.exists():
            manifest.write_text(json.dumps(provenance, indent=2) + "\n")
        for label, adapter in adapters.items():
            if run.limit_reached(dest, deadline):
                raise TimeoutError
            folder = dest / label
            folder.mkdir(exist_ok=True)
            path = folder / "eval.jsonl"
            seen = {r["id"] for r in run.records(path)}
            if seen == puzzles.keys():
                continue
            print(
                f"Seed {cfg.seed} recipe {label} · {len(puzzles) - len(seen)} new puzzles",
                file=sys.stderr,
                flush=True,
            )
            model, tokenizer = policy.load_policy(cfg.seed, adapter)
            arm = RECIPES[label][1]
            for i, p in puzzles.items():
                if i in seen:
                    continue
                if run.limit_reached(dest, deadline):
                    raise TimeoutError
                run.append(path, run.evaluate(model, tokenizer, [], cfg, arm, "hard", i, p))
            del model, tokenizer
            run.mx.clear_cache()


def report(results):
    lines = [
        "# Fresh four-number puzzles",
        "",
        (
            f"{len(results['C'])} seeds × {len(results['C'][0])} new puzzles × four draws per recipe. "
            "All adapters are frozen. The primary comparison is F versus C on sampled accuracy. "
            "The other comparisons and outcomes are secondary."
        ),
        "",
        "| Recipe | SFT | GRPO | Correct draws | Valid draws | Pass@4 |",
        "|---|---|---|---:|---:|---:|",
    ]
    paired = {}
    for label in sorted(results):
        _, _, sft, rl = RECIPES[label]
        values = np.array(results[label])
        paired[label] = values.mean(axis=0)
        n = values.shape[0] * values.shape[1]
        totals = []
        for i, denom in enumerate((4 * n, 4 * n, n)):
            fraction = values[:, :, i].mean()
            totals.append(f"{round(fraction * denom):,}/{denom:,} ({fraction:.2%})")
        lines.append(f"| {label} | {sft} | {rl} | " + " | ".join(totals) + " |")
    lines += [
        "",
        (
            "Differences in percentage points with 95% paired intervals over puzzles, "
            "conditional on the evaluated seeds. Three uses triples exclusively. Mixed includes "
            "300 four-number puzzles out of 1,500 training examples per indicated stage."
        ),
        "",
        "| Contrast | Δ accuracy | Δ validity | Δ pass@4 |",
        "|---|---:|---:|---:|",
    ]
    for alt in ("C", "E", "D"):
        lines.append(f"| F − {alt} | " + _intervals(paired["F"] - paired[alt]) + " |")
    return "\n".join(lines) + "\n"


def holdout(sources, out, report_only=False, deadline=None):
    from types import SimpleNamespace

    design = None
    seeds = set()
    results = {label: [] for label in ORDER}
    for source in sources:
        study = json.loads((source / "study.json").read_text())
        cfg = SimpleNamespace(**study["config"])
        current = {k: v for k, v in study["config"].items() if k != "seed"}
        if design is None:
            design = current
            puzzles = reserved(cfg)
            keys = {("hard", i, p.numbers, p.target) for i, p in puzzles.items()}
            held = {tuple(sorted(p.numbers)) for p in puzzles.values()}
            if any(tuple(sorted(p.numbers)) in held for p in mixed_train(cfg, 300)):
                raise ValueError("Operand leakage into the reserved split")
        if current != design or cfg.seed in seeds or study["n_quads"] != 300:
            raise ValueError("Use unique seeds with identical designs and 300 replacements")
        seeds.add(cfg.seed)
        dest = out / f"seed-{cfg.seed}"
        if not report_only:
            generate(source, dest, cfg, study, puzzles, deadline)
        if json.loads((dest / "origin.json").read_text())["study"] != study:
            raise ValueError("Data source mismatch")
        for label in ORDER:
            arm = RECIPES[label][1]
            scores = _scores(dest / label, [arm], keys, cfg.eval_k)[arm]
            results[label].append([scores[key] for key in sorted(keys)])
    return report(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/holdout"))
    parser.add_argument("--deadline", type=int)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    try:
        print(holdout(args.sources, args.out, args.report_only, args.deadline), end="")
    except TimeoutError:
        print("Deadline reached. Rerun with the same directories to resume.", file=sys.stderr)
        raise SystemExit(75) from None
