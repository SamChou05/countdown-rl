"""Repeat the SFT epoch in a separate directory to control for extra prompts."""

import argparse
import fcntl
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .compare import _intervals, _load
from .report import ARMS, SPLITS, _read

LABELS = {"sft": "SFT", "twice": "SFT twice", "sft_grpo": "SFT → GRPO"}


def _source(path: Path, out: Path):
    config = json.loads((path / "config.json").read_text())
    n = config["train_size"] - config["shots"]
    if n != config["grpo_steps"] or n != config["sft_steps"] * config["batch_size"]:
        raise ValueError("Each stage must cover exactly one epoch")
    if config["eval_k"] != 4 or not all((path / arm / "done").exists() for arm in ARMS):
        raise ValueError(f"Expected a complete four-draw main run in {path}")
    with (path / "sft" / "state.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    origin = {
        "config": config,
        "model": json.loads((path / "model.json").read_text()),
        "state": digest,
    }
    return out / f"seed-{config['seed']}", origin


def _resume(source, folder, origin, deadline):
    # Import MLX only for training. Reading the report never loads a policy.
    from . import policy, run

    if run.limit_reached(folder, deadline):
        return False
    cfg = run.Config(**origin["config"])
    expected = {
        "model": policy.MODEL,
        "revision": policy.REVISION,
        "lora": policy.LORA,
        "mlx": run.mx.__version__,
        "device": run.mx.device_info()["device_name"],
    }
    if origin["model"] != expected or not policy.cached():
        raise ValueError("Use the same local model cache and runtime as the main run")
    splits = run.make_splits(
        cfg.data_seed, cfg.train_size, cfg.val_size, cfg.test_size, cfg.hard_size
    )
    examples, splits["train"] = splits["train"][: cfg.shots], splits["train"][cfg.shots :]
    model, tokenizer = policy.load_policy(cfg.seed)
    if not (folder / "sft" / "state.safetensors").exists():
        opt = run.optim.Adam(learning_rate=cfg.sft_lr, bias_correction=False)
        step = run.restore_checkpoint(source / "sft", model, opt)
        if step != cfg.sft_steps or opt.step.item() != step:
            raise ValueError("Expected the final SFT checkpoint with matching Adam step")
        # Restart only the local data cursor. Preserve both Adam moments, its
        # global update count and the adapter. train() regenerates epoch one's order.
        run.save_checkpoint(folder / "sft", model, opt, 0)
    if not run.train(folder, "sft", model, tokenizer, examples, splits, cfg, deadline):
        return False
    log = folder / "eval.jsonl"
    seen = {(r["split"], r["id"]) for r in run.records(log)}
    for split in SPLITS:
        for i, puzzle in enumerate(splits[split]):
            if (split, i) in seen:
                continue
            if run.limit_reached(folder, deadline):
                return False
            run.append(log, run.evaluate(model, tokenizer, examples, cfg, "sft", split, i, puzzle))
    return True


def _scores(folder, reference):
    notes = []
    result = {}
    for row in _read(folder / "eval.jsonl", notes):
        if row["arm"] != "sft" or len(row["grades"]) != 4:
            raise ValueError(f"Expected four SFT draws per puzzle in {folder}")
        hits = row["grades"].count("correct")
        key = (row["split"], row["id"], tuple(row["numbers"]), row["target"])
        result[key] = (hits / 4, float(hits > 0))
    if notes or result.keys() != reference.keys():
        raise ValueError(f"Incomplete or mismatched paired evaluations in {folder}")
    return result


def _report(runs, keys):
    seeds = sorted(runs)
    lines = [
        "# What changes with a second SFT epoch?",
        "",
        (
            f"Training seeds {', '.join(map(str, seeds))}. The second SFT epoch repeats the "
            "GRPO prompts in the same order and retains Adam state. Token counts and GPU time differ."
        ),
        "",
        (
            "Sampled accuracy averages the four scores per puzzle. Pass@4 counts puzzles with "
            "a correct draw. Both metrics average equally over seeds. Differences use 95% "
            "percentile intervals from 5,000 paired puzzle resamples, conditional on these seeds."
        ),
    ]
    for split, label in SPLITS.items():
        puzzles = [p for p in keys if p[0] == split]
        if not puzzles:
            continue
        lines += [
            "",
            f"## {label} ({len(puzzles)} puzzles)",
            "",
            "| Model | Sampled accuracy | Pass@4 |",
            "|---|---:|---:|",
        ]
        paired = {}
        for arm, name in LABELS.items():
            scores = np.array([[runs[s][arm][p] for p in puzzles] for s in seeds])
            paired[arm] = scores.mean(axis=0)
            acc, solved = paired[arm].mean(axis=0)
            lines.append(f"| {name} | {acc:.1%} | {solved:.1%} |")
        lines += [
            "",
            "| Contrast | Δ accuracy (pp) [95% CI] | Δ pass@4 (pp) [95% CI] |",
            "|---|---:|---:|",
        ]
        for a, b in [("sft_grpo", "twice"), ("twice", "sft"), ("sft_grpo", "sft")]:
            stats = _intervals(paired[a] - paired[b])
            lines.append(f"| {LABELS[a]} vs {LABELS[b]} | {stats} |")
    return "\n".join(lines) + "\n"


def continued(paths, out, deadline=None, report_only=False):
    runs, keys, _, _ = _load(paths)  # Read-only validation of paired main results.
    for source in paths:
        folder, origin = _source(source, out)
        if any(folder.resolve().is_relative_to(p.resolve()) for p in paths):
            raise ValueError("Keep continued runs separate from main runs")
        done, manifest = folder / "done", folder / "origin.json"
        seed = origin["config"]["seed"]
        if report_only and not done.exists():
            raise ValueError(f"Unfinished second epoch in {folder}")
        if not report_only:
            folder.mkdir(parents=True, exist_ok=True)
        with nullcontext() if report_only else (folder / ".lock").open("a") as lock:
            if lock is not None:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if manifest.exists():
                if json.loads(manifest.read_text()) != origin:
                    raise ValueError(f"Different source checkpoint or configuration for {folder}")
            else:
                if (
                    report_only
                    or (folder / "sft").exists()
                    or (folder / "eval.jsonl").exists()
                    or done.exists()
                ):
                    raise ValueError(f"Missing provenance for {folder}")
                tmp = manifest.with_suffix(".tmp")
                tmp.write_text(json.dumps(origin, indent=2) + "\n")
                tmp.replace(manifest)
            if not report_only and not done.exists():
                print(f"Continuing SFT for seed {seed}", flush=True)
                if not _resume(source, folder, origin, deadline):
                    print("Paused at deadline. Rerun with the same source and output directories.")
                    raise SystemExit(75)
            runs[seed]["twice"] = _scores(folder, runs[seed]["sft"])
            if not report_only and not done.exists():
                done.touch()
    return _report(runs, keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("runs/continued"))
    parser.add_argument("--deadline", type=int, help="Unix timestamp to pause at")
    parser.add_argument("--report-only", action="store_true", help="Print completed results only")
    args = parser.parse_args()
    try:
        print(continued(args.run_dirs, args.out, args.deadline, args.report_only), end="")
    except (OSError, ValueError) as error:
        parser.error(str(error))
