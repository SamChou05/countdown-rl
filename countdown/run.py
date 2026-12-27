"""Run or resume four matched Qwen experiments from a JSON configuration."""

import argparse
import fcntl
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import mlx.core as mx
import mlx.optimizers as optim

from .curves import write_curves
from .policy import LORA, MODEL, REVISION, load_policy, prompt, sample
from .puzzles import grade, make_splits
from .report import ARMS, write_report
from .training import (
    export_adapter,
    grpo_step,
    restore_checkpoint,
    save_checkpoint,
    sft_step,
    train_order,
)


@dataclass(frozen=True)
class Config:
    seed: int = 7
    data_seed: int = 42
    train_size: int = 1500
    val_size: int = 64
    test_size: int = 100
    hard_size: int = 100
    shots: int = 0
    eval_k: int = 4
    max_tokens: int = 24
    sft_steps: int = 375
    batch_size: int = 4
    sft_lr: float = 0.0001
    grpo_steps: int = 1500
    group_size: int = 8
    inner_steps: int = 2
    grpo_lr: float = 0.00001
    save_every: int = 50
    validate_every: int = 250
    probe_size: int = 24

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key in ("sft_lr", "grpo_lr"):
                if not 0 < value < 1:
                    raise ValueError(f"Invalid {key}")
                continue
            minimum = 0 if key in ("seed", "data_seed", "test_size", "hard_size", "shots") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid {key}")
        if self.shots >= self.train_size or self.group_size < 2 or self.probe_size > self.val_size:
            raise ValueError("Need shots < train_size, group_size >= 2 and probe_size <= val_size")


def append(path, row):
    with path.open("a") as out:
        out.write(json.dumps(row, allow_nan=False) + "\n")


def records(path):
    """Discard a torn final line after a hard stop. Fail loudly on earlier corruption."""
    if not path.exists():
        return []
    rows = []
    with path.open("rb+") as src:
        while line := src.readline():
            if not line.endswith(b"\n"):
                src.truncate(src.tell() - len(line))
                break
            rows.append(json.loads(line))
    return rows


def rollback(path, arm, step):
    rows = records(path)
    keep = [r for r in rows if r["arm"] != arm or r["step"] <= step]
    if len(rows) != len(keep):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
        tmp.replace(path)


def limit_reached(folder, deadline):
    if deadline is not None and time.time() >= deadline:
        return True
    if shutil.disk_usage(folder).free < 3 * 1024**3:
        raise OSError("Less than 3 GiB free. Resume after making space.")
    return False


def evaluate(model, tokenizer, examples, cfg, arm, split, i, puzzle):
    # Use common random draws across arms, independent of training and restart position.
    mx.random.seed(
        cfg.seed * 1_000_000 + {"val": 100000, "test": 200000, "hard": 300000}[split] + i
    )
    prefix = prompt(tokenizer, puzzle, examples)
    tokens, texts = sample(model, tokenizer, prefix, cfg.eval_k, cfg.max_tokens)
    return {
        "arm": arm,
        "split": split,
        "id": i,
        "numbers": puzzle.numbers,
        "target": puzzle.target,
        "responses": texts,
        "grades": [grade(puzzle, a) for a in texts],
        "truncated": sum(a[-1] not in tokenizer.eos_token_ids for a in tokens),
    }


def validation(folder, arm, step, rows):
    grades = [g for row in rows for g in row["grades"]]
    correct = grades.count("correct")
    append(
        folder / "validation.jsonl",
        {
            "arm": arm,
            "step": step,
            "correct": correct,
            "total": len(grades),
            "valid": correct + grades.count("wrong"),
        },
    )
    print(f"{arm} step {step} | validation {correct}/{len(grades)} correct", flush=True)


def train(folder, arm, model, tokenizer, examples, splits, cfg, deadline):
    supervised = arm == "sft"
    steps = cfg.sft_steps if supervised else cfg.grpo_steps
    batch_size = cfg.batch_size if supervised else 1
    opt = optim.Adam(learning_rate=cfg.sft_lr if supervised else cfg.grpo_lr, bias_correction=False)
    arm_dir = folder / arm
    completed = restore_checkpoint(arm_dir, model, opt)
    rollback(folder / "train.jsonl", arm, completed)
    rollback(folder / "validation.jsonl", arm, completed)
    order = train_order(len(splits["train"]), cfg.seed, steps * batch_size)
    window = []
    for step in range(completed + 1, steps + 1):
        if limit_reached(folder, deadline):
            save_checkpoint(arm_dir, model, opt, step - 1)
            return False
        start = time.monotonic()
        mx.random.seed(cfg.seed * 1_000_000 + step)
        ids = order[(step - 1) * batch_size : step * batch_size]
        puzzles = [splits["train"][i] for i in ids]
        if supervised:
            stats = sft_step(model, tokenizer, opt, puzzles, examples)
        else:
            stats = grpo_step(model, tokenizer, opt, puzzles[0], examples, cfg)
        elapsed = time.monotonic() - start
        append(folder / "train.jsonl", dict(arm=arm, step=step, seconds=elapsed, ids=ids, **stats))
        window.append(stats["loss" if supervised else "reward"])
        if step % 25 == 0 or step == steps:
            metric = "loss" if supervised else "reward"
            print(
                f"{arm} {step}/{steps} | {metric} {fmean(window):.4f} | "
                f"{opt.step.item()} updates | peak {mx.get_peak_memory() / 1e9:.1f} GB",
                flush=True,
            )
            window = []
        if step % cfg.validate_every == 0 and step < steps:
            probe = []
            for i, p in enumerate(splits["val"][: cfg.probe_size]):
                if limit_reached(folder, deadline):
                    # Keep the previous snapshot. Replay this interval so the
                    # probe is evaluated in full before committing this step.
                    return False
                probe.append(evaluate(model, tokenizer, examples, cfg, arm, "val", i, p))
            validation(folder, arm, step, probe)
        if step % cfg.save_every == 0 or step == steps or step % cfg.validate_every == 0:
            save_checkpoint(arm_dir, model, opt, step)
    export_adapter(arm_dir, model)
    return True


def run(folder: Path, cfg: Config, deadline: int | None):
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != asdict(cfg):
        raise ValueError("Run folder has different settings. Choose a new folder.")
    info = {
        "model": MODEL,
        "revision": REVISION,
        "lora": LORA,
        "mlx": mx.__version__,
        "device": mx.device_info()["device_name"],
    }
    model_path = folder / "model.json"
    if config_path.exists():
        if not model_path.exists() or json.loads(model_path.read_text()) != info:
            raise ValueError("Model or runtime changed. Choose a new run folder.")
    else:
        model_path.write_text(json.dumps(info, indent=2) + "\n")
        config_path.write_text(json.dumps(asdict(cfg), indent=2) + "\n")

    splits = make_splits(cfg.data_seed, cfg.train_size, cfg.val_size, cfg.test_size, cfg.hard_size)
    examples = splits["train"][: cfg.shots]
    splits["train"] = splits["train"][cfg.shots :]
    evaluations = records(folder / "eval.jsonl")
    seen = {(r["arm"], r["split"], r["id"]) for r in evaluations}
    for arm in ARMS:
        if (folder / arm / "done").exists():
            continue
        if limit_reached(folder, deadline):
            return False
        print(f"Starting {arm}", flush=True)
        source = folder / "sft" / "adapters.safetensors" if arm == "sft_grpo" else None
        model, tokenizer = load_policy(cfg.seed, source)
        if arm != "base" and not train(
            folder, arm, model, tokenizer, examples, splits, cfg, deadline
        ):
            return False
        for split in ("val", "test", "hard"):
            for i, p in enumerate(splits[split]):
                if (arm, split, i) in seen:
                    continue
                if limit_reached(folder, deadline):
                    return False
                row = evaluate(model, tokenizer, examples, cfg, arm, split, i, p)
                append(folder / "eval.jsonl", row)
                evaluations.append(row)
            if split == "val":
                step = {"base": 0, "sft": cfg.sft_steps}.get(arm, cfg.grpo_steps)
                if not any(
                    r["arm"] == arm and r["step"] == step
                    for r in records(folder / "validation.jsonl")
                ):
                    val = [r for r in evaluations if r["arm"] == arm and r["split"] == "val"]
                    validation(folder, arm, step, val[: cfg.probe_size])
        del model, tokenizer
        mx.clear_cache()
        write_report(folder)
        write_curves(folder)
        (folder / arm).mkdir(exist_ok=True)
        (folder / arm / "done").touch()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON config, or a saved run's config.json")
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--deadline", type=int, help="Stop after current step at this Unix timestamp"
    )
    parser.add_argument("--seed", type=int, help="Override the training and sampling seed")
    args = parser.parse_args()
    params = json.loads(args.config.read_text())
    if args.seed is not None:
        params["seed"] = args.seed
    cfg = Config(**params)
    args.folder.mkdir(parents=True, exist_ok=True)
    with (args.folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = run(args.folder, cfg, args.deadline)
        print(write_report(args.folder))
        print(write_curves(args.folder))
        if not complete:
            print("Paused at deadline. Rerun without --deadline to resume.")
            raise SystemExit(75)


if __name__ == "__main__":
    main()
