"""Change puzzle length during SFT and GRPO independently, reusing the main runs."""

import argparse
import fcntl
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from . import run
from .compare import _load
from .mixture_data import mixed_train
from .policy import LORA, MODEL, REVISION, cached
from .puzzles import make_splits
from .report import ARMS, SPLITS

# Each row names the starting SFT adapter and the data for the new stage.
BRANCHES = {
    "mixed_sft": (None, "mixed"),
    "mixed_warmup": ("mixed", "triples"),
    "mixed_rl": ("triples", "mixed"),
    "mixed_both": ("mixed", "mixed"),
}


def prepare(source: Path, folder: Path, cfg, n_quads: int):
    if (
        cfg.shots
        or cfg.sft_steps * cfg.batch_size != cfg.train_size
        or cfg.grpo_steps != cfg.train_size
        or cfg.eval_k != 4
    ):
        raise ValueError(
            "Use one full epoch, zero examples in the prompt and four evaluation draws"
        )
    if not all((source / arm / "done").is_file() for arm in ARMS):
        raise ValueError(f"Incomplete main run in {source}")
    info = json.loads((source / "model.json").read_text())
    if info != {
        "model": MODEL,
        "revision": REVISION,
        "lora": LORA,
        "mlx": run.mx.__version__,
        "device": run.mx.device_info()["device_name"],
    }:
        raise ValueError("Use the original model, adapters and runtime")
    with (source / "sft" / "adapters.safetensors").open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    metadata = {"config": asdict(cfg), "n_quads": n_quads, "model": info, "sft_sha256": checksum}
    path = folder / "study.json"
    if path.exists():
        if json.loads(path.read_text()) != metadata:
            raise ValueError("Mixed study configuration changed. Use a new output directory.")
    else:
        if any((folder / variant).exists() for variant in BRANCHES):
            raise ValueError("Existing study is missing its metadata")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(metadata, indent=2) + "\n")
        tmp.replace(path)


def stage(dest, adapter, train_data, splits, cfg, deadline):
    arm = "sft" if adapter is None else "sft_grpo"
    dest.mkdir(exist_ok=True)
    if (dest / "done").exists():
        return True
    if run.limit_reached(dest, deadline):
        return False
    print(f"Seed {cfg.seed} {dest.name}", flush=True)
    model, tokenizer = run.load_policy(cfg.seed, adapter)
    try:
        if not run.train(
            dest, arm, model, tokenizer, [], {**splits, "train": train_data}, cfg, deadline
        ):
            return False
        path = dest / "eval.jsonl"
        seen = {(r["split"], r["id"]) for r in run.records(path)}
        for split in SPLITS:
            for i, p in enumerate(splits[split]):
                if (split, i) in seen:
                    continue
                if run.limit_reached(dest, deadline):
                    return False
                row = run.evaluate(model, tokenizer, [], cfg, arm, split, i, p)
                run.append(path, row)
        (dest / "done").touch()
        return True
    finally:
        del model, tokenizer
        run.mx.clear_cache()


def study(sources: list[Path], out: Path, n_quads: int, deadline: int | None):
    _load(sources)  # Require matching, complete main results and distinct seeds.
    for source in sources:
        cfg = run.Config(**json.loads((source / "config.json").read_text()))
        if not 0 < n_quads < cfg.train_size:
            raise ValueError("Choose a positive replacement count below the training size")
        folder = out / f"seed-{cfg.seed}"
        if any(folder.resolve().is_relative_to(s.resolve()) for s in sources):
            raise ValueError("Write the mixed study outside the main run folders")
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare(source, folder, cfg, n_quads)
            splits = make_splits(
                cfg.data_seed, cfg.train_size, cfg.val_size, cfg.test_size, cfg.hard_size
            )
            pools = {"triples": splits["train"], "mixed": mixed_train(cfg, n_quads)}
            starting = {
                None: None,
                "triples": source / "sft" / "adapters.safetensors",
                "mixed": folder / "mixed_sft" / "sft" / "adapters.safetensors",
            }
            for name, (warmup, data) in BRANCHES.items():
                if not stage(folder / name, starting[warmup], pools[data], splits, cfg, deadline):
                    return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("runs/mixture"))
    parser.add_argument("--n-quads", type=int, default=300)
    parser.add_argument("--deadline", type=int, help="Unix time to pause at")
    args = parser.parse_args()
    if not cached():
        parser.error("Run the main experiment first to cache the same model")
    if not study(args.sources, args.out, args.n_quads, args.deadline):
        print("Paused. Use the same inputs to resume.")
        raise SystemExit(75)
