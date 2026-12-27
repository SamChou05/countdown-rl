"""Sample an arithmetic puzzle or inspect the learning signal of a real training group."""

import argparse
import json
from pathlib import Path

from .losses import advantages
from .puzzles import Puzzle, grade, make_splits
from .report import ARMS


def explain(puzzle, responses):
    labels = [grade(puzzle, a) for a in responses]
    rewards = [int(label == "correct") for label in labels]
    adv = advantages(rewards)
    lines = [
        f"Make {puzzle.target} with {', '.join(map(str, puzzle.numbers))}.",
        "",
        "Verdict    Reward  Advantage  Response",
    ]
    for label, reward, a, answer in zip(labels, rewards, adv, responses, strict=True):
        lines.append(f"{label:10} {reward:^6}  {a:+9.3f}  {answer!r}")
    lines += [
        "",
        f"{sum(rewards)} of {len(responses)} correct.",
        "A mixed group gives a learning signal."
        if any(adv)
        else "All rewards tie. The trainer skips this group.",
    ]
    return "\n".join(lines)


def replay(folder, arm, step=None):
    """Without loading a model, inspect a recorded rollout and regrade it."""
    with (folder / "train.jsonl").open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["arm"] != arm or "responses" not in row:
                continue
            if (step is None and row["mixed"]) or step == row["step"]:
                puzzle = Puzzle(tuple(row["numbers"]), row["target"], "")
                return f"{ARMS[arm]}, step {row['step']}\n" + explain(puzzle, row["responses"])
    raise ValueError("No matching group. Specify a logged GRPO step or wait for a mixed group.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Use a local run's settings and adapter")
    parser.add_argument("--arm", choices=ARMS, default="base")
    parser.add_argument("--replay", action="store_true", help="Inspect a logged training group")
    parser.add_argument(
        "--step", type=int, help="Replay this step instead of the first mixed group"
    )
    parser.add_argument("--numbers", type=int, nargs="+", default=[2, 3, 7])
    parser.add_argument("--target", type=int, default=23)
    parser.add_argument("--draws", type=int, choices=range(2, 17), default=8)
    parser.add_argument("--seed", type=int, default=77)
    args = parser.parse_args()
    if args.replay:
        if args.run is None or args.arm not in ("grpo", "sft_grpo"):
            parser.error("Replay needs --run and either --arm grpo or --arm sft_grpo")
        try:
            print(replay(args.run, args.arm, args.step))
        except (ValueError, OSError) as e:
            parser.error(str(e))
        return
    if args.step is not None:
        parser.error("--step applies to --replay")
    if args.arm != "base" and args.run is None:
        parser.error("Supply --run to load trained adapters")
    if not 2 <= len(args.numbers) <= 4 or min(args.numbers) < 1 or max(args.numbers) > 20:
        parser.error("Use two to four integers between 1 and 20")
    import mlx.core as mx

    from .policy import load_policy, prompt, sample
    from .run import Config

    cfg = Config(**json.loads((args.run / "config.json").read_text())) if args.run else Config()
    adapter = args.run / args.arm / "adapters.safetensors" if args.arm != "base" else None
    if adapter and not adapter.is_file():
        parser.error(f"Missing adapter at {adapter}. Finish that training stage first.")
    model, tokenizer = load_policy(cfg.seed, adapter)
    examples = make_splits(cfg.data_seed, cfg.train_size, 0, 0, 0)["train"][: cfg.shots]
    puzzle = Puzzle(tuple(args.numbers), args.target, "")
    mx.random.seed(args.seed)
    _, responses = sample(
        model, tokenizer, prompt(tokenizer, puzzle, examples), args.draws, cfg.max_tokens
    )
    print(explain(puzzle, responses))


if __name__ == "__main__":
    main()
