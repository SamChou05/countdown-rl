# When does GRPO get a chance to learn?

In 30 minutes, follow one recorded answer from reward to gradient, then train
with half as many attempts per puzzle. Work from the repository root on an
Apple Silicon Mac. Allow extra time for the first download and pilot run.

## 0–5 min · Predict the reward

Use the existing `runs/pilot` if complete. On a fresh checkout, generate it first.

```bash
uv run --locked python -m countdown.run configs/pilot.json runs/pilot
```

At GRPO step 10 in the [recorded pilot](pilot/README.md), the model had to
make **30** with **6, 11, 6**. Give each response a 0 or 1 before you replay it.

| Attempt | Response |
|---|---|
| 1 | `25 * (11 - 6) + 6` |
| 6 | `6 * (11 - 6)` |
| 7 | `6 * (11 - 6) = 6 * 5 = 30` |

Which attempts should become more likely? Would you reward the explanation?

```bash
uv run --locked python -m countdown.play --run runs/pilot --arm grpo --replay --step 10
```

**Check your prediction.** Only attempt 6 earned 1. Attempt 1 invented a number.
Attempt 7 got the math right but broke the expression-only rule. The eight
rewards have mean 0.125 and population standard deviation about 0.331. Subtract
the mean and divide by that deviation to get **+2.646** for the winner and
**−0.378** for each other answer. In PyTorch terms, use `std(correction=0)`.
If your samples differ, use your replay's scores for the next step.

## 5–10 min · Keep just the first four attempts

Predict whether the trainer would still update at step 10. Then count how
many of the 300 recorded groups would still contain both rewards.

```bash
uv run --locked python - <<'PY'
import json
from countdown.losses import advantages

with open("runs/pilot/train.jsonl") as log:
    groups = {r["step"]: r["grades"] for r in map(json.loads, log) if r["arm"] == "grpo"}
for n in (8, 4):
    scores = {i: advantages([int(g == "correct") for g in grades[:n]])
              for i, grades in groups.items()}
    print(n, "attempts, step 10", [round(a, 3) for a in scores[10]])
    print(sum(any(a) for a in scores.values()), "mixed groups out of", len(groups))
PY
```

The recorded pilot had 76 mixed groups with eight attempts and 45 when we
kept just the first four. At step 10 the
first four rewards all tie at zero, so every advantage becomes zero. This
exercise only rescored saved answers. A real training run can take a different
path as soon as the sampled answers or updates change.

## 10–25 min · Train a four-attempt variant

Change only `group_size` in a local copy. Both runs have the same training
prompts, seed and 64 validation puzzles. The test and hard splits stay off.

```bash
uv run --locked python - <<'PY'
import json
from pathlib import Path

cfg = json.loads(Path("configs/pilot.json").read_text())
cfg["group_size"] = 4
Path("runs/lab-g4.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
uv run --locked python -m countdown.run runs/lab-g4.json runs/lab-g4
```

While it trains, find the early return in [`grpo_step`](../countdown/training.py).
Why might an Adam step with a zero gradient still change the weights?

## 25–30 min · Compare the runs

```bash
uv run --locked python - <<'PY'
import json
from pathlib import Path

for folder in (Path("runs/pilot"), Path("runs/lab-g4")):
    with (folder / "train.jsonl").open() as log:
        rows = [r for r in map(json.loads, log) if r["arm"] == "grpo"]
    mixed = sum(r["mixed"] for r in rows)
    positive = sum(r.get("grad_norm", 0) > 0 for r in rows)
    with (folder / "eval.jsonl").open() as log:
        grades = [g for r in map(json.loads, log) if r["arm"] == "grpo"
                  and r["split"] == "val" for g in r["grades"]]
    print(folder, len(rows), "groups,", mixed, "mixed,", positive, "with nonzero final grad,",
          f"{grades.count('correct') / len(grades):.1%} validation accuracy")
PY
```

Skipped groups have no gradient measurement. For each mixed group, the log
records the norm from the second optimizer step. Adam can carry momentum from
previous updates, so the trainer skips tied groups entirely.

Did fewer attempts reduce the number of groups with a nonzero gradient?
Did validation accuracy move in the same direction? The pilot generated 2,400
answers per GRPO stage and the variant generated 1,200. This comparison fixes
prompt count and changes the generation budget. One seed gives you a hypothesis
to test next.

<details>
<summary>Compare your measurements with the local reference run</summary>

On the M2 Max, the fresh four-attempt run had **54 of 300** groups with a
nonzero final gradient. The eight-attempt run had **76 of 300**. GRPO-only
validation accuracy was 13.3% and 14.5% respectively. These are single-seed
measurements. The difference is too small to choose a group size confidently.

Why were there 54 useful groups in the new run but only 45 in the first-four
replay? The replay holds every answer fixed. The new run draws tokens from an
evolving policy. Changing the batch shape can also change which random draws
reach each response.

</details>
