# Four attempts on the three-number test

Three-number test · 150 puzzles × 5 seeds = 750 groups · 3,000 draws per model

![Share of groups with zero to four correct answers](outcomes.svg)

Each group pairs one puzzle with one seed (7, 17, 29, 43, 61). Accuracy gives credit for every correct answer. Pass@4 gives credit once per group, whether the model succeeds once or all four times.

Compared with SFT, SFT → GRPO recorded **+197** correct draws and **-64** groups solved at least once.

| Method | Sampled accuracy | Pass@4 | Four for four |
|---|---:|---:|---:|
| SFT | 611/3,000 (20.4%) | 378/750 (50.4%) | 22/750 (2.9%) |
| SFT → GRPO | 808/3,000 (26.9%) | 314/750 (41.9%) | 99/750 (13.2%) |

The ratio of four-for-four rates (SFT → GRPO divided by SFT) is 4.50×.

## Which groups had at least one correct answer?

| SFT only | SFT → GRPO only | Both | Neither |
|---:|---:|---:|---:|
| 158 | 94 | 220 | 278 |

The chart shows changes in percentage points (pp) calculated before rounding.
