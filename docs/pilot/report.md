# Countdown experiment

## Evaluation

First try counts the first sampled response per puzzle. Pass@k counts puzzles solved at least once in k draws. The 95% Wilson interval covers first-try accuracy across puzzles within this run. It does not measure variation across training seeds.

Validity requires a legal expression using exactly the supplied numbers. The last two columns count all draws. A dash means no eligible draws.

### Validation

| Model | First try | 95% interval | Pass@4 | Valid | Correct given valid |
|---|---:|---:|---:|---:|---:|
| Base | 2/64 (3.1%) | 0.9%–10.7% | 8/64 (12.5%) | 76/256 (29.7%) | 10/76 (13.2%) |
| SFT | 11/64 (17.2%) | 9.9%–28.2% | 24/64 (37.5%) | 240/256 (93.8%) | 38/240 (15.8%) |
| GRPO | 10/64 (15.6%) | 8.7%–26.4% | 19/64 (29.7%) | 250/256 (97.7%) | 37/250 (14.8%) |
| SFT → GRPO | 16/64 (25.0%) | 16.0%–36.8% | 30/64 (46.9%) | 245/256 (95.7%) | 64/245 (26.1%) |

First draws on puzzle 0 with [6, 14, 1] → 70

    Base         numbers  7 * (6 + 14)
    SFT          wrong    (14*6)-1
    GRPO         wrong    14 * (6 + 1)
    SFT → GRPO   correct  14*(6-1)

## Training

Averages by step. Skipped steps count toward time and rewards, but not loss. Mixed groups contain more than one reward. A dash means no observations.

| Model | Steps logged | Skipped | Seconds | Window | Loss | Reward | Mixed groups |
|---|---:|---:|---:|---|---:|---:|---:|
| SFT | 150 | 0 | 18.0 | 1–20 | 0.6596 | — | — |
|  | | |  | 131–150 | 0.3967 | — | — |
| GRPO | 300 | 224 | 161.0 | 1–20 | -0.0066 | 5.6% | 25.0% |
|  | | |  | 281–300 | -0.0034 | 13.1% | 20.0% |
| SFT → GRPO | 300 | 139 | 249.6 | 1–20 | -0.0050 | 16.2% | 55.0% |
|  | | |  | 281–300 | -0.0027 | 25.6% | 45.0% |
