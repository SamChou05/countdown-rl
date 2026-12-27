# Exploratory target sensitivity

Data seed 42, training and sampling seeds 7, 17, 29, 43, 61. Each seed contributes 150 test pairs. A is the original target. B is the next eligible target in increasing order, wrapping to the smallest. Both prompts use identical numbers, order and sampling seed.

Each model gets 4 draws per prompt. We score all 6,000 draws twice, once against the requested target and once against the other target. The gap is the first rate minus the second in percentage points. Identical answers to both prompts would produce a zero gap. A pair counts as solved only if both prompts get at least one correct answer within the same seed.

| Model | Requested | Other | Gap (pp) | Both within 4 |
|---|---:|---:|---:|---:|
| Base | 185/6000 (3.1%) | 150/6000 (2.5%) | +0.6 | 11/750 (1.5%) |
| SFT | 1167/6000 (19.4%) | 646/6000 (10.8%) | +8.7 | 203/750 (27.1%) |
| GRPO | 698/6000 (11.6%) | 524/6000 (8.7%) | +2.9 | 34/750 (4.5%) |
| SFT → GRPO | 1821/6000 (30.3%) | 811/6000 (13.5%) | +16.8 | 179/750 (23.9%) |

## Prompt → scoring target

| Model | A → A | A → B | B → B | B → A |
|---|---:|---:|---:|---:|
| Base | 104/3000 (3.5%) | 75/3000 (2.5%) | 81/3000 (2.7%) | 75/3000 (2.5%) |
| SFT | 611/3000 (20.4%) | 324/3000 (10.8%) | 556/3000 (18.5%) | 322/3000 (10.7%) |
| GRPO | 350/3000 (11.7%) | 290/3000 (9.7%) | 348/3000 (11.6%) | 234/3000 (7.8%) |
| SFT → GRPO | 808/3000 (26.9%) | 472/3000 (15.7%) | 1013/3000 (33.8%) | 339/3000 (11.3%) |
