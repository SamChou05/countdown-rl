# Does training on four numbers help?

Stages marked **Three** use only three-number puzzles. In **Mixed** stages, four-number puzzles replace 300 of 1,500 prompts. Only A and B face a new puzzle length on the four-number test. Data seed 42. Training seeds 7, 17, 29, 43, 61.

Accuracy counts correct draws. Validity counts legal expressions using all supplied numbers exactly once, even if the result is wrong. Pass@4 counts puzzles solved at least once in 4 draws per seed. Puzzles and seeds receive equal weight.

Differences are in percentage points. The 95% percentile intervals use 5,000 paired puzzle resamples with the training seeds held fixed. These exploratory intervals have no adjustment for multiple comparisons. Prompt counts within a stage are matched, but token counts and optimizer updates can differ.

## Three-number test

150 puzzles · 3,000 draws per recipe

| Recipe | SFT | GRPO | Accuracy | Validity | Pass@4 |
|---|---|---|---:|---:|---:|
| A | Three | — | 20.4% | 97.1% | 50.4% |
| B | Three | Three | 26.9% | 98.5% | 41.9% |
| C | Mixed | — | 17.8% | 95.0% | 46.3% |
| D | Mixed | Three | 25.1% | 97.8% | 40.3% |
| E | Three | Mixed | 26.8% | 98.2% | 42.3% |
| F | Mixed | Mixed | 26.5% | 98.2% | 42.4% |

| Contrast | Change | Δ accuracy (pp) [95% CI] | Δ validity (pp) [95% CI] |
|---|---|---:|---:|
| C − A | Mix SFT without GRPO | -2.6 [-3.9, -1.3] | -2.1 [-3.0, -1.3] |
| D − B | Mix SFT before three-number GRPO | -1.8 [-4.0, +0.1] | -0.8 [-1.6, -0.0] |
| E − B | Mix GRPO after three-number SFT | -0.1 [-1.6, +1.3] | -0.4 [-0.9, +0.1] |
| F − B | Mix both stages | -0.4 [-2.7, +1.7] | -0.3 [-1.1, +0.4] |
| F − D | Mix GRPO after mixed SFT | +1.4 [-0.2, +3.1] | +0.5 [-0.1, +1.1] |

## Four-number test

150 puzzles · 3,000 draws per recipe

| Recipe | SFT | GRPO | Accuracy | Validity | Pass@4 |
|---|---|---|---:|---:|---:|
| A | Three | — | 0.0% | 2.3% | 0.1% |
| B | Three | Three | 0.0% | 0.5% | 0.1% |
| C | Mixed | — | 1.8% | 78.0% | 6.5% |
| D | Mixed | Three | 1.3% | 37.9% | 3.2% |
| E | Three | Mixed | 0.1% | 1.4% | 0.1% |
| F | Mixed | Mixed | 3.6% | 80.0% | 8.9% |

| Contrast | Change | Δ accuracy (pp) [95% CI] | Δ validity (pp) [95% CI] |
|---|---|---:|---:|
| C − A | Mix SFT without GRPO | +1.8 [+1.2, +2.4] | +75.7 [+73.7, +77.7] |
| D − B | Mix SFT before three-number GRPO | +1.3 [+0.6, +2.2] | +37.4 [+34.1, +40.7] |
| E − B | Mix GRPO after three-number SFT | +0.1 [-0.1, +0.4] | +0.9 [+0.4, +1.5] |
| F − B | Mix both stages | +3.6 [+2.2, +5.1] | +79.5 [+76.8, +82.1] |
| F − D | Mix GRPO after mixed SFT | +2.3 [+1.3, +3.5] | +42.2 [+39.3, +45.1] |

## Which training puzzles gave a learning signal?

A group contributes an update only if it contains both correct and incorrect answers. Counts include every training group, even those skipped by the optimizer.

| Recipe | Operands | Groups | Mixed rewards | Valid draws | Correct draws |
|---|---:|---:|---:|---:|---:|
| B | 3 | 7,500 | 3,341 (44.5%) | 58,987/60,000 | 18,995/60,000 |
| D | 3 | 7,500 | 3,483 (46.4%) | 58,906/60,000 | 17,555/60,000 |
| E | 3 | 6,000 | 2,853 (47.5%) | 47,177/48,000 | 15,216/48,000 |
| E | 4 | 1,500 | 5 (0.3%) | 124/12,000 | 8/12,000 |
| F | 3 | 6,000 | 2,777 (46.3%) | 47,125/48,000 | 14,582/48,000 |
| F | 4 | 1,500 | 255 (17.0%) | 9,323/12,000 | 482/12,000 |
