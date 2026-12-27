# What changes with a second SFT epoch?

Training seeds 7, 17, 29, 43, 61. The second SFT epoch repeats the GRPO prompts in the same order and retains Adam state. Token counts and GPU time differ.

Sampled accuracy averages the four scores per puzzle. Pass@4 counts puzzles with a correct draw. Both metrics average equally over seeds. Differences use 95% percentile intervals from 5,000 paired puzzle resamples, conditional on these seeds.

## Validation (64 puzzles)

| Model | Sampled accuracy | Pass@4 |
|---|---:|---:|
| SFT | 20.3% | 48.7% |
| SFT twice | 24.8% | 57.5% |
| SFT → GRPO | 34.7% | 49.7% |

| Contrast | Δ accuracy (pp) [95% CI] | Δ pass@4 (pp) [95% CI] |
|---|---:|---:|
| SFT → GRPO vs SFT twice | +9.9 [+3.4, +17.0] | -7.8 [-15.9, +0.0] |
| SFT twice vs SFT | +4.5 [+2.5, +6.5] | +8.8 [+4.7, +13.4] |
| SFT → GRPO vs SFT | +14.4 [+7.4, +21.9] | +0.9 [-7.8, +9.7] |

## Test (150 puzzles)

| Model | Sampled accuracy | Pass@4 |
|---|---:|---:|
| SFT | 20.4% | 50.4% |
| SFT twice | 23.8% | 54.5% |
| SFT → GRPO | 26.9% | 41.9% |

| Contrast | Δ accuracy (pp) [95% CI] | Δ pass@4 (pp) [95% CI] |
|---|---:|---:|
| SFT → GRPO vs SFT twice | +3.2 [-0.7, +6.9] | -12.7 [-18.5, -6.9] |
| SFT twice vs SFT | +3.4 [+2.1, +4.7] | +4.1 [+0.8, +7.3] |
| SFT → GRPO vs SFT | +6.6 [+2.8, +10.5] | -8.5 [-14.3, -2.9] |

## Hard (150 puzzles)

| Model | Sampled accuracy | Pass@4 |
|---|---:|---:|
| SFT | 0.0% | 0.1% |
| SFT twice | 0.1% | 0.4% |
| SFT → GRPO | 0.0% | 0.1% |

| Contrast | Δ accuracy (pp) [95% CI] | Δ pass@4 (pp) [95% CI] |
|---|---:|---:|
| SFT → GRPO vs SFT twice | -0.1 [-0.3, +0.0] | -0.3 [-0.7, +0.0] |
| SFT twice vs SFT | +0.1 [-0.1, +0.3] | +0.3 [-0.3, +1.1] |
| SFT → GRPO vs SFT | +0.0 [-0.1, +0.1] | +0.0 [-0.4, +0.4] |
