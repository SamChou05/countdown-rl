# Paired comparison

Data seed 42. Sampled accuracy averages the fraction of 4 draws correct per puzzle. Pass@4 counts puzzles solved at least once in those draws. Each puzzle and training seed has equal weight.

Differences are in percentage points with 95% percentile bootstrap intervals. Each of 5,000 resamples draws puzzles with replacement, keeping all models and seeds paired (bootstrap seed 42). Intervals are conditional on these training seeds. A zero-width interval can occur when every observed difference is identical.

## Validation (64 puzzles)

| Model | Mean accuracy | Pass@4 | Seed 7 accuracy | Seed 17 accuracy | Seed 29 accuracy | Seed 43 accuracy | Seed 61 accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 4.1% | 11.6% | 3.9% | 3.9% | 4.3% | 3.9% | 4.3% |
| SFT | 20.3% | 48.7% | 21.1% | 21.9% | 20.3% | 21.1% | 17.2% |
| GRPO | 13.2% | 23.1% | 9.0% | 19.1% | 19.1% | 12.9% | 5.9% |
| SFT → GRPO | 34.7% | 49.7% | 37.1% | 34.4% | 33.2% | 34.4% | 34.4% |

| Contrast | Δ accuracy (pp) [95% CI] | Δ pass@4 (pp) [95% CI] |
|---|---:|---:|
| SFT → GRPO vs SFT | +14.4 [+7.4, +21.9] | +0.9 [-7.8, +9.7] |
| GRPO vs Base | +9.1 [+5.2, +13.5] | +11.6 [+5.0, +18.1] |

## Test (150 puzzles)

| Model | Mean accuracy | Pass@4 | Seed 7 accuracy | Seed 17 accuracy | Seed 29 accuracy | Seed 43 accuracy | Seed 61 accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 3.5% | 12.3% | 4.0% | 3.3% | 3.3% | 3.7% | 3.0% |
| SFT | 20.4% | 50.4% | 20.2% | 23.0% | 19.5% | 22.5% | 16.7% |
| GRPO | 11.7% | 20.5% | 10.2% | 12.8% | 13.7% | 12.0% | 9.7% |
| SFT → GRPO | 26.9% | 41.9% | 31.0% | 28.3% | 23.3% | 26.2% | 25.8% |

| Contrast | Δ accuracy (pp) [95% CI] | Δ pass@4 (pp) [95% CI] |
|---|---:|---:|
| SFT → GRPO vs SFT | +6.6 [+2.8, +10.5] | -8.5 [-14.3, -2.9] |
| GRPO vs Base | +8.2 [+5.8, +10.6] | +8.3 [+3.9, +12.5] |

## Hard (150 puzzles)

| Model | Mean accuracy | Pass@4 | Seed 7 accuracy | Seed 17 accuracy | Seed 29 accuracy | Seed 43 accuracy | Seed 61 accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.3% | 1.3% | 0.3% | 0.5% | 0.2% | 0.5% | 0.2% |
| SFT | 0.0% | 0.1% | 0.0% | 0.2% | 0.0% | 0.0% | 0.0% |
| GRPO | 0.2% | 0.7% | 0.3% | 0.2% | 0.3% | 0.0% | 0.0% |
| SFT → GRPO | 0.0% | 0.1% | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% |

| Contrast | Δ accuracy (pp) [95% CI] | Δ pass@4 (pp) [95% CI] |
|---|---:|---:|
| SFT → GRPO vs SFT | +0.0 [-0.1, +0.1] | +0.0 [-0.4, +0.4] |
| GRPO vs Base | -0.2 [-0.5, +0.1] | -0.7 [-1.9, +0.5] |
