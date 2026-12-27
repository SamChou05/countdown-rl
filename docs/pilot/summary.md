# Paired comparison

Data seed 42. Sampled accuracy averages the fraction of 4 draws correct per puzzle. Pass@4 counts puzzles solved at least once in those draws. Each puzzle and training seed has equal weight.

Differences are in percentage points with 95% percentile bootstrap intervals. Each of 5,000 resamples draws puzzles with replacement, keeping all models and seeds paired (bootstrap seed 42). Intervals are conditional on these training seeds. A zero-width interval can occur when every observed difference is identical.

## Validation (64 puzzles)

| Model | Mean accuracy | Pass@4 | Seed 7 accuracy |
|---|---:|---:|---:|
| Base | 3.9% | 12.5% | 3.9% |
| SFT | 14.8% | 37.5% | 14.8% |
| GRPO | 14.5% | 29.7% | 14.5% |
| SFT → GRPO | 25.0% | 46.9% | 25.0% |

| Contrast | Δ accuracy (pp) [95% CI] | Δ pass@4 (pp) [95% CI] |
|---|---:|---:|
| SFT → GRPO vs SFT | +10.2 [+3.1, +17.2] | +9.4 [-4.7, +23.4] |
| GRPO vs Base | +10.5 [+4.3, +17.2] | +17.2 [+6.2, +29.7] |
