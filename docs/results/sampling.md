# How does temperature affect puzzle coverage?

Exploratory comparison on 150 held-out triples. Seeds 7, 17, 29, 43, 61. Each condition drew 12,000 responses.

Pass@4 averages the chance of at least one success in four uniformly selected draws out of 16. Pass@16 counts puzzle and seed pairs with any success. Distinct counts unique valid strings per 16 draws, ignoring whitespace. All conditions use new draws.

| Model | Temperature | Accuracy | Pass@4 | Pass@16 | Valid | Distinct |
|---|---:|---:|---:|---:|---:|---:|
| SFT | 0.7 | 20.3% | 47.4% | 77.5% | 99.0% | 7.91 |
| SFT → GRPO | 0.7 | 27.3% | 38.3% | 46.5% | 99.2% | 2.62 |
| SFT | 1.0 | 18.1% | 46.1% | 79.7% | 96.9% | 9.02 |
| SFT → GRPO | 1.0 | 26.6% | 41.0% | 52.0% | 98.7% | 3.29 |
| SFT | 1.3 | 15.0% | 41.6% | 78.4% | 87.8% | 9.26 |
| SFT → GRPO | 1.3 | 25.7% | 43.2% | 57.6% | 96.9% | 4.01 |
| SFT | 1.6 | 8.4% | 27.4% | 63.6% | 52.0% | 6.53 |
| SFT → GRPO | 1.6 | 21.0% | 41.7% | 59.1% | 81.8% | 4.36 |
