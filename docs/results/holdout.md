# Fresh four-number puzzles

5 seeds × 850 new puzzles × four draws per recipe. All adapters are frozen. The primary comparison is F versus C on sampled accuracy. The other comparisons and outcomes are secondary.

| Recipe | SFT | GRPO | Correct draws | Valid draws | Pass@4 |
|---|---|---|---:|---:|---:|
| C | Mixed | — | 352/17,000 (2.07%) | 13,408/17,000 (78.87%) | 322/4,250 (7.58%) |
| D | Mixed | Three | 324/17,000 (1.91%) | 6,322/17,000 (37.19%) | 232/4,250 (5.46%) |
| E | Three | Mixed | 21/17,000 (0.12%) | 162/17,000 (0.95%) | 13/4,250 (0.31%) |
| F | Mixed | Mixed | 708/17,000 (4.16%) | 13,648/17,000 (80.28%) | 430/4,250 (10.12%) |

Differences in percentage points with 95% paired intervals over puzzles, conditional on the evaluated seeds. Three uses triples exclusively. Mixed includes 300 four-number puzzles out of 1,500 training examples per indicated stage.

| Contrast | Δ accuracy | Δ validity | Δ pass@4 |
|---|---:|---:|---:|
| F − C | +2.1 [+1.5, +2.7] | +1.4 [+0.3, +2.5] | +2.5 [+1.2, +3.9] |
| F − E | +4.0 [+3.4, +4.7] | +79.3 [+78.2, +80.4] | +9.8 [+8.4, +11.2] |
| F − D | +2.3 [+1.8, +2.8] | +43.1 [+41.9, +44.3] | +4.7 [+3.6, +5.7] |
