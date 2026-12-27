# GRPO changed which puzzles the model could solve

After supervised fine-tuning (SFT), adding GRPO gave **197 more correct answers** across 3,000 three-number attempts. It also left **64 more groups with no correct answer**. Each group consists of four attempts on one puzzle by one training seed.

This matters when choosing how to use the model. Among the four main models at temperature 1, SFT → GRPO scored best if we drew one answer at random. If we could draw four and keep any answer the verifier accepted, SFT alone solved the most groups. An additional supervised epoch did even better on that second measure.

![Grouped results for four tries at each test puzzle](outcomes.svg)

## Main comparison

Each model faced the same 150 three-number puzzles and 150 four-number puzzles. “Unseen” means their operand combinations were held out of this experiment’s training data. We cannot check which arithmetic examples Qwen saw during pretraining. We repeated training and sampling with seeds 7, 17, 29, 43 and 61. Every row below includes all five seeds, giving 750 puzzle–seed groups for each length. **Valid** means the answer uses every supplied number exactly once with legal syntax. **Correct** also requires hitting the target. **Pass@4** counts groups where at least one attempt was correct.

| Training | Valid triples | Correct triples | Pass@4 on triples | Valid four-number draws | Correct four-number draws |
|---|---:|---:|---:|---:|---:|
| Original model | 996/3,000 | 104/3,000 (3.5%) | 92/750 (12.3%) | 1,441/3,000 | 10/3,000 |
| SFT | 2,913/3,000 | 611/3,000 (20.4%) | 378/750 (50.4%) | 70/3,000 | 1/3,000 |
| GRPO | 2,766/3,000 | 350/3,000 (11.7%) | 154/750 (20.5%) | 405/3,000 | 5/3,000 |
| SFT → GRPO | 2,956/3,000 | 808/3,000 (26.9%) | 314/750 (41.9%) | 15/3,000 | 1/3,000 |

The [prespecified comparison](../experiment.md) between SFT → GRPO and SFT showed a gain of **6.6 percentage points** in sampled accuracy on triples (95% paired interval +2.8 to +10.5). Accuracy rose in all five seeds. The secondary pass@4 metric fell **8.5 points** (−14.3 to −2.9). The changes use unrounded counts. We resampled puzzle IDs while keeping all models and seeds paired. These intervals describe uncertainty over puzzles conditional on the five seeds.

The distribution explains the tradeoff. SFT alone got all four attempts right on 22 groups. SFT → GRPO did so on 99 groups. But it also missed all four attempts more often. Of the groups that SFT solved at least once, 158 went unsolved after GRPO. The reverse happened in 94 groups. [See the paired counts](outcomes.md).

## What training changed

Without a supervised warm-up, only 1,798 of 7,500 training groups contained both a success and a failure. After SFT, 3,341 groups did. The two GRPO stages processed the same number of prompts but took 3,596 and 6,682 optimizer steps, respectively. The number of usable reward signals is part of the effect we measured.

Results on four-number puzzles show a large cost. The two-stage model produced a legal expression with all four inputs in only 15 out of 3,000 attempts. Of the remaining answers, 2,977 used the wrong numbers and eight failed the syntax check. None hit the length cap. The main experiment offers little evidence of transfer to a new puzzle length.

## What if we give SFT another epoch?

In a [separate control](continued.md), we continued from the exact SFT checkpoint, including its optimizer state, and trained on the same 1,500 prompts in the same order as the GRPO stage. This matches the number of extra prompts. GRPO still generated and scored eight responses per prompt, so computation and supervision differ.

The second SFT epoch reached **23.8%** sampled accuracy (713/3,000) and **54.5%** pass@4 (409/750). SFT → GRPO led by 3.2 percentage points on sampled accuracy, but the paired 95% interval ranged from −0.7 to +6.9 points. The data do not establish which of those two recipes has better single-draw accuracy. With four attempts, SFT twice led by 12.7 points (95% interval +6.9 to +18.5).

## Does the model use the target?

We [changed only the target](targets.md) to another solvable number for each held-out triple. Each draw was graded twice, once against the requested target and once against the alternate target. SFT → GRPO hit the requested target on 30.3% of draws and the other target on 13.5%. The original model scored 3.1% and 2.5%. This is evidence that the learned outputs respond to the target. It does not explain how the model chooses its arithmetic.

## Why demonstrations matter on longer puzzles

After noticing the drop on four-number puzzles, we [replaced 300 of 1,500 training prompts](../mixture.md) with four-number puzzles during SFT, GRPO or both. The evaluation reused our original puzzles, so this is exploratory. The [full comparison](mixture.md) includes paired intervals and reward counts.

| When the model saw four numbers | Valid on four numbers | Correct on four numbers | Correct on three numbers |
|---|---:|---:|---:|
| Neither stage | 0.5% | 1/3,000 | 26.9% |
| SFT only, then GRPO on triples | 37.9% | 1.3% | 25.1% |
| GRPO only, after SFT on triples | 1.4% | 0.1% | 26.8% |
| Both stages | 80.0% | 3.6% | 26.5% |

The two branches that used four numbers in GRPO attempted exactly the same puzzles. With demonstrations of triples only, **5 of 1,500** four-number groups had mixed rewards. With longer demonstrations too, **255 of 1,500** did. The difference matters because the optimizer skips groups that score all zeros or all ones. In this experiment, the examples helped the model attempt the right kind of expression often enough to receive useful feedback. Arithmetic accuracy remained low.

## Did that finding hold up on new puzzles?

We froze the four mixed-length recipes and scored [850 previously unused four-number puzzles](holdout.md). These puzzles were excluded from development and the earlier 150-puzzle comparison. Each seed answered four times per puzzle. The [predefined contrast](../mixture.md#check-on-fresh-puzzles) added mixed GRPO to the mixed SFT model.

- **Mixed SFT** reached 2.07% accuracy (352/17,000 draws).
- **Mixed SFT → mixed GRPO** reached 4.16% (708/17,000), a gain of 2.1 points with a 95% paired interval from +1.5 to +2.7 points. It solved 10.12% of groups in four tries.
- **Triple-only SFT → mixed GRPO** reached 0.12% (21/17,000). Giving the model four-number examples during the supervised stage made a large difference to validity.

Four-number performance stayed low even under the best recipe in this check. Training used the same length as the new puzzles, so the gain shows generalization to fresh combinations at a familiar length.

## Can more varied sampling recover coverage?

In a [separate decoding experiment](sampling.md), the original SFT and SFT → GRPO adapters each generated 16 fresh draws per test puzzle at each of four temperatures. At temperature 1 the SFT model averaged **9.02 distinct valid expressions** per 16 draws, versus **3.29** for SFT → GRPO. We counted strings after removing whitespace, so equivalent arithmetic can count as different.

For the two-stage model, increasing temperature from 1.0 to 1.3 raised estimated pass@4 from 41.0% to 43.2% while accuracy slipped from 26.6% to 25.7%. SFT alone reached 79.7% pass@16 at temperature 1.0. The best observed pass@16 for SFT → GRPO was 59.1% at 1.6. These figures are exploratory. The [sampling protocol](../sampling.md) explains the difference between the 16-draw estimates and the main four-draw experiment.

## Audit the result

- [Paired estimates and individual seeds](summary.md) include validation, test and four-number results. For very small rates, use the counts above because the generated report rounds to one decimal place.
- [Per-puzzle counts](puzzles.csv) contain one row per training seed, model, split and puzzle. [Training counts](training.csv) include each stage's optimizer updates and training time, excluding evaluation.
- [The pilot](../pilot/README.md) helped check the setup on validation puzzles. It is excluded from the main results.

The evidence exporter regenerated every puzzle and checked the saved grades against 29,120 evaluation answers and 120,000 GRPO training answers. The raw model responses and adapters stay local.

Regenerate the main reports in a separate directory after the five runs finish.

```bash
uv run --locked python -m countdown.evidence --out runs/audit --training runs/main/seed-*/
uv run --locked python -m countdown.outcomes runs/audit
uv run --locked python -m countdown.compare runs/main/seed-*/ > runs/audit/summary.md
```

If you have the original completed main and follow-up runs, `./scripts/verify-results.sh` rebuilds these tables and the outcome chart offline. It compares all ten generated files with the committed versions and ignores elapsed seconds in the training table. This is an integrity check for the recorded experiment. A new training run on a different device or software version can produce different samples.
