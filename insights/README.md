# Is the lower error driven by a single fold?

[Project overview](../README.md) · [Fold results](../reports/folds.csv) · [Missing-history groups](../reports/slices.csv) · [Study design](../docs/METHOD.md)

**Adding credit history and its missing-value indicator lowers Brier error in all five folds.** The size of the improvement varies by nearly a factor of three. Fold 1 improves by 0.0306 and fold 4 improves by 0.0901.

![All five held-out folds have lower Brier error with the added history information. Fold 4 has the largest change.](result.svg)

The Brier score averages the squared difference between a probability and a binary archive label. I subtract the expanded model's error from the four-field baseline on each held-out fold. Weighting the differences by fold size gives a reduction of about 0.064 across 614 rows.

**Interpretation.** Shared training examples make the five results dependent. They show consistency in this partitioning, with little improvement for the 50 records missing history. These labels describe past decisions and contain no observed repayment outcome.

## Reproduce the comparison

Run from the repository root with Python 3.11 or newer. The [calculation](review.py) reads the committed data directly and uses only the standard library.

```sh
python -m insights.review
python -m unittest insights.test_review
python -m insights.review --check
```

The [tests](test_review.py) cover the calculation and invalid inputs. The final command checks the saved figure. After reviewing a change to the data or method, run `python -m insights.review --write` to refresh it.
