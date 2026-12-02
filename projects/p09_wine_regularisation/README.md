# 9. Predicting Wine Quality

Regularised logistic regression for good vs not-good wine. L1 and L2 are tuned on the same folds and compared with no penalty and a dummy model, and an L1 coefficient path shows which features drop out first as the penalty grows.

| | |
|---|---|
| **Topic** | Regularisation (L1 and L2) |
| **Files** | [wine.py](wine.py) |
| **Libraries** | NumPy, pandas, Matplotlib, scikit-learn |
| **Data** | wine_quality.csv |
| **Changes from the course version** | Moved off the deprecated penalty argument (scikit-learn 1.8); every model is a pipeline; L1 path chart. |

## Notes

- The data file needs a binary `quality` column.
- Strength is set with `C` and the L1/L2 mix with `l1_ratio`.

## Run it

From the top folder of the repo:

```bash
python -m projects.p09_wine_regularisation.wine
```

Put `wine_quality.csv` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
