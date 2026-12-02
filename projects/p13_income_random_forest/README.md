# 13. Predicting Income over $50K with Random Forests

Random forests for income over $50K on UCI Adult, before and after adding an education band. One grid search per stage replaces a hand-written loop, and feature importance comes from permutation on the test set rather than impurity.

| | |
|---|---|
| **Topic** | Random forests |
| **Files** | [random_forest.py](random_forest.py) |
| **Libraries** | pandas, Matplotlib, scikit-learn |
| **Data** | UCI Adult (downloaded and cached automatically) |
| **Changes from the course version** | Removed nested n_jobs oversubscription; encoder inside the pipeline; permutation importance; run times reported. |

## Notes

- The course code ran `n_jobs=-1` inside `n_jobs=-1`, which oversubscribes the CPU and runs slower.
- The encoder copes with unseen categories in new data, which `pd.get_dummies` may not.
- Impurity importance favours continuous, many-valued columns and can mislead.

## Run it

From the top folder of the repo:

```bash
python -m projects.p13_income_random_forest.random_forest
```

[Back to all projects](../../README.md)
