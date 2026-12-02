# 13. Predicting Income over $50K with Random Forests

Random forests for income over $50K on UCI Adult, before and after adding an education band. One grid search per stage replaces a hand-written loop, and feature importance comes from permutation on the test set rather than impurity.

| | |
|---|---|
| **Topic** | Random forests |
| **Files** | [random_forest.py](random_forest.py) |
| **Libraries** | pandas, Matplotlib, scikit-learn |
| **Data** | UCI Adult (downloaded and cached automatically) |
| **Changes from the course version** | Removed nested n_jobs oversubscription; encoder inside the pipeline; permutation importance; run times reported. |

## Run it

From the top folder of the repo:

```bash
python -m projects.p13_income_random_forest.random_forest
```

[Back to all projects](../../README.md)
