# 10. Classifying Raisins with Hyperparameter Tuning

Compares grid search and random search on the raisin dataset, for a decision tree and for logistic regression. Each search reports how many model fits it needed and how long it took, which is the practical case for random search.

| | |
|---|---|
| **Topic** | Grid search and random search |
| **Files** | [raisins.py](raisins.py) |
| **Libraries** | pandas, SciPy, scikit-learn |
| **Data** | Raisin_Dataset.csv |
| **Changes from the course version** | Shared CV folds; fits and seconds measured; dummy baseline; one comparison table. |

## Notes

- The two raisin varieties are Kecimen and Besni.

## Run it

From the top folder of the repo:

```bash
python -m projects.p10_raisin_tuning.raisins
```

Put `Raisin_Dataset.csv` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
