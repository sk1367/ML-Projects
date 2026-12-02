# 14. Predicting Income over $50K with Boosting

AdaBoost, gradient boosting and histogram gradient boosting compared on UCI Adult, with every model timed. HistGradientBoosting handles categories natively and stops early on its own validation split.

| | |
|---|---|
| **Topic** | AdaBoost and gradient boosting |
| **Files** | [boosting.py](boosting.py) |
| **Libraries** | pandas, Matplotlib, scikit-learn |
| **Data** | UCI Adult (downloaded and cached automatically) |
| **Changes from the course version** | HistGradientBoosting added; fit times measured; more predictive columns; AdaBoost tuning chart. |

## Notes

- HistGradientBoosting bins features once, so it is usually quicker and more accurate.
- AdaBoost is still tuned with a grid search, as in the course.

## Run it

From the top folder of the repo:

```bash
python -m projects.p14_income_boosting.boosting
```

[Back to all projects](../../README.md)
