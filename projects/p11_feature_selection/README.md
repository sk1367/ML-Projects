# 11. Wrapper Methods

Forward, backward and recursive feature elimination on the obesity survey. The label is defined from BMI, so any selector rediscovers height and weight; a second run removes them and asks what lifestyle answers alone can predict.

| | |
|---|---|
| **Topic** | Feature selection |
| **Files** | [wrapper_methods.py](wrapper_methods.py) |
| **Libraries** | pandas, scikit-learn |
| **Data** | obesity.csv |
| **Changes from the course version** | scikit-learn's SequentialFeatureSelector inside a pipeline replaces mlxtend, so scaling happens inside each fold; lifestyle-only question. |

## Notes

- BMI is computed from height and weight, which is why the second run drops both.

## Run it

From the top folder of the repo:

```bash
python -m projects.p11_feature_selection.wrapper_methods
```

Put `obesity.csv` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
