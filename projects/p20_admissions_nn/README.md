# 20. Deep Learning Regression with Admissions Data

Neural network regression for graduate admissions, tuned by random search with early stopping, and benchmarked against plain linear regression.

| | |
|---|---|
| **Topic** | Neural network regression and tuning |
| **Files** | [admissions.py](admissions.py) |
| **Libraries** | pandas, SciPy, Matplotlib, scikit-learn, TensorFlow, scikeras |
| **Data** | admissions_data.csv |
| **Changes from the course version** | Random search instead of a full grid; scaling inside the pipeline; linear regression benchmark. |

## Notes

- Tuning runs inside cross-validation, through scikeras.
- The table has 500 rows and seven mostly linear predictors, so linear regression is hard to beat.

## Run it

From the top folder of the repo:

```bash
python -m projects.p20_admissions_nn.admissions
```

Put `admissions_data.csv` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
