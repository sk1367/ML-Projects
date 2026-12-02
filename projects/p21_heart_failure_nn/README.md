# 21. Deep Learning Classification with Heart Failure Data

Heart failure mortality with a neural network and a logistic regression baseline. The course model used time, the length of follow-up, which ends early when a patient dies; it is excluded by default and the script shows the score with and without it.

| | |
|---|---|
| **Topic** | Neural network classification |
| **Files** | [heart_failure.py](heart_failure.py) |
| **Libraries** | NumPy, pandas, scikit-learn, TensorFlow |
| **Data** | heart_failure.csv |
| **Changes from the course version** | Leaky time feature removed; repeated stratified CV for 299 patients; logistic baseline; accepts text or 0/1 columns. |

## Run it

From the top folder of the repo:

```bash
python -m projects.p21_heart_failure_nn.heart_failure
```

Put `heart_failure.csv` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
