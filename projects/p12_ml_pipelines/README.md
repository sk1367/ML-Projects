# 12. Building ML Pipelines

One pipeline from raw clinical records to a tuned model for bone marrow transplant survival: imputation, encoding, scaling, optional PCA and the classifier are cross-validated together. The search also swaps the classifier between logistic regression and a random forest.

| | |
|---|---|
| **Topic** | scikit-learn pipelines |
| **Files** | [pipelines.py](pipelines.py) |
| **Libraries** | pandas, SciPy, scikit-learn |
| **Data** | bone-marrow.arff |
| **Changes from the course version** | PCA size searched as share of variance kept; survival_time excluded as an after-the-fact column; ROC-AUC against a dummy baseline. |

## Notes

- The PCA options are 0.80, 0.90 or 0.95 of the variance kept, or no PCA. Fixed component counts can exceed the number of columns.

## Run it

From the top folder of the repo:

```bash
python -m projects.p12_ml_pipelines.pipelines
```

Put `bone-marrow.arff` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
