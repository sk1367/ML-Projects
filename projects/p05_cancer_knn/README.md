# 5. Cancer Classifier

Classifies breast tumours with k-nearest neighbours, with malignant coded as the positive class so recall means cancers caught. On the held-out set, tuned KNN reached ROC-AUC 0.995 and caught 36 of 42 cancers; plain logistic regression caught 39.

| | |
|---|---|
| **Topic** | K-nearest neighbours |
| **Files** | [cancer_knn.py](cancer_knn.py) |
| **Libraries** | NumPy, pandas, Matplotlib, scikit-learn |
| **Data** | scikit-learn built-in breast cancer dataset |
| **Changes from the course version** | One parallel grid search over k and weighting replaces 50 separate CV loops; dummy and logistic baselines; cancers caught and false alarms reported. |

## Run it

From the top folder of the repo:

```bash
python -m projects.p05_cancer_knn.cancer_knn
```

[Back to all projects](../../README.md)
