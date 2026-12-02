# 2. Transforming Data into Features

Turns raw clothing reviews into a numeric feature matrix. Stateless cleaning (rating map, calendar features) is kept apart from the steps that learn from data (scaling, one-hot encoding), which sit in a ColumnTransformer fitted on training rows only.

| | |
|---|---|
| **Topic** | Feature engineering |
| **Files** | [features.py](features.py) |
| **Libraries** | pandas, scikit-learn |
| **Data** | reviews.csv |
| **Changes from the course version** | Fitted steps learn from training rows only and can be reused on new reviews; the course version scaled the whole dataset at once. |

## Run it

From the top folder of the repo:

```bash
python -m projects.p02_review_features.features
```

Put `reviews.csv` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
