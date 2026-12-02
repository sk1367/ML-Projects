# 4. Predicting Credit Card Fraud

Detects fraud in simulated mobile-money transactions (PaySim). Logistic regression is compared with gradient boosting and a dummy model, and the alert threshold is chosen on a validation split to minimise expected cost: a missed fraud loses its amount, a false alarm costs a review.

| | |
|---|---|
| **Topic** | Logistic regression |
| **Files** | [fraud.py](fraud.py) |
| **Libraries** | NumPy, pandas, Matplotlib, scikit-learn |
| **Data** | transactions_modified.csv |
| **Changes from the course version** | Train, validation and test splits; cost-based threshold instead of 0.5; new 'account drained' feature; new transactions go through the same feature code. |

## Notes

- The data is a sample of PaySim, so this is transaction fraud rather than card fraud.
- Scaling lives inside the pipeline, so new transactions are only ever transformed.
- A false alarm costs one manual review. The test split is used once, at the end.

## Run it

From the top folder of the repo:

```bash
python -m projects.p04_fraud_detection.fraud
```

Put `transactions_modified.csv` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
