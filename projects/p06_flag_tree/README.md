# 6. Find the Flag!

Predicts whether a flag belongs to a European or Oceanian country from its colours and shapes. Tree depth, pruning and split criterion are tuned by stratified cross-validation, and balanced accuracy is compared with a dummy model because the target is imbalanced.

| | |
|---|---|
| **Topic** | Decision trees |
| **Files** | [flags.py](flags.py) |
| **Libraries** | pandas, Matplotlib, scikit-learn |
| **Data** | UCI Flags dataset (downloaded and cached automatically) |
| **Changes from the course version** | Encoding inside the pipeline; balanced accuracy and dummy baseline; tree plot saved to file. |

## Notes

- The target is European or Oceanian flags against all the others.
- Tuning uses 5-fold cross-validation on the training set, never the test set.

## Run it

From the top folder of the repo:

```bash
python -m projects.p06_flag_tree.flags
```

[Back to all projects](../../README.md)
