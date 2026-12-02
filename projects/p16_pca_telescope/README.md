# 16. PCA on Telescope Data

PCA on MAGIC gamma telescope data. The eigen-decomposition is done by hand and checked against scikit-learn, then a cross-validated curve shows linear SVM accuracy for every number of components next to all raw features.

| | |
|---|---|
| **Topic** | Principal component analysis |
| **Files** | [pca_telescope.py](pca_telescope.py) |
| **Libraries** | NumPy, pandas, Matplotlib, scikit-learn |
| **Data** | telescope_data.csv |
| **Changes from the course version** | Two scripts merged into one with no intermediate CSVs; full accuracy curve instead of a single comparison. |

## Notes

- The full dataset has 10 raw features.

## Run it

From the top folder of the repo:

```bash
python -m projects.p16_pca_telescope.pca_telescope
```

Put `telescope_data.csv` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
