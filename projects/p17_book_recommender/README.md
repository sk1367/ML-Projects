# 17. Book Recommender

A Goodreads recommender. User-based KNN is compared, on identical folds, with random guessing, a user-and-book bias baseline and SVD matrix factorisation, and the best model produces top-5 unread books for a user.

| | |
|---|---|
| **Topic** | Collaborative filtering |
| **Files** | [recommender.py](recommender.py) |
| **Libraries** | pandas, scikit-surprise |
| **Data** | goodreads_ratings.csv |
| **Changes from the course version** | Baselines on the same folds; SVD comparison; top-N recommendations. |

## Notes

- A recommender is only worth having if it beats the simple baseline.

## Run it

From the top folder of the repo:

```bash
python -m projects.p17_book_recommender.recommender
```

Put `goodreads_ratings.csv` in the `data/` folder first. See [data/README.md](../../data/README.md).

[Back to all projects](../../README.md)
