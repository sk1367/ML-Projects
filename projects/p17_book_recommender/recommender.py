"""Goodreads book recommender: does collaborative filtering beat simple baselines?

Upgrades on the course version:
- KNN collaborative filtering is compared, on identical CV folds, with a baseline
  that only knows each user's and each book's average lean (BaselineOnly) and
  with matrix factorisation (SVD). A recommender is only worth having if it
  beats the baseline.
- Top-N recommendations for a user, not just two single predictions.

Data: data/goodreads_ratings.csv (see data/README.md).
Run:  python -m projects.p17_book_recommender.recommender
"""

from __future__ import annotations

import pandas as pd
from surprise import SVD, BaselineOnly, Dataset, KNNWithMeans, NormalPredictor, Reader
from surprise.model_selection import KFold, cross_validate

from mlf.common import RANDOM_STATE, data_path, print_header


def load_ratings(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = pd.read_csv(data_path("goodreads_ratings.csv")) if df is None else df
    return df[df["rating"].between(1, 5)]  # 0 means "shelved, not rated"


def top_n(algo, ratings: pd.DataFrame, user_id, n: int = 5) -> list[tuple[str, float]]:
    seen = set(ratings.loc[ratings["user_id"] == user_id, "book_id"])
    unseen = [b for b in ratings["book_id"].unique() if b not in seen]
    preds = sorted((algo.predict(user_id, b) for b in unseen), key=lambda p: p.est, reverse=True)
    return [(p.iid, round(p.est, 2)) for p in preds[:n]]


def main(df: pd.DataFrame | None = None) -> pd.DataFrame:
    ratings = load_ratings(df)
    print(
        f"{len(ratings):,} ratings from {ratings['user_id'].nunique():,} users "
        f"on {ratings['book_id'].nunique():,} books"
    )
    data = Dataset.load_from_df(ratings[["user_id", "book_id", "rating"]], Reader(rating_scale=(1, 5)))
    folds = KFold(n_splits=5, random_state=RANDOM_STATE, shuffle=True)

    algos = {
        "random (rating distribution)": NormalPredictor(),
        "baseline (user + book bias)": BaselineOnly(verbose=False),
        "user KNN with means": KNNWithMeans(k=40, sim_options={"name": "pearson_baseline"}, verbose=False),
        "SVD": SVD(random_state=RANDOM_STATE),
    }
    rows = []
    for name, algo in algos.items():
        res = cross_validate(algo, data, measures=["RMSE", "MAE"], cv=folds, verbose=False)
        rows.append(
            {
                "model": name,
                "rmse": round(res["test_rmse"].mean(), 4),
                "mae": round(res["test_mae"].mean(), 4),
            }
        )
    table = pd.DataFrame(rows).sort_values("rmse")
    print_header("5-fold CV (same folds for every model)")
    print(table.to_string(index=False))

    best_name = table.iloc[0]["model"]
    best = algos[best_name]
    best.fit(data.build_full_trainset())
    user = ratings["user_id"].value_counts().index[0]  # most active user, as an example
    print(f"\nTop 5 unread books for user {user} by {best_name}: {top_n(best, ratings, user)}")
    return table


if __name__ == "__main__":
    main()
