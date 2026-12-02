"""Turn raw clothing reviews into a numeric feature matrix.

The original script scaled the whole dataset in one go. Here the cleaning steps
(pure pandas, no fitted state) are separated from the steps that learn from data
(scaling, one-hot categories). The learned steps sit in a ColumnTransformer, so
they can be fitted on training rows only and reused unchanged on new reviews.

Data: data/reviews.csv (see data/README.md).
Run:  python -m projects.p02_review_features.features
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlf.common import RANDOM_STATE, data_path

RATING_MAP = {"Loved it": 5, "Liked it": 4, "Was okay": 3, "Not great": 2, "Hated it": 1}
NUMERIC = ["age", "rating", "review_year", "review_month", "review_dayofweek"]
CATEGORICAL = ["department_name", "division_name"]
TARGET = "recommended"


def clean_reviews(raw: pd.DataFrame) -> pd.DataFrame:
    """Stateless cleaning: map labels to numbers and pull calendar parts from dates."""
    df = raw.copy()
    df[TARGET] = df[TARGET].astype(int)
    df["rating"] = df["rating"].map(RATING_MAP)
    dates = pd.to_datetime(df["review_date"], errors="coerce")
    df["review_year"] = dates.dt.year
    df["review_month"] = dates.dt.month
    df["review_dayofweek"] = dates.dt.dayofweek
    keep = [c for c in NUMERIC + CATEGORICAL if c in df.columns]
    return df.dropna(subset=keep + [TARGET])


def build_preprocessor(categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        verbose_feature_names_out=False,
    )


def main(reviews: pd.DataFrame | None = None) -> pd.DataFrame:
    if reviews is None:
        reviews = pd.read_csv(data_path("reviews.csv"))
    clean = clean_reviews(reviews)
    categorical = [c for c in CATEGORICAL if c in clean.columns]

    train, test = train_test_split(clean, test_size=0.2, random_state=RANDOM_STATE, stratify=clean[TARGET])
    pre = build_preprocessor(categorical)
    X_train = pd.DataFrame(pre.fit_transform(train), columns=pre.get_feature_names_out(), index=train.index)
    X_test = pd.DataFrame(pre.transform(test), columns=pre.get_feature_names_out(), index=test.index)
    print(f"Rows kept after cleaning: {len(clean):,} of {len(reviews):,}")
    print(f"Train matrix {X_train.shape}, test matrix {X_test.shape}")
    print("Train means (should be ~0 for scaled columns):")
    print(X_train[NUMERIC].mean().round(3).to_string())
    return X_train


if __name__ == "__main__":
    main()
