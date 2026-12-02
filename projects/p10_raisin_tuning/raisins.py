"""Grid search versus random search on the raisin dataset (Kecimen vs Besni).

Upgrades on the course version:
- Both searches share the same CV folds, so their scores are comparable.
- Each search reports how many model fits it needed and how long it took, which
  is the real argument for random search.
- A dummy baseline sets the floor.

Data: data/Raisin_Dataset.csv (see data/README.md).
Run:  python -m projects.p10_raisin_tuning.raisins
"""

from __future__ import annotations

import time

import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from mlf.common import RANDOM_STATE, data_path, print_header


def timed_fit(search, X, y) -> tuple[object, float]:
    start = time.perf_counter()
    search.fit(X, y)
    return search, time.perf_counter() - start


def main(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = pd.read_csv(data_path("Raisin_Dataset.csv")) if df is None else df
    X, y = df.drop(columns="Class"), df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    logreg = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear"))

    searches = {
        "tree, grid": GridSearchCV(
            tree,
            {"max_depth": [3, 5, 7, 9], "min_samples_split": [2, 4, 8, 16], "criterion": ["gini", "entropy"]},
            cv=cv,
            n_jobs=-1,
        ),
        "tree, random": RandomizedSearchCV(
            tree,
            {
                "max_depth": randint(2, 12),
                "min_samples_split": randint(2, 32),
                "criterion": ["gini", "entropy"],
            },
            n_iter=12,
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "logistic, random": RandomizedSearchCV(
            logreg,
            {"logisticregression__l1_ratio": [0.0, 1.0], "logisticregression__C": loguniform(1e-3, 1e2)},
            n_iter=20,
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    rows = [
        {
            "search": "dummy",
            "fits": 1,
            "seconds": 0.0,
            "cv_acc": float("nan"),
            "test_acc": DummyClassifier().fit(X_train, y_train).score(X_test, y_test),
        }
    ]
    for name, search in searches.items():
        search, secs = timed_fit(search, X_train, y_train)
        rows.append(
            {
                "search": name,
                "fits": len(search.cv_results_["params"]) * cv.get_n_splits(),
                "seconds": round(secs, 2),
                "cv_acc": round(search.best_score_, 4),
                "test_acc": round(search.score(X_test, y_test), 4),
            }
        )
        print(f"{name:17s} best: {search.best_params_}")

    table = pd.DataFrame(rows)
    print_header("Comparison")
    print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    main()
