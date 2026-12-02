"""AdaBoost vs gradient boosting vs histogram gradient boosting on UCI Adult.

Upgrades on the course version:
- Adds HistGradientBoostingClassifier, scikit-learn's fast boosting model. It bins
  features once, handles categories natively and stops early on its own
  validation split, so it is usually both more accurate and much quicker.
- Every model is timed, so the speed claim is measured, not asserted.
- AdaBoost is still tuned with a grid search, as in the course.

Run: python -m projects.p14_income_boosting.boosting
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from mlf.common import RANDOM_STATE, print_header, save_figure
from mlf.datasets import load_adult

TARGET = "income_over_50k"
FEATURES = [
    "age",
    "education-num",
    "workclass",
    "hours-per-week",
    "sex",
    "race",
    "marital-status",
    "occupation",
    "capital-gain",
    "capital-loss",
]


def main(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load_adult() if df is None else df
    X, y = df[FEATURES].copy(), df[TARGET]
    categorical = [c for c in FEATURES if not pd.api.types.is_numeric_dtype(X[c])]
    X[categorical] = X[categorical].fillna("missing").astype("category")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    def onehot(model):
        enc = make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), categorical), remainder="passthrough"
        )
        return make_pipeline(enc, model)

    ada_search = GridSearchCV(
        onehot(AdaBoostClassifier(random_state=RANDOM_STATE)),
        {"adaboostclassifier__n_estimators": [50, 100, 200], "adaboostclassifier__learning_rate": [0.5, 1.0]},
        scoring="f1",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )
    models = {
        "AdaBoost (tuned)": ada_search,
        "GradientBoosting": onehot(GradientBoostingClassifier(random_state=RANDOM_STATE)),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            categorical_features="from_dtype", early_stopping=True, random_state=RANDOM_STATE
        ),
    }

    rows = []
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        secs = time.perf_counter() - start
        proba = model.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "fit_seconds": round(secs, 2),
                "test_f1": round(f1_score(y_test, proba >= 0.5), 4),
                "test_auc": round(roc_auc_score(y_test, proba), 4),
            }
        )
    table = pd.DataFrame(rows)
    print_header("Boosting comparison (AdaBoost time includes its grid search)")
    print(f"AdaBoost best settings: {ada_search.best_params_}")
    print(table.to_string(index=False))

    cv = pd.DataFrame(ada_search.cv_results_)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for lr, grp in cv.groupby("param_adaboostclassifier__learning_rate"):
        ax.plot(
            grp["param_adaboostclassifier__n_estimators"],
            grp["mean_test_score"],
            marker="o",
            label=f"learning rate {lr}",
        )
    ax.set(title="AdaBoost tuning (5-fold CV)", xlabel="n_estimators", ylabel="Mean CV F1")
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "p14_adaboost_tuning")
    return table


if __name__ == "__main__":
    main()
