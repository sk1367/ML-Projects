"""Random forest for income over $50K (UCI Adult), before and after feature engineering.

Upgrades on the course version:
- One GridSearchCV per stage replaces a hand-written loop. Parallelism sits at
  the search level only; the course code ran n_jobs=-1 inside n_jobs=-1, which
  oversubscribes the CPU and runs slower.
- Encoding is a OneHotEncoder inside the pipeline, so unseen categories in new
  data cannot break the column layout (pd.get_dummies can).
- Feature importance uses permutation importance on the test set. Impurity
  importance favours continuous, many-valued columns and can mislead.

Run: python -m projects.p13_income_random_forest.random_forest
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from mlf.common import RANDOM_STATE, print_header, save_figure
from mlf.datasets import load_adult

TARGET = "income_over_50k"
BASE = ["age", "capital-gain", "capital-loss", "hours-per-week", "sex", "race"]
DEPTHS = [4, 6, 8, 10, 12, 14, 16, 20]


def add_education_band(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["education_band"] = pd.cut(
        out["education-num"],
        bins=[0, 9, 13, 16],
        labels=["school", "college_to_bachelors", "postgraduate"],
    ).astype(str)
    return out


def tune_forest(X_train, y_train, categorical):
    pipe = make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), categorical), remainder="passthrough"
        ),
        RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1),
    )
    return GridSearchCV(
        pipe,
        {"randomforestclassifier__max_depth": DEPTHS},
        scoring="roc_auc",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    ).fit(X_train, y_train)


def main(df: pd.DataFrame | None = None) -> dict:
    df = add_education_band(load_adult() if df is None else df)
    y = df[TARGET]
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    stages = {"base features": BASE, "+ education band": BASE + ["education_band"]}

    results, curves = {}, {}
    for stage, cols in stages.items():
        categorical = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
        start = time.perf_counter()
        search = tune_forest(df.loc[train_idx, cols], y[train_idx], categorical)
        auc = roc_auc_score(y[test_idx], search.predict_proba(df.loc[test_idx, cols])[:, 1])
        results[stage] = {
            "best_depth": search.best_params_["randomforestclassifier__max_depth"],
            "cv_auc": search.best_score_,
            "test_auc": auc,
            "seconds": time.perf_counter() - start,
        }
        curves[stage] = search.cv_results_["mean_test_score"]
        print(
            f"{stage:18s} depth {results[stage]['best_depth']:>2} | CV AUC {search.best_score_:.3f} "
            f"| test AUC {auc:.3f} | {results[stage]['seconds']:.1f}s"
        )
        final, final_cols = search.best_estimator_, cols

    print_header("Permutation importance on the test set (final stage)")
    imp = permutation_importance(
        final,
        df.loc[test_idx, final_cols],
        y[test_idx],
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance = pd.Series(imp.importances_mean, index=final_cols).sort_values(ascending=False)
    print(importance.round(4).to_string())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for stage, scores in curves.items():
        ax.plot(DEPTHS, scores, marker="o", label=stage)
    ax.set(title="Random forest depth tuning (5-fold CV)", xlabel="max_depth", ylabel="Mean CV ROC-AUC")
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "p13_rf_depth")
    return results


if __name__ == "__main__":
    main()
