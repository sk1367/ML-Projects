"""Regularised logistic regression for wine quality (good vs not good).

Upgrades on the course version:
- Every model is a Pipeline, so scaling is learned inside each CV fold.
- Uses current scikit-learn parameters: `penalty` was deprecated in 1.8, so
  strength is set with C and the L1/L2 mix with l1_ratio.
- L1 and L2 are tuned with the same folds and compared with a dummy baseline.
- The chart shows the L1 coefficient path: which features drop out first as the
  penalty grows.

Data: data/wine_quality.csv with a binary `quality` column (see data/README.md).
Run:  python -m projects.p09_wine_regularisation.wine
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlf.common import RANDOM_STATE, data_path, print_header, save_figure

C_GRID = np.logspace(-3, 2, 30)


def logistic(l1_ratio: float, C: float = 1.0) -> LogisticRegression:
    return LogisticRegression(l1_ratio=l1_ratio, C=C, solver="saga", max_iter=5000)


def main(df: pd.DataFrame | None = None) -> dict:
    df = pd.read_csv(data_path("wine_quality.csv")) if df is None else df
    y = df["quality"].astype(int)
    X = df.drop(columns="quality")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "dummy (stratified)": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
        "no penalty": make_pipeline(StandardScaler(), logistic(0.0, C=np.inf)),
    }
    for name, ratio in [("L2", 0.0), ("L1", 1.0)]:
        search = GridSearchCV(
            make_pipeline(StandardScaler(), logistic(ratio)),
            {"logisticregression__C": C_GRID},
            scoring="f1",
            cv=cv,
            n_jobs=-1,
        ).fit(X_train, y_train)
        candidates[f"{name} (C={search.best_params_['logisticregression__C']:.3g})"] = search.best_estimator_

    print_header("Test F1")
    results = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        results[name] = f1_score(y_test, model.predict(X_test))
        print(f"{name:24s} {results[name]:.3f}")

    l1_model = next(m for n, m in candidates.items() if n.startswith("L1"))
    coefs = pd.Series(l1_model[-1].coef_.ravel(), index=X.columns)
    print(f"Features the tuned L1 model drops: {list(coefs.index[coefs.abs() < 1e-8]) or 'none'}")

    # L1 path: refit across C on scaled training data (warm start makes this fast)
    Xs = StandardScaler().fit_transform(X_train)
    path_model = LogisticRegression(l1_ratio=1.0, solver="saga", max_iter=5000, warm_start=True)
    path = []
    for C in C_GRID:
        path.append(path_model.set_params(C=C).fit(Xs, y_train).coef_.ravel().copy())
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, col in enumerate(X.columns):
        ax.plot(C_GRID, np.array(path)[:, i], label=col)
    ax.set_xscale("log")
    ax.set(
        title="L1 coefficient path", xlabel="C (larger = weaker penalty)", ylabel="Standardised coefficient"
    )
    ax.legend(fontsize=7, ncol=2)
    save_figure(fig, "p09_l1_path")
    return results


if __name__ == "__main__":
    main()
