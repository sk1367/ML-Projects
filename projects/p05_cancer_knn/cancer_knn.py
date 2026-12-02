"""K-nearest neighbours on the Wisconsin breast cancer data, tuned without touching the test set.

Upgrades on the course version:
- Malignant is coded as the positive class (scikit-learn ships it as 0), so recall
  means "share of cancers caught", the number a clinician cares about.
- One parallel GridSearchCV over k and the weighting scheme replaces a Python loop
  of 50 separate cross-validations.
- KNN is compared with a dummy baseline and scaled logistic regression.

Run: python -m projects.p05_cancer_knn.cancer_knn
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from mlf.common import RANDOM_STATE, print_header, save_figure


def main() -> dict:
    data = load_breast_cancer()
    X, y = data.data, (data.target == 0).astype(int)  # 1 = malignant
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    knn = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())])
    search = GridSearchCV(
        knn,
        {"knn__n_neighbors": range(1, 51), "knn__weights": ["uniform", "distance"]},
        scoring={"auc": "roc_auc", "recall": "recall"},
        refit="auc",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"Best KNN settings (by CV ROC-AUC): {search.best_params_}")

    models = {
        "dummy (most frequent)": DummyClassifier(strategy="most_frequent").fit(X_train, y_train),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
            X_train, y_train
        ),
        "tuned KNN": search.best_estimator_,
    }

    print_header("Held-out test set")
    results = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        results[name] = {"auc": roc_auc_score(y_test, proba), "recall": recall_score(y_test, pred)}
        print(
            f"{name:22s} ROC-AUC {results[name]['auc']:.3f} | cancers caught {tp}/{tp + fn} "
            f"| false alarms {fp}"
        )

    cvr = pd.DataFrame(search.cv_results_)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for weights, grp in cvr.groupby("param_knn__weights"):
        k = grp["param_knn__n_neighbors"].astype(int)
        m, s = grp["mean_test_auc"], grp["std_test_auc"]
        ax.plot(k, m, label=f"weights={weights}")
        ax.fill_between(k, m - s, m + s, alpha=0.15)
    best_k = search.best_params_["knn__n_neighbors"]
    ax.axvline(best_k, color="#CF222E", linestyle="--", label=f"chosen k = {best_k}")
    ax.set(title="KNN: cross-validated ROC-AUC by k", xlabel="k", ylabel="Mean CV ROC-AUC (±1 sd)")
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "p05_knn_cv_curve")
    return {k: {m: float(np.round(v, 4)) for m, v in r.items()} for k, r in results.items()}


if __name__ == "__main__":
    main()
