"""One pipeline from raw clinical records to a tuned model: bone marrow transplant survival.

Upgrades on the course version:
- Imputation, encoding, scaling, PCA and the classifier are one object, so the
  whole chain is cross-validated together and nothing leaks from the test rows.
- PCA size is searched as a share of variance kept (0.80, 0.90, 0.95, or none)
  instead of fixed component counts that can exceed the number of columns.
- The search swaps the classifier itself (logistic regression vs random forest).
- ROC-AUC is reported for whichever model wins, and a dummy baseline sets the floor.

Data: data/bone-marrow.arff (see data/README.md).
Run:  python -m projects.p12_ml_pipelines.pipelines
"""

from __future__ import annotations

import pandas as pd
from scipy.io import arff
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlf.common import RANDOM_STATE, data_path, print_header

TARGET = "survival_status"
# survival_time is only known after the outcome, so it must never be a feature
DROP = ["survival_time", "Disease"]


def load_bone_marrow() -> pd.DataFrame:
    raw, _ = arff.loadarff(data_path("bone-marrow.arff"))
    df = pd.DataFrame(raw)
    for col in df.columns:  # ARFF stores everything as bytes; '?' becomes NaN
        df[col] = pd.to_numeric(
            df[col].map(lambda v: v.decode() if isinstance(v, bytes) else v), errors="coerce"
        )
    return df


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    categorical = [c for c in X.columns if X[c].nunique() <= 7]
    numeric = [c for c in X.columns if c not in categorical]
    pre = ColumnTransformer(
        [
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric,
            ),
        ]
    )
    return Pipeline(
        [("pre", pre), ("pca", PCA(random_state=RANDOM_STATE)), ("clf", LogisticRegression(max_iter=2000))]
    )


def main(df: pd.DataFrame | None = None) -> dict:
    df = load_bone_marrow() if df is None else df
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET] + [c for c in DROP if c in df.columns])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    pipe = build_pipeline(X)
    search = GridSearchCV(
        pipe,
        [
            {
                "pca": [PCA(random_state=RANDOM_STATE)],
                "pca__n_components": [0.80, 0.90, 0.95],
                "clf": [LogisticRegression(max_iter=2000)],
                "clf__C": [0.01, 0.1, 1, 10],
            },
            {
                "pca": ["passthrough"],
                "clf": [LogisticRegression(max_iter=2000)],
                "clf__C": [0.01, 0.1, 1, 10],
            },
            {
                "pca": ["passthrough"],
                "clf": [RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)],
                "clf__max_depth": [3, 5, None],
            },
        ],
        scoring="roc_auc",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    ).fit(X_train, y_train)

    best = search.best_estimator_
    test_auc = roc_auc_score(y_test, best.predict_proba(X_test)[:, 1])
    dummy_auc = roc_auc_score(y_test, DummyClassifier().fit(X_train, y_train).predict_proba(X_test)[:, 1])
    print_header("Bone marrow survival pipeline")
    print(f"Rows {len(df)}, features {X.shape[1]}")
    pca = best["pca"]
    pca_label = "none" if pca == "passthrough" else f"keep {pca.n_components:.0%} of variance"
    print(f"Best: {type(best['clf']).__name__}, PCA: {pca_label}")
    print(f"ROC-AUC | CV {search.best_score_:.3f} | test {test_auc:.3f} | dummy {dummy_auc:.3f}")
    print(f"Test accuracy {best.score(X_test, y_test):.3f}")
    return {"cv_auc": search.best_score_, "test_auc": test_auc}


if __name__ == "__main__":
    main()
