from __future__ import annotations

import pandas as pd
from sklearn.feature_selection import RFE, SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlf.common import RANDOM_STATE, data_path, print_header

TARGET = "NObeyesdad"
BODY_MEASURES = ["Height", "Weight"]


def selectors(n: int, cv) -> dict:
    lr = LogisticRegression(max_iter=2000)
    return {
        "all features": None,
        f"forward ({n})": SequentialFeatureSelector(
            lr, n_features_to_select=n, direction="forward", cv=cv, n_jobs=-1
        ),
        f"backward ({n})": SequentialFeatureSelector(
            lr, n_features_to_select=n, direction="backward", cv=cv, n_jobs=-1
        ),
        f"RFE ({n})": RFE(lr, n_features_to_select=n),
    }


def compare(X: pd.DataFrame, y: pd.Series, n_features: int = 6) -> pd.DataFrame:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, selector in selectors(min(n_features, X.shape[1] - 1), cv).items():
        steps = [StandardScaler()] + ([selector] if selector else []) + [LogisticRegression(max_iter=2000)]
        model = make_pipeline(*steps).fit(X_train, y_train)
        kept = list(X.columns[model[1].get_support()]) if selector else ["(all)"]
        rows.append(
            {"method": name, "test_acc": round(model.score(X_test, y_test), 4), "features": ", ".join(kept)}
        )
    return pd.DataFrame(rows)


def main(df: pd.DataFrame | None = None) -> dict:
    df = pd.read_csv(data_path("obesity.csv")) if df is None else df
    X = pd.get_dummies(df.drop(columns=TARGET), drop_first=True, dtype=float)
    y = df[TARGET]

    print_header("Run 1: all survey answers, including height and weight")
    with_body = compare(X, y)
    print(with_body.to_string(index=False))

    print_header("Run 2: lifestyle answers only (height and weight removed)")
    lifestyle = compare(X.drop(columns=[c for c in BODY_MEASURES if c in X.columns]), y)
    print(lifestyle.to_string(index=False))
    return {"with_body": with_body, "lifestyle": lifestyle}


if __name__ == "__main__":
    main()
