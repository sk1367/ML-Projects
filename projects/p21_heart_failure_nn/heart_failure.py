"""Heart failure mortality: a neural network, a logistic baseline, and a leak removed.

The course model uses `time`, the length of each patient's follow-up. Follow-up
ends early when a patient dies, so `time` partly records the outcome itself. A
model that sees it looks excellent but could never be used at diagnosis.

Upgrades on the course version:
- `time` is excluded by default; the script also runs with it to show the gap.
- With only 299 patients, one train/test split gives a noisy score, so every
  model is scored with repeated stratified 5-fold CV (mean ± sd ROC-AUC).
- Logistic regression is the baseline the network has to beat.

Data: data/heart_failure.csv (see data/README.md).
Run:  python -m projects.p21_heart_failure_nn.heart_failure
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from mlf.common import RANDOM_STATE, data_path, print_header

NUMERIC = [
    "age",
    "creatinine_phosphokinase",
    "ejection_fraction",
    "platelets",
    "serum_creatinine",
    "serum_sodium",
]
BINARY = ["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"]
LEAKY = "time"
TARGET = "death_event"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Accept either copy of the data: 0/1 columns, or 'yes'/'no' and 'male'/'female' text."""
    df = df.copy()
    if "DEATH_EVENT" in df.columns:  # numeric version of the outcome, if present
        df[TARGET] = df.pop("DEATH_EVENT")
    to_binary = {"yes": 1, "no": 0, "male": 1, "female": 0}
    for col in BINARY + [TARGET]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].str.strip().str.lower().map(to_binary)
    return df


def scaler(numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer([("num", StandardScaler(), numeric)], remainder="passthrough")


def keras_auc(X_tr, y_tr, X_te, y_te, numeric, epochs: int) -> float:
    from tensorflow import keras

    pre = scaler(numeric).fit(X_tr)
    Xtr, Xte = pre.transform(X_tr), pre.transform(X_te)
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(Xtr.shape[1],)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(0.003), loss="binary_crossentropy")
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
    model.fit(
        Xtr,
        y_tr,
        epochs=epochs,
        batch_size=16,
        validation_split=0.2,
        verbose=0,
        class_weight={0: weights[0], 1: weights[1]},
        callbacks=[keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)],
    )
    return roc_auc_score(y_te, model.predict(Xte, verbose=0).ravel())


def cross_validated_auc(df: pd.DataFrame, include_time: bool, repeats: int, epochs: int) -> dict:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    numeric = NUMERIC + ([LEAKY] if include_time else [])
    X, y = df[numeric + BINARY], df[TARGET].astype(int).to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=RANDOM_STATE)
    scores = {"logistic regression": [], "neural network": []}
    for train, test in cv.split(X, y):
        logit = make_pipeline(scaler(numeric), LogisticRegression(class_weight="balanced", max_iter=1000))
        logit.fit(X.iloc[train], y[train])
        scores["logistic regression"].append(roc_auc_score(y[test], logit.predict_proba(X.iloc[test])[:, 1]))
        scores["neural network"].append(
            keras_auc(X.iloc[train], y[train], X.iloc[test], y[test], numeric, epochs)
        )
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in scores.items()}


def main(df: pd.DataFrame | None = None, repeats: int = 3, epochs: int = 200) -> dict:
    df = pd.read_csv(data_path("heart_failure.csv")) if df is None else df
    df = prepare(df)
    results = {}
    print_header(f"ROC-AUC, {repeats}x repeated stratified 5-fold CV (mean ± sd)")
    for include_time in (False, True):
        label = "with time (leaky, course version)" if include_time else "without time (usable at diagnosis)"
        results[label] = cross_validated_auc(df, include_time, repeats, epochs)
        for model, (m, s) in results[label].items():
            print(f"{label:36s} {model:20s} {m:.3f} ± {s:.3f}")
    return results


if __name__ == "__main__":
    main()
