"""Neural network regression for life expectancy, with a fix for country leakage.

The data has one row per country per year. A random split puts, say, France
2010 in training and France 2011 in the test set, so the model can score well
by recognising France rather than by learning anything general.

Upgrades on the course version:
- Every model is scored twice: on a random split (the course's method) and on a
  split where whole countries are held out. The gap between the two is the leak.
- A ridge regression runs next to the neural network as a simple, strong baseline.

Data: data/life_expectancy.csv (see data/README.md).
Run:  python -m projects.p19_life_expectancy_nn.life_expectancy
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlf.common import RANDOM_STATE, data_path, print_header

TARGET, GROUP = "Life expectancy", "Country"


def keras_regressor(n_features: int):
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(n_features,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(0.003), loss="mse", metrics=["mae"])
    return model


def preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ]
    )


def score_split(X, y, train_idx, test_idx, epochs: int) -> dict:
    from tensorflow import keras

    X_train, X_test, y_train, y_test = X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]
    out = {}
    out["mean baseline"] = mean_absolute_error(y_test, DummyRegressor().fit(X_train, y_train).predict(X_test))
    ridge = make_pipeline(preprocessor(X), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(X_train, y_train)
    out["ridge"] = mean_absolute_error(y_test, ridge.predict(X_test))

    pre = preprocessor(X).fit(X_train)
    model = keras_regressor(pre.transform(X_train[:1]).shape[1])
    model.fit(
        pre.transform(X_train),
        y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=32,
        verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)],
    )
    out["neural network"] = mean_absolute_error(
        y_test, model.predict(pre.transform(X_test), verbose=0).ravel()
    )
    return out


def main(df: pd.DataFrame | None = None, epochs: int = 300) -> pd.DataFrame:
    df = pd.read_csv(data_path("life_expectancy.csv")) if df is None else df
    df = df.rename(columns=lambda c: c.strip()).dropna()
    groups = df[GROUP].to_numpy()
    y = df[TARGET].to_numpy(dtype=float)
    X = df.drop(columns=[TARGET, GROUP])

    idx = np.arange(len(df))
    random_split = train_test_split(idx, test_size=0.25, random_state=RANDOM_STATE)
    country_split = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE).split(X, y, groups)
    )
    assert not set(groups[country_split[0]]) & set(groups[country_split[1]])

    table = pd.DataFrame(
        {
            "random split (course)": score_split(X, y, *random_split, epochs),
            "unseen countries": score_split(X, y, *country_split, epochs),
        }
    ).round(3)
    print_header("Test MAE in years (lower is better)")
    print(table.to_string())
    return table


if __name__ == "__main__":
    main()
