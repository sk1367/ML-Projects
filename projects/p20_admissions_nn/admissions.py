"""Neural network regression for graduate admissions, tuned and compared with linear regression.

Upgrades on the course version:
- Hyperparameters are tuned with a small random search inside cross-validation
  (via scikeras), with early stopping in every fit to keep runs short.
- Plain linear regression is the benchmark. On a 500-row table with seven
  mostly linear predictors it is hard to beat, and the README says so if it wins.

Data: data/admissions_data.csv (see data/README.md).
Run:  python -m projects.p20_admissions_nn.admissions
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import loguniform
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlf.common import RANDOM_STATE, data_path, print_header, save_figure

TARGET = "Chance of Admit"


def build_mlp(meta: dict, neurons: int = 64, dropout: float = 0.1, learning_rate: float = 0.003):
    from tensorflow import keras

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(meta["n_features_in_"],)),
            keras.layers.Dense(neurons, activation="relu"),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(neurons // 2, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mse")
    return model


def main(df: pd.DataFrame | None = None, n_iter: int = 8, epochs: int = 200) -> dict:
    import tensorflow as tf
    from scikeras.wrappers import KerasRegressor
    from tensorflow import keras

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    df = pd.read_csv(data_path("admissions_data.csv")) if df is None else df
    df = df.rename(columns=lambda c: c.strip()).drop(columns=["Serial No."], errors="ignore")
    X, y = df.drop(columns=TARGET), df[TARGET].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE)

    net = KerasRegressor(
        model=build_mlp,
        epochs=epochs,
        batch_size=16,
        validation_split=0.2,
        verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)],
    )
    search = RandomizedSearchCV(
        make_pipeline(StandardScaler(), net),
        {
            "kerasregressor__model__neurons": [16, 32, 64, 128],
            "kerasregressor__model__dropout": [0.0, 0.1, 0.2],
            "kerasregressor__model__learning_rate": loguniform(1e-3, 1e-2),
        },
        n_iter=n_iter,
        cv=3,
        scoring="r2",
        random_state=RANDOM_STATE,
        n_jobs=1,
    ).fit(X_train, y_train)

    models = {
        "mean baseline": DummyRegressor().fit(X_train, y_train),
        "linear regression": make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train),
        "neural network (tuned)": search.best_estimator_,
    }
    print_header("Test set")
    print(f"Best network settings: {search.best_params_}")
    results = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        results[name] = {"mae": mean_absolute_error(y_test, pred), "r2": r2_score(y_test, pred)}
        print(f"{name:24s} MAE {results[name]['mae']:.4f} | R² {results[name]['r2']:.3f}")

    fig, ax = plt.subplots(figsize=(6, 6))
    for name in ["linear regression", "neural network (tuned)"]:
        ax.scatter(y_test, models[name].predict(X_test), alpha=0.6, label=name)
    ax.plot([y.min(), y.max()], [y.min(), y.max()], "--", color="grey")
    ax.set(title="Predicted vs actual chance of admit", xlabel="Actual", ylabel="Predicted")
    ax.legend()
    save_figure(fig, "p20_admissions_pred_vs_actual")
    return results


if __name__ == "__main__":
    main()
