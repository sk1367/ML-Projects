"""Can a pruned decision tree tell a European or Oceanian flag from the rest?

Upgrades on the course version:
- Depth, pruning strength and split criterion are tuned by stratified 5-fold CV
  on the training set, not by repeatedly checking the test set.
- The target is imbalanced, so balanced accuracy is the score and a dummy
  classifier sets the bar to beat.
- One-hot encoding of the main colour is part of the model pipeline.

Run: python -m projects.p06_flag_tree.flags
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

from mlf.common import RANDOM_STATE, print_header, save_figure
from mlf.datasets import load_flags

PREDICTORS = [
    "red",
    "green",
    "blue",
    "gold",
    "white",
    "black",
    "orange",
    "mainhue",
    "bars",
    "stripes",
    "circles",
    "crosses",
    "saltires",
    "quarters",
    "sunstars",
    "triangle",
    "animate",
]
LANDMASS = {"N.America": 1, "S.America": 2, "Europe": 3, "Africa": 4, "Asia": 5, "Oceania": 6}


def main(flags: pd.DataFrame | None = None, regions: tuple[str, ...] = ("Europe", "Oceania")) -> dict:
    df = load_flags() if flags is None else flags
    X = df[PREDICTORS]
    y = df["landmass"].isin([LANDMASS[r] for r in regions]).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE
    )

    encode = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), ["mainhue"]),
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    pipe = make_pipeline(encode, DecisionTreeClassifier(random_state=RANDOM_STATE))
    grid = GridSearchCV(
        pipe,
        {
            "decisiontreeclassifier__max_depth": range(2, 12),
            "decisiontreeclassifier__ccp_alpha": [0.0, 0.005, 0.01, 0.02, 0.03],
            "decisiontreeclassifier__criterion": ["gini", "entropy"],
        },
        scoring="balanced_accuracy",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    ).fit(X_train, y_train)

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    tree_score = balanced_accuracy_score(y_test, grid.predict(X_test))
    dummy_score = balanced_accuracy_score(y_test, dummy.predict(X_test))

    print_header(f"Flags from {' or '.join(regions)} vs the rest")
    print(f"Positive share: {y.mean():.1%} of {len(y)} flags")
    print(f"Best settings: {grid.best_params_}")
    print(f"Balanced accuracy | CV {grid.best_score_:.3f} | test {tree_score:.3f} | dummy {dummy_score:.3f}")

    tree = grid.best_estimator_[-1]
    names = grid.best_estimator_[0].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(
        tree,
        feature_names=names,
        class_names=["Other", "/".join(regions)],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Pruned decision tree for flag classification")
    save_figure(fig, "p06_flag_tree")
    return {"test_balanced_accuracy": tree_score, "dummy_balanced_accuracy": dummy_score}


if __name__ == "__main__":
    main()
