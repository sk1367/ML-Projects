"""Perceptrons on logic gates, and why XOR needs a hidden layer.

Upgrade on the course version: alongside the single perceptron, a tiny
multi-layer perceptron (one hidden layer of 4 units) is trained on the same
gates. It solves XOR, which no straight line can separate.

Run: python -m projects.p18_perceptron_gates.perceptron
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier

from mlf.common import RANDOM_STATE, save_figure

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
GATES = {"AND": np.array([0, 0, 0, 1]), "OR": np.array([0, 1, 1, 1]), "XOR": np.array([0, 1, 1, 0])}


def models():
    return {
        "perceptron": Perceptron(max_iter=1000, random_state=RANDOM_STATE),
        "MLP (4 hidden)": MLPClassifier(
            hidden_layer_sizes=(4,),
            activation="tanh",
            solver="lbfgs",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
    }


def main() -> dict:
    grid = np.linspace(-0.25, 1.25, 150)
    xx, yy = np.meshgrid(grid, grid)
    points = np.c_[xx.ravel(), yy.ravel()]

    results = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for row, model_name in enumerate(models()):
        for col, (gate, y) in enumerate(GATES.items()):
            clf = models()[model_name].fit(X, y)
            acc = clf.score(X, y)
            results[(model_name, gate)] = acc
            ax = axes[row, col]
            ax.contourf(xx, yy, clf.predict(points).reshape(xx.shape), cmap="coolwarm", alpha=0.35)
            ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=140, edgecolors="k", zorder=3)
            ax.set_title(f"{model_name}: {gate} (accuracy {acc:.2f})", fontsize=10)
            print(f"{model_name:15s} {gate:3s} accuracy {acc:.2f}")
    save_figure(fig, "p18_logic_gates")
    return results


if __name__ == "__main__":
    main()
