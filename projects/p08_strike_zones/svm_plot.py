"""Plotting helpers for 2D classifiers."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes


def grid_over(xlim: tuple[float, float], ylim: tuple[float, float], step: float = 0.02):
    xx, yy = np.meshgrid(np.arange(*xlim, step), np.arange(*ylim, step))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def draw_boundary(ax: Axes, clf, step: float = 0.02):
    """Shade the region a fitted 2D classifier predicts as each class."""
    xx, yy, points = grid_over(ax.get_xlim(), ax.get_ylim(), step)
    z = clf.predict(points).reshape(xx.shape)
    return ax.contourf(xx, yy, z, cmap=plt.cm.coolwarm, alpha=0.4)
