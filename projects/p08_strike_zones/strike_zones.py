"""Learn each batter's called strike zone with an RBF support vector machine.

Question: do umpires call a bigger zone for some batters than others?

Upgrades on the course version:
- Real 2024 Statcast data via pybaseball, instead of the course's bundled sample.
- Only called pitches (called strike, ball) are used. The course labels every
  swing and foul as a strike too, but a swing tells you nothing about where the
  umpire thinks the zone is.
- C and gamma are tuned by cross-validation on training pitches only.
- The learned zones are compared as an area in square feet.

Synthetic pitches are only used when you ask for them (--synthetic), so a demo
can never be mistaken for real results.

Run: python -m projects.p08_strike_zones.strike_zones            (needs: pip install pybaseball)
     python -m projects.p08_strike_zones.strike_zones --synthetic
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC

from mlf.common import RANDOM_STATE, print_header, save_figure
from projects.p08_strike_zones.svm_plot import draw_boundary, grid_over

BATTERS = {"Aaron Judge": 592450, "Jose Altuve": 514888}  # MLBAM player ids
SEASON = ("2024-03-28", "2024-09-30")
CALLED = {"called_strike": 1, "ball": 0, "blocked_ball": 0}
XLIM, ZLIM = (-2.0, 2.0), (0.0, 5.0)


def load_statcast(player_id: int) -> pd.DataFrame:
    from pybaseball import statcast_batter  # optional dependency

    return statcast_batter(*SEASON, player_id=player_id)


def synthetic_pitches(top: float, n: int = 1500, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Fake called pitches for a batter whose zone top is `top` feet. Demo and tests only."""
    rng = np.random.default_rng(seed)
    x, z = rng.normal(0, 0.9, n), rng.normal(2.5, 0.9, n)
    inside = (np.abs(x) <= 0.83) & (z >= 1.5) & (z <= top)
    flip = rng.random(n) < 0.08
    strike = np.where(flip, ~inside, inside)
    return pd.DataFrame(
        {"plate_x": x, "plate_z": z, "description": np.where(strike, "called_strike", "ball")}
    )


def called_pitches(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    called = df[df["description"].isin(CALLED)].dropna(subset=["plate_x", "plate_z"])
    return called[["plate_x", "plate_z"]].to_numpy(), called["description"].map(CALLED).to_numpy()


def fit_zone(X: np.ndarray, y: np.ndarray) -> tuple[SVC, float, float]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    search = GridSearchCV(
        SVC(kernel="rbf"),
        {"C": [0.5, 1, 2.5, 5, 10], "gamma": [0.5, 1, 2, 5]},
        cv=5,
        n_jobs=-1,
    ).fit(X_train, y_train)
    return search.best_estimator_, search.best_score_, search.score(X_test, y_test)


def zone_area(clf: SVC, step: float = 0.02) -> float:
    """Area (sq ft) of the region the model calls a strike."""
    _, _, points = grid_over(XLIM, ZLIM, step)
    return float(clf.predict(points).sum() * step**2)


def main(synthetic: bool = False) -> dict:
    results = {}
    fig, axes = plt.subplots(1, len(BATTERS), figsize=(6 * len(BATTERS), 6))
    for ax, (name, player_id) in zip(np.atleast_1d(axes), BATTERS.items(), strict=True):
        if synthetic:
            df = synthetic_pitches(top=3.6 if "Judge" in name else 3.2, seed=player_id % 1000)
            name = f"{name} (SYNTHETIC)"
        else:
            df = load_statcast(player_id)
        X, y = called_pitches(df)
        clf, cv_acc, test_acc = fit_zone(X, y)
        area = zone_area(clf)
        results[name] = {"pitches": len(y), "cv_acc": cv_acc, "test_acc": test_acc, "area_sqft": area}
        print_header(name)
        print(f"Called pitches: {len(y):,} | C={clf.C}, gamma={clf.gamma}")
        print(f"Accuracy CV {cv_acc:.3f} | test {test_acc:.3f} | learned zone {area:.2f} sq ft")

        ax.set_xlim(*XLIM)
        ax.set_ylim(*ZLIM)
        draw_boundary(ax, clf)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, s=6, alpha=0.5)
        ax.set(title=f"{name}: {area:.2f} sq ft", xlabel="plate_x (ft)", ylabel="plate_z (ft)")
    save_figure(fig, "p08_strike_zones" + ("_synthetic" if synthetic else ""))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="use fake pitches (demo only)")
    main(parser.parse_args().synthetic)
