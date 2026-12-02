"""US honey production: a linear trend, tested honestly before it is extrapolated.

Upgrades on the course version:
- The model is first judged on years it has not seen (fit to 1998-2008, test on
  2009-2012) against a naive "same as last year" forecast.
- The long-range forecast carries a 95% prediction interval, so the chart shows
  how uncertain a 2050 number really is.
- It reports the year the straight line would hit zero, as a reminder that a
  linear trend cannot run forever.

Run: python -m projects.p03_honey_production.honey
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from mlf.common import print_header, save_figure
from mlf.datasets import load_honey

TEST_FROM_YEAR = 2009


def yearly_mean(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("year", as_index=False)["totalprod"].mean().sort_values("year")


def prediction_interval(
    x_train: np.ndarray, y_train: np.ndarray, x_new: np.ndarray, level: float = 0.95
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point forecast and prediction interval for simple linear regression."""
    n = len(x_train)
    slope, intercept = np.polyfit(x_train, y_train, 1)
    resid = y_train - (slope * x_train + intercept)
    s = np.sqrt(resid @ resid / (n - 2))  # residual standard error
    sxx = np.sum((x_train - x_train.mean()) ** 2)
    se = s * np.sqrt(1 + 1 / n + (x_new - x_train.mean()) ** 2 / sxx)
    t = stats.t.ppf(0.5 + level / 2, df=n - 2)
    point = slope * x_new + intercept
    return point, point - t * se, point + t * se


def main(raw: pd.DataFrame | None = None) -> dict:
    yearly = yearly_mean(load_honey() if raw is None else raw)
    years = yearly["year"].to_numpy(dtype=float)
    prod = yearly["totalprod"].to_numpy(dtype=float)

    print_header("Out-of-time check")
    train = years < TEST_FROM_YEAR
    model = LinearRegression().fit(years[train, None], prod[train])
    mae_trend = mean_absolute_error(prod[~train], model.predict(years[~train, None]))
    naive = np.r_[prod[train][-1], prod[~train][:-1]]  # last observed year
    mae_naive = mean_absolute_error(prod[~train], naive)
    print(f"Test years {TEST_FROM_YEAR}-{int(years.max())}")
    print(f"Linear trend MAE: {mae_trend:,.0f} lbs | naive last-year MAE: {mae_naive:,.0f} lbs")

    print_header("Full-period trend and forecast")
    future = np.arange(years.max() + 1, 2051)
    point, low, high = prediction_interval(years, prod, future)
    slope, intercept = np.polyfit(years, prod, 1)
    zero_year = -intercept / slope if slope < 0 else float("nan")
    print(f"Slope: {slope:,.0f} lbs per year")
    print(f"2050 forecast: {point[-1]:,.0f} lbs (95% PI {low[-1]:,.0f} to {high[-1]:,.0f})")
    if np.isfinite(zero_year):
        print(f"The straight line reaches zero in {zero_year:.0f}, so treat long forecasts with care.")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.scatter(years, prod / 1e6, color="#1D4E89", zorder=3, label="Observed mean per state")
    ax.plot(years, (slope * years + intercept) / 1e6, color="#1D4E89", label="Linear trend")
    ax.plot(future, point / 1e6, "--", color="#CF222E", label="Forecast")
    ax.fill_between(
        future, low / 1e6, high / 1e6, color="#CF222E", alpha=0.15, label="95% prediction interval"
    )
    ax.axvline(TEST_FROM_YEAR - 0.5, color="grey", linestyle=":", label="Out-of-time test starts")
    ax.set(
        title="US honey production: trend and forecast",
        xlabel="Year",
        ylabel="Mean production per state (million lbs)",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "p03_honey_forecast")

    return {"mae_trend": mae_trend, "mae_naive": mae_naive, "slope": slope}


if __name__ == "__main__":
    main()
