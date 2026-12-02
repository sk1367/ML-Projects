"""Loaders for the public datasets that more than one project uses."""

from __future__ import annotations

import pandas as pd

from mlf.common import fetch

UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases"

ADULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

FLAG_COLUMNS = [
    "name",
    "landmass",
    "zone",
    "area",
    "population",
    "language",
    "religion",
    "bars",
    "stripes",
    "colours",
    "red",
    "green",
    "blue",
    "gold",
    "white",
    "black",
    "orange",
    "mainhue",
    "circles",
    "crosses",
    "saltires",
    "quarters",
    "sunstars",
    "crescent",
    "triangle",
    "icon",
    "animate",
    "text",
    "topleft",
    "botright",
]


def load_adult() -> pd.DataFrame:
    """UCI Adult census data (32,561 rows). '?' marks a missing value."""
    path = fetch(f"{UCI}/adult/adult.data", "adult.data")
    df = pd.read_csv(path, header=None, names=ADULT_COLUMNS, skipinitialspace=True, na_values="?")
    df["income_over_50k"] = (df["income"] == ">50K").astype(int)
    return df.drop(columns="income")


def load_flags() -> pd.DataFrame:
    """UCI Flags data: 194 national flags described by colours and shapes."""
    path = fetch(f"{UCI}/flags/flag.data", "flag.data")
    return pd.read_csv(path, names=FLAG_COLUMNS)


def load_honey() -> pd.DataFrame:
    """US honey production by state and year, 1998 to 2012 (Codecademy copy)."""
    url = "https://content.codecademy.com/programs/data-science-path/linear_regression/honeyproduction.csv"
    return pd.read_csv(fetch(url, "honeyproduction.csv"))
