"""Fraud detection on simulated mobile-money transactions, with a cost-based threshold.

The course dataset is a sample of PaySim, a simulation of mobile-money transfers,
so this is transaction fraud rather than card fraud.

Upgrades on the course version:
- Scaling lives inside a Pipeline, so new transactions are only ever transformed.
- Logistic regression is compared with a gradient-boosted model and a dummy baseline.
- The alert threshold is not fixed at 0.5. It is chosen on a validation split to
  minimise expected cost: a missed fraud loses its amount, a false alarm costs a
  manual review. The test split is touched once, at the end.

Data: data/transactions_modified.csv (see data/README.md).
Run:  python -m projects.p04_fraud_detection.fraud
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlf.common import RANDOM_STATE, data_path, print_header, save_figure

THRESHOLDS = np.linspace(0.01, 0.99, 99)
REVIEW_COST = 5.0  # assumed cost of one analyst check, in the data's currency units
FEATURES = ["amount", "isPayment", "isMovement", "accountDiff", "origDrained"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive model inputs from raw transaction columns."""
    return pd.DataFrame(
        {
            "amount": df["amount"],
            "isPayment": df["type"].isin(["PAYMENT", "DEBIT"]).astype(int),
            "isMovement": df["type"].isin(["CASH_OUT", "CASHOUT", "TRANSFER"]).astype(int),
            "accountDiff": (df["oldbalanceOrg"] - df["oldbalanceDest"]).abs(),
            # sender's balance goes to zero: a common pattern when an account is emptied
            "origDrained": ((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)).astype(int),
        },
        index=df.index,
    )[FEATURES]


def expected_cost(y_true: np.ndarray, flagged: np.ndarray, amounts: np.ndarray) -> float:
    missed_fraud = amounts[(y_true == 1) & ~flagged].sum()
    reviews = flagged.sum() * REVIEW_COST
    return float(missed_fraud + reviews)


def best_threshold(y_true, proba, amounts) -> float:
    costs = [expected_cost(y_true, proba >= t, amounts) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmin(costs))])


def main(transactions: pd.DataFrame | None = None) -> dict:
    if transactions is None:
        transactions = pd.read_csv(data_path("transactions_modified.csv"))
    X = build_features(transactions)
    y = transactions["isFraud"].astype(int).to_numpy()

    # 60% train, 20% validation (threshold choice), 20% test (final report only)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=RANDOM_STATE
    )

    models = {
        "dummy (prior)": DummyClassifier(strategy="prior"),
        "logistic regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
        "gradient boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
    }

    print_header("Validation ranking quality")
    val_scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        p = model.predict_proba(X_val)[:, 1]
        val_scores[name] = average_precision_score(y_val, p)
        print(f"{name:20s} ROC-AUC {roc_auc_score(y_val, p):.3f} | PR-AUC {val_scores[name]:.3f}")

    best_name = max((n for n in models if n != "dummy (prior)"), key=val_scores.get)
    best = models[best_name]
    threshold = best_threshold(y_val, best.predict_proba(X_val)[:, 1], X_val["amount"].to_numpy())
    print(f"\nChosen model: {best_name}; cost-minimising threshold on validation: {threshold:.2f}")

    print_header("Test set (used once)")
    p_test = best.predict_proba(X_test)[:, 1]
    amounts = X_test["amount"].to_numpy()
    results = {
        "model": best_name,
        "threshold": threshold,
        "test_pr_auc": average_precision_score(y_test, p_test),
    }
    for label, t in [("default 0.50", 0.5), (f"chosen {threshold:.2f}", threshold)]:
        flagged = p_test >= t
        tn, fp, fn, tp = confusion_matrix(y_test, flagged, labels=[0, 1]).ravel()
        cost = expected_cost(y_test, flagged, amounts)
        results[f"cost_{t:.2f}"] = cost
        print(
            f"threshold {label}: caught {tp}/{tp + fn} frauds, {fp} false alarms, expected cost {cost:,.0f}"
        )
    no_model_cost = amounts[y_test == 1].sum()
    print(f"Cost with no screening at all: {no_model_cost:,.0f}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(THRESHOLDS, [expected_cost(y_test, p_test >= t, amounts) for t in THRESHOLDS], color="#1D4E89")
    ax.axvline(threshold, color="#CF222E", linestyle="--", label=f"chosen on validation ({threshold:.2f})")
    ax.axvline(0.5, color="grey", linestyle=":", label="default 0.5")
    ax.set(
        title="Expected cost by alert threshold (test set)",
        xlabel="Threshold",
        ylabel="Missed fraud + review cost",
    )
    ax.legend()
    save_figure(fig, "p04_fraud_cost_curve")

    # Score new raw transactions through exactly the same feature code
    new = pd.DataFrame(
        {
            "type": ["TRANSFER", "PAYMENT", "CASH_OUT"],
            "amount": [123_456.78, 98_765.43, 543_678.31],
            "oldbalanceOrg": [123_456.78, 150_000.0, 600_000.0],
            "newbalanceOrig": [0.0, 51_234.57, 56_321.69],
            "oldbalanceDest": [68_786.68, 141_240.25, 89_974.81],
        }
    )
    for i, prob in enumerate(best.predict_proba(build_features(new))[:, 1], start=1):
        print(f"New transaction {i}: P(fraud) = {prob:.3f} -> {'ALERT' if prob >= threshold else 'pass'}")
    return results


if __name__ == "__main__":
    main()
