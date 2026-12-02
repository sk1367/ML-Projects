"""PCA on MAGIC gamma telescope data: how many components does a classifier need?

Upgrades on the course version:
- One script instead of two. The course wrote intermediate CSVs to pass data
  between scripts; here it stays in memory.
- The eigen-decomposition is done by hand once (to show what PCA is) and checked
  against scikit-learn's PCA.
- Instead of one comparison at 2 components, a cross-validated curve shows
  classifier accuracy for every number of components, next to all 10 raw features.

Data: data/telescope_data.csv (see data/README.md).
Run:  python -m projects.p16_pca_telescope.pca_telescope
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from mlf.common import RANDOM_STATE, data_path, print_header, save_figure


def manual_pca_variance(X: pd.DataFrame) -> np.ndarray:
    """Share of variance per component from the eigenvalues of the correlation matrix."""
    eigenvalues = np.linalg.eigvalsh(np.corrcoef(X.to_numpy(), rowvar=False))[::-1]
    return eigenvalues / eigenvalues.sum()


def main(df: pd.DataFrame | None = None) -> dict:
    if df is None:
        df = pd.read_csv(data_path("telescope_data.csv"), index_col=0)
    df = df.dropna()
    X, y = df.drop(columns="class"), (df["class"] == "g").astype(int)  # g = gamma (signal)

    share = manual_pca_variance(X)
    sk_share = PCA().fit(StandardScaler().fit_transform(X)).explained_variance_ratio_
    assert np.allclose(share, sk_share, atol=1e-8), "manual PCA disagrees with scikit-learn"
    n95 = int(np.argmax(np.cumsum(share) >= 0.95) + 1)

    print_header("Variance")
    print(f"{X.shape[1]} features; {n95} components keep 95% of the variance")

    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    svc = LinearSVC(C=1.0, max_iter=10_000)
    ks = range(1, X.shape[1] + 1)
    scores = [
        cross_val_score(
            make_pipeline(StandardScaler(), PCA(n_components=k), svc), X, y, cv=cv, n_jobs=-1
        ).mean()
        for k in ks
    ]
    all_raw = cross_val_score(make_pipeline(StandardScaler(), svc), X, y, cv=cv, n_jobs=-1).mean()
    two_raw = cross_val_score(make_pipeline(StandardScaler(), svc), X.iloc[:, :2], y, cv=cv).mean()

    print_header("Linear SVM accuracy (5-fold CV)")
    print(f"2 principal components: {scores[1]:.3f} | first 2 raw features: {two_raw:.3f}")
    print(f"{n95} components (95% var): {scores[n95 - 1]:.3f} | all raw features: {all_raw:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.bar(ks, share * 100, color="#1D4E89", label="per component")
    ax1.plot(ks, np.cumsum(share) * 100, "o-", color="#CF222E", label="cumulative")
    ax1.axhline(95, color="grey", linestyle=":")
    ax1.set(title="Variance explained", xlabel="Component", ylabel="%")
    ax1.legend()
    ax2.plot(ks, scores, "o-", color="#1D4E89", label="PCA components")
    ax2.axhline(all_raw, color="#CF222E", linestyle="--", label="all raw features")
    ax2.set(title="Classifier accuracy vs components kept", xlabel="Components", ylabel="CV accuracy")
    ax2.legend()
    save_figure(fig, "p16_pca_telescope")
    return {"n95": n95, "acc_by_k": scores, "acc_all_raw": all_raw}


if __name__ == "__main__":
    main()
