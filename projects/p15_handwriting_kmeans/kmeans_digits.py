"""K-means on 8x8 handwritten digits, then reading digits drawn in the browser pad.

Upgrades on the course version:
- Clusters are fitted and labelled on training images, then scored on held-out
  images. The course scored the same images it clustered, which flatters it.
- Reports adjusted Rand index alongside accuracy, so the result does not depend
  on how clusters were mapped to digits. ARI penalises extra clusters, so it is
  only a fair comparison at k=10.
- Tries more clusters than digits. Several clusters per digit can capture
  different writing styles (a 7 with and without a bar), and accuracy improves.

The drawing pad lives in web/: open web/index.html, draw four digits, copy the
array, and paste it into HAND_DRAWN below.

Bug fixed in the pad: it averaged RGB values, so blue ink topped out near 7.6
while scikit-learn's digits run from 0 to 16. The samples below were drawn with
the old pad, so they are rescaled by OLD_PAD_SCALE. Redraw with the fixed pad
and set OLD_PAD_SCALE to 1.

Run: python -m projects.p15_handwriting_kmeans.kmeans_digits
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split

from mlf.common import RANDOM_STATE, print_header, save_figure

# Old pad output = coverage * 122.3 / 16 for royal-blue ink (RGB mean 122.3);
# the correct value is coverage * 16, so multiply by 16 * 16 / 122.3.
OLD_PAD_SCALE = 16 * 16 / ((0x4B + 0x35 + 0xEF) / 3)

# Four digits drawn with the original pad in royal blue
# fmt: off
HAND_DRAWN = OLD_PAD_SCALE * np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5.03, 2.59, 0, 0, 0,
     0, 0, 0, 6.86, 3.81, 0, 0, 0, 0, 0, 0, 6.86, 3.81, 0, 0, 0,
     0, 0, 0, 6.86, 3.81, 0, 0, 0, 0, 0, 0, 6.86, 3.81, 0, 0, 0,
     0, 0, 0, 6.79, 3.74, 0, 0, 0, 0, 0, 0, 0.99, 0.38, 0, 0, 0],
    [0, 0, 0, 0, 0.53, 4.42, 0.53, 0, 0, 0.53, 7.40, 1.83, 1.52, 7.62, 1.52, 0,
     0, 0.76, 7.62, 2.29, 1.52, 7.62, 1.52, 0, 0, 0.91, 7.62, 2.29, 2.90, 7.62, 1.52, 0,
     0, 1.52, 7.62, 7.25, 7.62, 7.62, 1.52, 0, 0, 1.30, 7.63, 6.10, 4.05, 7.62, 1.52, 0,
     0, 0, 0.69, 0, 1.14, 7.47, 1.14, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 5.03, 6.10, 6.10, 6.10, 6.10, 6.10, 5.04, 0,
     3.66, 4.57, 4.57, 4.57, 4.57, 6.87, 6.56, 0, 0, 0, 0, 0, 0, 6.49, 5.12, 0,
     0, 0, 0.23, 2.29, 2.51, 7.55, 3.81, 0, 0, 0, 2.06, 7.62, 7.62, 7.62, 2.06, 0,
     0, 0, 0, 0.76, 3.36, 7.62, 0.92, 0, 0, 0, 0, 0, 4.58, 7.09, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0.08, 2.21, 2.29, 0.69, 0, 0, 0,
     0, 1.30, 7.63, 7.62, 5.34, 0, 0, 0, 0, 0, 0.69, 4.65, 6.86, 0, 0, 0,
     0, 0, 0, 3.81, 6.86, 0, 0, 0, 0, 0, 0.69, 4.96, 7.24, 5.18, 4.88, 0,
     0, 1.37, 7.24, 7.62, 7.62, 6.79, 6.41, 0, 0, 1.15, 6.94, 7.62, 5.41, 0.08, 0, 0],
])
# fmt: on
HAND_DRAWN_TRUTH = "1472"  # what was actually drawn


def cluster_to_digit(clusters: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Lookup table: cluster id -> most common true digit among its training images."""
    table = np.zeros(k, dtype=int)
    for c in range(k):
        members = labels[clusters == c]
        table[c] = np.bincount(members, minlength=10).argmax() if len(members) else -1
    return table


def evaluate(k: int, X_train, X_test, y_train, y_test) -> tuple[KMeans, np.ndarray, dict]:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_train)
    lookup = cluster_to_digit(km.labels_, y_train, k)
    test_clusters = km.predict(X_test)
    metrics = {
        "k": k,
        "test_accuracy": float(np.mean(lookup[test_clusters] == y_test)),
        "test_ari": float(adjusted_rand_score(y_test, test_clusters)),
    }
    return km, lookup, metrics


def main() -> list[dict]:
    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data,
        digits.target,
        test_size=0.25,
        stratify=digits.target,
        random_state=RANDOM_STATE,
    )

    print_header("Held-out results by number of clusters")
    results, models = [], {}
    for k in (10, 20, 40):
        km, lookup, m = evaluate(k, X_train, X_test, y_train, y_test)
        models[k] = (km, lookup)
        results.append(m)
        print(f"k={k:>2}: accuracy {m['test_accuracy']:.3f} | ARI {m['test_ari']:.3f}")

    km, lookup = models[10]
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
    for c, ax in enumerate(axes.flat):
        ax.imshow(km.cluster_centers_[c].reshape(8, 8), cmap="binary")
        ax.set_title(f"cluster {c} -> {lookup[c]}", fontsize=9)
        ax.axis("off")
    fig.suptitle("K-means centroids (k=10)")
    save_figure(fig, "p15_kmeans_centroids")

    print(f"\nHand-drawn digits (drawn as {HAND_DRAWN_TRUTH}):")
    for k, (km, lookup) in models.items():
        read = "".join(str(d) for d in lookup[km.predict(HAND_DRAWN)])
        hits = sum(a == b for a, b in zip(read, HAND_DRAWN_TRUTH, strict=True))
        print(f"  k={k:>2} reads {read} ({hits}/4 correct)")
    return results


if __name__ == "__main__":
    main()
