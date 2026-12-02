# 15. Handwriting Recognition with K-Means Clustering

K-means on 8x8 handwritten digits, fitted and labelled on training images and scored on held-out ones: accuracy 0.773 with 10 clusters and 0.929 with 40. A browser drawing pad lets you test your own digits.

| | |
|---|---|
| **Topic** | K-means clustering |
| **Files** | [kmeans_digits.py](kmeans_digits.py), [web/index.html](web/index.html), [web/pad.js](web/pad.js) |
| **Libraries** | NumPy, Matplotlib, scikit-learn; HTML and JavaScript |
| **Data** | scikit-learn built-in digits dataset |
| **Changes from the course version** | Held-out scoring; several cluster counts compared; fixed a pad bug that put drawn digits on a 0 to 7.6 scale instead of 0 to 16. |

## Run it

From the top folder of the repo:

```bash
python -m projects.p15_handwriting_kmeans.kmeans_digits
```

[Back to all projects](../../README.md)
