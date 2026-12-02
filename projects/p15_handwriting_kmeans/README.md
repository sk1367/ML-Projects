# 15. Handwriting Recognition with K-Means Clustering

K-means on 8x8 handwritten digits, fitted and labelled on training images and scored on held-out ones: accuracy 0.773 with 10 clusters and 0.929 with 40. A browser drawing pad lets you test your own digits.

| | |
|---|---|
| **Topic** | K-means clustering |
| **Files** | [kmeans_digits.py](kmeans_digits.py), [web/index.html](web/index.html), [web/pad.js](web/pad.js) |
| **Libraries** | NumPy, Matplotlib, scikit-learn; HTML and JavaScript |
| **Data** | scikit-learn built-in digits dataset |
| **Changes from the course version** | Held-out scoring; several cluster counts compared; fixed a pad bug that put drawn digits on a 0 to 7.6 scale instead of 0 to 16. |

## Notes

- Adjusted Rand index is reported next to accuracy, so the result does not depend on how clusters were mapped to digits. It penalises extra clusters, so it is only a fair comparison at k=10.
- More clusters than digits can capture different writing styles, such as a 7 with and without a bar.
- To use the drawing pad, open `web/index.html`, draw four digits, copy the array and paste it into `HAND_DRAWN` in `kmeans_digits.py`.
- The saved samples were drawn with the old pad, which averaged RGB values, so they are rescaled by `OLD_PAD_SCALE`. If you redraw them with the fixed pad, set `OLD_PAD_SCALE` to 1.

## Run it

From the top folder of the repo:

```bash
python -m projects.p15_handwriting_kmeans.kmeans_digits
```

[Back to all projects](../../README.md)
