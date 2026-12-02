# 22. Classifying Galaxies with Convolutional Neural Networks

A CNN that classifies Galaxy Zoo images into four types. Early stopping uses a separate validation set, the test set is scored once, and the results include per-class recall, a confusion matrix and a gallery of conv-layer activations.

| | |
|---|---|
| **Topic** | Convolutional neural networks |
| **Files** | [train.py](train.py), [app.py](app.py) |
| **Libraries** | NumPy, Matplotlib, scikit-learn, TensorFlow, Flask |
| **Data** | galaxydata.npz (downloaded and cached automatically) |
| **Changes from the course version** | Train, validation and test splits; tf.data pipeline replaces deprecated ImageDataGenerator; augmentation layers; confusion matrix. |

## Notes

- The course stopped early on the test set, which quietly tunes to it.
- The flip augmentation layers are inside the model and switch off at inference.
- Run `train.py` before `app.py`, then open http://127.0.0.1:5000 for the gallery.

## Run it

From the top folder of the repo:

```bash
python -m projects.p22_galaxy_cnn.train
python -m projects.p22_galaxy_cnn.app
```

[Back to all projects](../../README.md)
