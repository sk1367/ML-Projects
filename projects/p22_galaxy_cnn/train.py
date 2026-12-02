"""Galaxy morphology CNN (Galaxy Zoo images, 4 classes), with an honest test set.

Upgrades on the course version:
- Three splits: train, validation (for early stopping) and test (scored once).
  The course stopped early on the test set, which quietly tunes to it.
- tf.data pipeline with caching and prefetching instead of the deprecated
  ImageDataGenerator; flips are random augmentation layers inside the model,
  so they run on the GPU if there is one and switch off at inference.
- Reports per-class recall and a confusion matrix, since accuracy alone hides
  which galaxy types get confused.
- Saves conv-layer activation maps for the gallery app (app.py).

Data: downloaded and cached on first run (see data/README.md).
Run:  python -m projects.p22_galaxy_cnn.train
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from mlf.common import OUTPUT_DIR, RANDOM_STATE, fetch, print_header, save_figure

DATA_URL = "https://content.codecademy.com/courses/deeplearning-with-tensorflow/galaxydata.npz"
CLASSES = ["Normal", "Ringed", "Merger", "Other"]
GALLERY_DIR = Path(__file__).parent / "static" / "images"


def load_galaxies() -> tuple[np.ndarray, np.ndarray]:
    with np.load(fetch(DATA_URL, "galaxydata.npz")) as data:
        return data["data"], data["labels"].argmax(axis=1)  # labels arrive one-hot


def build_cnn(input_shape: tuple[int, int, int], n_classes: int):
    from tensorflow import keras

    model = keras.Sequential(
        [
            keras.layers.Input(shape=input_shape),
            keras.layers.Rescaling(1 / 255),
            keras.layers.RandomFlip("horizontal_and_vertical", seed=RANDOM_STATE),
            keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            keras.layers.MaxPooling2D(2),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(n_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def make_dataset(X, y, batch_size: int, shuffle: bool):
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((X, y)).cache()
    if shuffle:
        ds = ds.shuffle(len(X), seed=RANDOM_STATE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def save_activations(model, images: np.ndarray, labels: np.ndarray, n: int = 5) -> None:
    """Write input images and conv feature maps for the Flask gallery."""
    from tensorflow import keras

    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    convs = [layer.output for layer in model.layers if isinstance(layer, keras.layers.Conv2D)]
    extractor = keras.Model(model.inputs[0], convs)
    preds = model.predict(images[:n], verbose=0).argmax(axis=1)
    for i in range(n):
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(images[i])
        ax.set_title(f"pred {CLASSES[preds[i]]} | true {CLASSES[labels[i]]}", fontsize=8)
        ax.axis("off")
        fig.savefig(GALLERY_DIR / f"galaxy_{i}.png", dpi=110)
        plt.close(fig)
        for layer_idx, act in enumerate(extractor(images[i : i + 1], training=False)):
            maps = act.shape[-1]
            fig, axes = plt.subplots(1, maps, figsize=(maps * 0.9, 1.2))
            for f, ax in enumerate(axes):
                ax.imshow(act[0, :, :, f], cmap="viridis")
                ax.axis("off")
            fig.savefig(GALLERY_DIR / f"galaxy_{i}_conv{layer_idx}.png", dpi=110)
            plt.close(fig)


def main(
    images: np.ndarray | None = None, labels: np.ndarray | None = None, epochs: int = 30, batch_size: int = 32
) -> dict:
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    if images is None:
        images, labels = load_galaxies()
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        images, labels, test_size=0.2, stratify=labels, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.2, stratify=y_tmp, random_state=RANDOM_STATE
    )
    print(f"Images {images.shape}; train {len(X_train)}, val {len(X_val)}, test {len(X_test)}")

    model = build_cnn(images.shape[1:], len(CLASSES))
    history = model.fit(
        make_dataset(X_train, y_train, batch_size, shuffle=True),
        validation_data=make_dataset(X_val, y_val, batch_size, shuffle=False),
        epochs=epochs,
        verbose=2,
        shuffle=False,  # the tf.data pipeline already shuffles
        callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
    )

    print_header("Test set (scored once)")
    pred = model.predict(make_dataset(X_test, y_test, batch_size, shuffle=False), verbose=0).argmax(axis=1)
    print(
        classification_report(y_test, pred, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0)
    )
    cm = confusion_matrix(y_test, pred, labels=range(len(CLASSES)))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(cm)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history.history["accuracy"], label="train")
    ax.plot(history.history["val_accuracy"], label="validation")
    ax.set(title="Galaxy CNN training", xlabel="Epoch", ylabel="Accuracy")
    ax.legend()
    save_figure(fig, "p22_galaxy_training")
    save_activations(model, X_test, y_test)
    print(f"Gallery images written to {GALLERY_DIR}; run app.py to view. Figures in {OUTPUT_DIR}.")
    return {"test_accuracy": float((pred == y_test).mean()), "confusion": cm}


if __name__ == "__main__":
    main()
