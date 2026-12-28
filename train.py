"""
Step 2: Train a CNN to classify facial expressions.

Loads X.npy / y.npy / classes.json produced by prepare_data.py, splits into
train/val/test (Module 4 concept), builds a small CNN (Module 3), trains with
light augmentation, and evaluates with accuracy / precision / recall / F1 /
confusion matrix (Module 4 metrics).
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("EMOTION_OUTPUT_DIR", os.path.join(BASE_DIR, "training_output"))
IMG_SIZE = 48
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


def load_data():
    X = np.load(os.path.join(OUT_DIR, "X.npy"))
    y = np.load(os.path.join(OUT_DIR, "y.npy"))
    with open(os.path.join(OUT_DIR, "classes.json")) as f:
        classes = json.load(f)
    X = X.astype("float32") / 255.0
    X = np.expand_dims(X, -1)  # (N, 48, 48, 1)
    return X, y, classes


def build_model(num_classes):
    model = keras.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    X, y, classes = load_data()
    num_classes = len(classes)
    print(f"Classes: {classes}")
    print(f"Dataset: {X.shape[0]} images, {num_classes} classes")

    # Train / val / test split (Module 4: honest held-out evaluation)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )
    print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    # Handle mild class imbalance (surprise/anger have fewer samples than neutral/happiness)
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}
    print(f"Class weights: {class_weight_dict}")

    # Light data augmentation to help generalization on a modest-sized dataset
    augment = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_ds = train_ds.shuffle(len(X_train), seed=SEED).batch(32)
    train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y),
                             num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(32).prefetch(tf.data.AUTOTUNE)

    model = build_model(num_classes)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_accuracy"),
        keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5, monitor="val_loss"),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=60,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=2,
    )

    # --- Evaluation on the held-out TEST set (never seen during training/tuning) ---
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}  Test loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    report = classification_report(y_test, y_pred, target_names=classes, digits=3)
    print("\nClassification report:\n", report)

    cm = confusion_matrix(y_test, y_pred)

    # Save artifacts
    model.save(os.path.join(OUT_DIR, "emotion_cnn.keras"))

    with open(os.path.join(OUT_DIR, "metrics.txt"), "w") as f:
        f.write(f"Test accuracy: {test_acc:.4f}\nTest loss: {test_loss:.4f}\n\n")
        f.write(report)

    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=120)

    # Confusion matrix plot
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks(range(num_classes))
    ax2.set_yticks(range(num_classes))
    ax2.set_xticklabels(classes, rotation=45, ha="right")
    ax2.set_yticklabels(classes)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True")
    ax2.set_title("Confusion Matrix (test set)")
    for i in range(num_classes):
        for j in range(num_classes):
            ax2.text(j, i, cm[i, j], ha="center", va="center",
                      color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax2, fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=120)

    print("\nSaved: emotion_cnn.keras, metrics.txt, training_curves.png, confusion_matrix.png")


if __name__ == "__main__":
    main()
