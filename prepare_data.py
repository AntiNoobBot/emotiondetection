"""
Step 1: Data preparation for the Emotion Detection capstone.

- Loads the labeled face dataset (data/legend.csv + images/).
- Uses OpenCV's Haar cascade to detect and crop the face region from each image
  (mirrors what a real webcam pipeline does: detect face -> crop -> classify).
- Resizes to 48x48 grayscale (the standard FER-style input size).
- Caps per-class counts so training is tractable on CPU and classes aren't wildly
  imbalanced. Drops classes with too few usable samples (fear, contempt).
- Saves X.npy, y.npy, and classes.json for the training script to consume.
"""
import os
import json
import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("EMOTION_DATA_DIR", os.path.join(BASE_DIR, "dataset"))
IMG_DIR = os.path.join(DATA_DIR, "images")
LEGEND_CSV = os.path.join(DATA_DIR, "data", "legend.csv")
OUT_DIR = os.environ.get("EMOTION_OUTPUT_DIR", os.path.join(BASE_DIR, "training_output"))

IMG_SIZE = 48
MAX_PER_CLASS = 500      # cap dominant classes (neutral, happiness)
MIN_USABLE_CLASS = 150   # drop classes that can't reach this after face detection

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def crop_face(gray_img):
    """Detect the largest face in a grayscale image and return a cropped, resized copy."""
    faces = face_cascade.detectMultiScale(
        gray_img, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) == 0:
        return None
    # pick the largest detected face box
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = gray_img[y:y + h, x:x + w]
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    return face


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(LEGEND_CSV)
    df["emotion"] = df["emotion"].str.lower()

    # Shuffle so our per-class cap doesn't bias toward alphabetically-first users
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    counts = {}
    X, y = [], []
    skipped_no_face = 0
    skipped_missing_file = 0

    for _, row in df.iterrows():
        label = row["emotion"]
        if counts.get(label, 0) >= MAX_PER_CLASS:
            continue

        img_path = os.path.join(IMG_DIR, row["image"])
        if not os.path.exists(img_path):
            skipped_missing_file += 1
            continue

        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            skipped_missing_file += 1
            continue

        face = crop_face(gray)
        if face is None:
            skipped_no_face += 1
            continue

        X.append(face)
        y.append(label)
        counts[label] = counts.get(label, 0) + 1

        # Early exit once every class we care about is capped (checked cheaply)
        if len(counts) >= 6 and all(c >= MAX_PER_CLASS for c in counts.values() if c > 0) and \
           sum(1 for c in counts.values() if c >= MAX_PER_CLASS) >= 5:
            pass  # let it keep going a bit; cheap enough, avoids overcomplicating loop logic

    print("Per-class counts after face detection/capping:")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:12s} {v}")
    print(f"Skipped (no face detected): {skipped_no_face}")
    print(f"Skipped (missing/unreadable file): {skipped_missing_file}")

    # Drop classes that ended up too small to train on meaningfully
    keep_classes = [c for c, n in counts.items() if n >= MIN_USABLE_CLASS]
    keep_classes.sort()
    print(f"\nKeeping classes: {keep_classes}")

    X_arr, y_arr = [], []
    for xi, yi in zip(X, y):
        if yi in keep_classes:
            X_arr.append(xi)
            y_arr.append(yi)

    X_arr = np.array(X_arr, dtype=np.uint8)
    class_to_idx = {c: i for i, c in enumerate(keep_classes)}
    y_idx = np.array([class_to_idx[label] for label in y_arr], dtype=np.int64)

    print(f"\nFinal dataset: X={X_arr.shape}, y={y_idx.shape}")

    np.save(os.path.join(OUT_DIR, "X.npy"), X_arr)
    np.save(os.path.join(OUT_DIR, "y.npy"), y_idx)
    with open(os.path.join(OUT_DIR, "classes.json"), "w") as f:
        json.dump(keep_classes, f)

    print("Saved X.npy, y.npy, classes.json")


if __name__ == "__main__":
    main()
