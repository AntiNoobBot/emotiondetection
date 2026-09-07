# Facial Expression / Emotion Detection — Capstone Rebuild

A CNN-based system that detects faces (OpenCV) and classifies their expression
(TensorFlow/Keras), with a real-time Tkinter GUI — the same shape of project
as the FITT/IIT Delhi capstone referenced on the CV.

## Honest scope note
This was rebuilt from scratch in this session as a refresher, not recovered
from old files. The dataset used is a real, publicly available labeled face
dataset (LFW-derived facial-expression labels), not FER2013 — FER2013 itself
wasn't reachable from this sandboxed environment. The pipeline, architecture,
and techniques are the same ones FER2013-based versions of this capstone use.

## Pipeline
1. **`prepare_data.py`** — loads ~13.7k labeled face images, runs OpenCV Haar
   cascade face detection to crop just the face region, resizes to 48x48
   grayscale, caps per-class counts, and drops classes without enough clean
   detections. Final usable set: **1,552 images across 4 classes** — anger,
   happiness, neutral, surprise. (sadness/disgust/fear/contempt had too few
   clean face-crops to train on reliably.)
2. **`train.py`** — 70/15/15 train/val/test split (stratified), a CNN
   (3 conv blocks + batch norm + dropout + dense head, ~730k params), light
   data augmentation, class-weighting for the mild imbalance, early stopping.
   Saves the trained model plus training curves and a confusion matrix.
3. **`app.py`** — loads the trained model and runs live webcam inference:
   detect face → crop → classify → draw label + confidence over the video
   feed in a Tkinter window. (Needs a real webcam to run — can't execute
   headless in this sandbox, but it's a complete, runnable script.)

## Results
- **Test accuracy: 62.2%** (vs. 25% chance baseline for 4 classes)
- Strongest classes: happiness (F1 0.68), surprise (F1 0.68)
- Weakest: anger (F1 0.44) — fewest examples and most visually ambiguous
  with neutral/disgust in this dataset
- Full precision/recall/F1 breakdown: `metrics.txt`
- See `training_curves.png` (no overfitting — train/val track closely) and
  `confusion_matrix.png`

## What this demonstrates (maps back to the curriculum)
- **Module 3 (CNNs)**: conv/pooling stack, non-linear activations, dropout
- **Module 4 (Data)**: face detection as a preprocessing step, stratified
  train/val/test split, class weighting, precision/recall/F1/confusion matrix
- **Module 6 (Tools)**: TensorFlow/Keras for the model, OpenCV for vision
- **Real-world application**: end-to-end from raw images to a usable
  real-time GUI tool

## Files
- `prepare_data.py`, `train.py`, `app.py` — the three pipeline stages
- `emotion_cnn.keras` — trained model
- `classes.json` — class label order the model outputs
- `metrics.txt`, `training_curves.png`, `confusion_matrix.png` — results
