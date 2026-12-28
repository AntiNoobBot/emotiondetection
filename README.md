# Facial Expression / Emotion Detection — Capstone Rebuild

A CNN-based system that detects faces (OpenCV) and classifies their expression
(TensorFlow/Keras), with a real-time Tkinter GUI — the same shape of project
as the FITT/IIT Delhi capstone referenced on the CV.

## Honest scope note
This was rebuilt from scratch as a refresher, not recovered
from old files. The dataset used is a real, publicly available labeled face
dataset (LFW-derived facial-expression labels), not FER2013 — FER2013 was not available in the reconstruction environment. The pipeline,
architecture, and techniques are the same ones FER2013-based versions of this capstone use.

## Run the included classifier

Use a Python environment supported by TensorFlow for your platform (Python 3.12
is a reasonable starting point), a desktop with Tkinter, and a webcam.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

The published model and reconstructed class-label order are included. The
label order is derived from the sorted class list in the preprocessing script
and the retained classification report. Webcam inference has not been
retested after this maintenance update. The dependency list is not a lockfile.

## Optional training with your own authorized data

Training requires a separately obtained, appropriately licensed dataset
with images in `dataset/images/` and `dataset/data/legend.csv` (columns
`image` and `emotion`). Set `EMOTION_DATA_DIR` to a different local dataset
folder if needed. No dataset is distributed here.

```bash
python -m pip install -r requirements-training.txt
python prepare_data.py
python train.py
# macOS/Linux: evaluate the newly trained model without replacing the bundled one
EMOTION_MODEL_DIR=training_output python app.py
```

Training outputs default to the ignored `training_output/` directory, or
`EMOTION_OUTPUT_DIR` when set. Exact reproduction of the retained metrics
is not guaranteed without matching the original dataset and environment.

## Limitations and responsible use

This is an educational facial-expression classifier, not a reliable measure
of someone's internal emotional state. The reported accuracy comes from a
small held-out split of the reconstructed dataset, not an independent deployment
study. Do not use it for consequential decisions, surveillance, hiring,
clinical assessment or inference without consent. Process webcam frames locally
and only use images you have permission to use.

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
   feed in a Tkinter window. It requires a local webcam and desktop session.

## Results
- **Test accuracy: 62.2%** (vs. 25% chance baseline for 4 classes)
- Strongest classes: happiness (F1 0.68), surprise (F1 0.68)
- Weakest: anger (F1 0.44) — fewest examples and most visually ambiguous
  with neutral/disgust in this dataset
- Full precision/recall/F1 breakdown: `metrics.txt`
- See `training_curves.png` (recorded training and validation curves) and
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
