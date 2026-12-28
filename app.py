"""
Step 3: Real-time Emotion Detection app.

Opens the webcam, detects faces with OpenCV's Haar cascade (same detector used
in prepare_data.py), runs each detected face through the trained CNN, and
displays the live video feed with predicted-emotion labels drawn over each
face inside a simple Tkinter window.

Run locally (needs a webcam) with:
    python3 app.py
"""
import json
import os
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("EMOTION_MODEL_DIR", BASE_DIR)
MODEL_PATH = os.path.join(MODEL_DIR, "emotion_cnn.keras")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")
IMG_SIZE = 48

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


class EmotionApp:
    def __init__(self, window):
        self.window = window
        self.window.title("Real-Time Emotion Detection")

        with open(CLASSES_PATH) as f:
            self.classes = json.load(f)
        self.model = keras.models.load_model(MODEL_PATH)
        if self.model.output_shape[-1] != len(self.classes):
            raise ValueError("Model output size and class-label file do not agree.")

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam (index 0).")

        self.video_label = tk.Label(window)
        self.video_label.pack()

        self.status_label = tk.Label(window, text="Starting...", font=("Arial", 12))
        self.status_label.pack(pady=6)

        quit_btn = tk.Button(window, text="Quit", command=self.on_close)
        quit_btn.pack(pady=4)

        self.window.protocol("WM_DELETE_WINDOW", self.on_close)
        self.update_frame()

    def predict_emotion(self, face_gray):
        face = cv2.resize(face_gray, (IMG_SIZE, IMG_SIZE)).astype("float32") / 255.0
        face = np.expand_dims(face, axis=(0, -1))  # (1, 48, 48, 1)
        probs = self.model.predict(face, verbose=0)[0]
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx])

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

            labels_seen = []
            for (x, y, w, h) in faces:
                face_roi = gray[y:y + h, x:x + w]
                label, conf = self.predict_emotion(face_roi)
                labels_seen.append(f"{label} ({conf:.0%})")

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
                cv2.putText(frame, f"{label} {conf:.0%}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

            self.status_label.config(
                text="  |  ".join(labels_seen) if labels_seen else "No face detected"
            )

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            self.video_label.imgtk = img
            self.video_label.configure(image=img)

        self.window.after(15, self.update_frame)

    def on_close(self):
        self.cap.release()
        self.window.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    EmotionApp(root)
    root.mainloop()
