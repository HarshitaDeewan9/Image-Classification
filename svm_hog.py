import os
import cv2
import numpy as np
from glob import glob
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
import json
from datetime import datetime

DATA_DIR = "animals"
IMG_SIZE = 128

CLASSES = {
    "cat": 0,
    "dog": 1
}
def load_hog_data(root_dir):
    X, y = [], []

    for class_name, label in CLASSES.items():
        folder = os.path.join(root_dir, class_name)

        files = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            files.extend(glob(os.path.join(folder, ext)))

        print(f"Loading {class_name}: {len(files)} images")

        for f in tqdm(files):
            img = cv2.imread(f)
            if img is None:
                continue

            try:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            except Exception:
                continue

            features = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm='L2-Hys',
                feature_vector=True
            )

            X.append(features)
            y.append(label)

    return np.array(X), np.array(y)

print("Loading dataset...")
X, y = load_hog_data(DATA_DIR)

print("Feature matrix shape:", X.shape)
print("Labels shape:", y.shape)

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Linear SVM...")
clf = LinearSVC(max_iter=20000)
clf.fit(X_train, y_train)

print("\nEvaluating model...")
y_pred = clf.predict(X_val)

acc = accuracy_score(y_val, y_pred)
print("Accuracy:", acc)
print("\nClassification Report:\n")
print(classification_report(y_val, y_pred, target_names=["Cat", "Dog"]))

metrics = {
    "timestamp": datetime.now().isoformat(),
    "dataset": DATA_DIR,
    "image_size": IMG_SIZE,
    "hog_params": {
        "orientations": 9,
        "pixels_per_cell": [8, 8],
        "cells_per_block": [2, 2],
        "block_norm": "L2-Hys"
    },
    "train_size": len(X_train),
    "val_size": len(X_val),
    "accuracy": acc,
    "classification_report": classification_report(
        y_val, y_pred,
        target_names=["Cat", "Dog"],
        output_dict=True
    )
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Metrics saved to metrics.json")

def predict_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Image not found or unreadable")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        feature_vector=True
    ).reshape(1, -1)

    pred = clf.predict(features)[0]
    return "Dog" if pred == 1 else "Cat"

print(predict_image("animals/cat/00355-200124665.png"))
print(predict_image("animals/dog/00501-3846168663.png"))
