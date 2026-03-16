import os
import cv2
import numpy as np
from glob import glob
from skimage.feature import local_binary_pattern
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

LBP_RADIUS = 1
LBP_POINTS = 8 * LBP_RADIUS
LBP_METHOD = "uniform"

def extract_lbp_features(gray):
    lbp = local_binary_pattern(
        gray,
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method=LBP_METHOD
    )

    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(
        lbp.ravel(),
        bins=n_bins,
        range=(0, n_bins),
        density=True
    )

    return hist

def load_lbp_data(root_dir):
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

            features = extract_lbp_features(gray)
            X.append(features)
            y.append(label)

    return np.array(X), np.array(y)

print("Loading dataset...")
X, y = load_lbp_data(DATA_DIR)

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
    "lbp_params": {
        "radius": LBP_RADIUS,
        "points": LBP_POINTS,
        "method": LBP_METHOD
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

with open("metrics_lbp.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Metrics saved to metrics_lbp.json")

def predict_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Image not found or unreadable")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    features = extract_lbp_features(gray).reshape(1, -1)
    pred = clf.predict(features)[0]

    return "Dog" if pred == 1 else "Cat"

print(predict_image("animals/cat/00355-200124665.png"))
print(predict_image("animals/dog/00501-3846168663.png"))
