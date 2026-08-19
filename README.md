# Cat vs. Dog Image Classification with Handcrafted Features and SVMs

This repository compares three classical computer-vision pipelines for binary image classification. Each experiment converts cat and dog images into a different handcrafted feature representation and trains a linear Support Vector Machine (SVM) on those features:

- **Histogram of Oriented Gradients (HOG)** — captures local edge directions and object shape.
- **Local Binary Pattern (LBP)** — summarizes local micro-texture patterns.
- **Gray-Level Co-occurrence Matrix (GLCM)** — describes second-order grayscale texture statistics.

All three experiments use the same preprocessing, class mapping, stratified train/validation split, classifier family, and evaluation metrics. This makes the saved results a focused comparison of feature representations.

> **Current best experiment:** HOG + Linear SVM, with **83.5% validation accuracy** and **0.8345 macro F1-score** on the saved 200-image validation split.

## Table of contents

- [Project objective](#project-objective)
- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Common experiment pipeline](#common-experiment-pipeline)
- [Experiments](#experiments)
- [Results and comparison](#results-and-comparison)
- [Installation](#installation)
- [Running the experiments](#running-the-experiments)
- [Outputs and inference](#outputs-and-inference)
- [Reproducibility](#reproducibility)
- [Interpretation](#interpretation)
- [Known limitations](#known-limitations)
- [Suggested next experiments](#suggested-next-experiments)
- [Troubleshooting](#troubleshooting)

## Project objective

The goal is to investigate how well traditional feature engineering can separate cats from dogs without using a convolutional neural network or transfer learning. The project asks:

> When the classifier and evaluation protocol are held constant, which handcrafted descriptor—HOG, LBP, or GLCM—works best for this dataset?

The label mapping is fixed in all scripts:

| Folder/class | Numeric label | Display label |
|---|---:|---|
| `cat` | `0` | Cat |
| `dog` | `1` | Dog |

## Repository structure

```text
Image Classification/
├── animals/
│   ├── cat/                  # 500 cat images
│   └── dog/                  # 500 dog images
├── svm_hog.py                # HOG feature experiment
├── svm_lbp.py                # LBP feature experiment
├── svm_glcm.py               # GLCM feature experiment
├── metrics.json              # Saved HOG results
├── metrics_lbp.json          # Saved LBP results
├── metrics_glcm.json         # Saved GLCM results
├── requirements.txt          # Python dependencies
└── README.md
```

Run the scripts from the repository root. `DATA_DIR` and the built-in example image paths are relative paths.

## Dataset

The checked-in dataset contains **1,000 PNG images**:

| Class | Images | Dataset share |
|---|---:|---:|
| Cat | 500 | 50% |
| Dog | 500 | 50% |
| **Total** | **1,000** | **100%** |

Source: [Dog vs Cat dataset on Kaggle](https://www.kaggle.com/datasets/anthonytherrien/dog-vs-cat)

Expected layout:

```text
animals/
├── cat/
│   ├── image_1.png
│   └── ...
└── dog/
    ├── image_1.png
    └── ...
```

The loaders recognize lowercase `*.jpg`, `*.jpeg`, and `*.png`. Files that OpenCV cannot read, resize, or convert are skipped. The scripts report discovered files, but not the final skipped-file count.

### Validation split

Every experiment uses:

- 80% training data: **800 images**
- 20% validation data: **200 images**
- class-stratified sampling
- `random_state=42`

Because the dataset is balanced and stratified, the saved validation set has 100 cats and 100 dogs.

## Common experiment pipeline

Each script independently:

1. Discovers images under `animals/cat` and `animals/dog`.
2. Reads images with OpenCV.
3. Resizes them to **128 × 128 pixels**.
4. Converts them to grayscale.
5. Extracts HOG, LBP, or GLCM features.
6. Creates a stratified training/validation split.
7. Fits `sklearn.svm.LinearSVC(max_iter=20000)`.
8. Predicts validation labels.
9. Calculates accuracy and a classification report.
10. Writes metrics and experiment parameters to JSON.
11. Runs two hard-coded example predictions.

No feature scaling, augmentation, cross-validation, or hyperparameter search is currently applied. Other `LinearSVC` settings use scikit-learn defaults.

## Experiments

### 1. HOG + Linear SVM

Implemented in [`svm_hog.py`](svm_hog.py).

HOG accumulates local gradient orientations and normalizes neighboring cells in blocks. It is well suited to contours, silhouettes, and localized edge arrangements.

| Parameter | Value |
|---|---|
| Input | 128 × 128 grayscale |
| Orientations | 9 |
| Pixels per cell | 8 × 8 |
| Cells per block | 2 × 2 |
| Block normalization | L2-Hys |
| Feature vector | Flattened |
| Feature length | 8,100 |
| Classifier | LinearSVC, 20,000 max iterations |

There are 16 × 16 cells and 15 × 15 overlapping blocks. Each block contributes `2 × 2 × 9 = 36` values, giving `15 × 15 × 36 = 8,100` features.

**Saved result:** 83.5% accuracy and 0.8345 macro F1. See [`metrics.json`](metrics.json).

### 2. LBP + Linear SVM

Implemented in [`svm_lbp.py`](svm_lbp.py).

LBP compares pixels with their neighbors to encode local texture. The script converts the LBP image into one normalized global histogram, so spatial location is discarded.

| Parameter | Value |
|---|---|
| Input | 128 × 128 grayscale |
| Radius | 1 pixel |
| Sampling points | 8 |
| Method | `uniform` |
| Histogram normalization | Density |
| Expected feature length | 10 bins |
| Classifier | LinearSVC, 20,000 max iterations |

The implementation derives the histogram bin count from the maximum code in each image. A fixed bin count would be safer; see [Known limitations](#known-limitations).

**Saved result:** 68.5% accuracy and 0.6849 macro F1. See [`metrics_lbp.json`](metrics_lbp.json).

### 3. GLCM + Linear SVM

Implemented in [`svm_glcm.py`](svm_glcm.py).

GLCM measures how often pairs of grayscale values occur at specified distances and directions. Standard statistics summarize those matrices into a compact texture descriptor.

| Parameter | Value |
|---|---|
| Input | 128 × 128 grayscale, `uint8` |
| Pixel levels | 256 |
| Distances | 1 and 2 pixels |
| Angles | 0°, 45°, 90°, and 135° |
| Symmetric / normalized | Yes / yes |
| Properties | Contrast, dissimilarity, homogeneity, energy, correlation, ASM |
| Feature length | 48 |
| Classifier | LinearSVC, 20,000 max iterations |

The descriptor contains `6 properties × 2 distances × 4 angles = 48` values per image.

**Saved result:** 77.0% accuracy and 0.7692 macro F1. See [`metrics_glcm.json`](metrics_glcm.json).

## Results and comparison

These figures come from the committed metric files. All experiments used 800 training and 200 validation images.

| Rank | Features | Accuracy | Macro precision | Macro recall | Macro F1 |
|---:|---|---:|---:|---:|---:|
| 1 | **HOG** | **83.50%** | **83.91%** | **83.50%** | **83.45%** |
| 2 | **GLCM** | **77.00%** | **77.39%** | **77.00%** | **76.92%** |
| 3 | **LBP** | **68.50%** | **68.52%** | **68.50%** | **68.49%** |

### Per-class metrics

| Features | Class | Precision | Recall | F1-score | Support |
|---|---|---:|---:|---:|---:|
| HOG | Cat | 80.18% | 89.00% | 84.36% | 100 |
| HOG | Dog | 87.64% | 78.00% | 82.54% | 100 |
| GLCM | Cat | 74.11% | 83.00% | 78.30% | 100 |
| GLCM | Dog | 80.68% | 71.00% | 75.53% | 100 |
| LBP | Cat | 69.07% | 67.00% | 68.02% | 100 |
| LBP | Dog | 67.96% | 70.00% | 68.97% | 100 |

### Confusion matrices reconstructed from the reports

The integer counts follow from recall and support in the saved reports:

| Features | True cats → Cat | True cats → Dog | True dogs → Cat | True dogs → Dog |
|---|---:|---:|---:|---:|
| HOG | 89 | 11 | 22 | 78 |
| GLCM | 83 | 17 | 29 | 71 |
| LBP | 67 | 33 | 30 | 70 |

HOG improves absolute accuracy by **6.5 percentage points** over GLCM and **15.0 points** over LBP. HOG and GLCM identify cats more reliably than dogs on this split. LBP is more balanced but less accurate overall.

## Installation

Python 3.9 or newer is recommended.

### Windows PowerShell

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked, call the environment directly:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

[`requirements.txt`](requirements.txt) installs NumPy, OpenCV, scikit-image, scikit-learn, and tqdm. It specifies minimum rather than exact versions, so future releases may produce small differences.

## Running the experiments

From the repository root:

```powershell
# HOG; overwrites metrics.json
python svm_hog.py

# LBP; overwrites metrics_lbp.json
python svm_lbp.py

# GLCM; overwrites metrics_glcm.json
python svm_glcm.py
```

To run all three, execute the commands in sequence. Each script retrains independently and does not reuse extracted features or classifiers.

## Outputs and inference

Each run prints discovered image counts, matrix shapes, training status, validation accuracy, a per-class report, the metrics path, and two example predictions.

The JSON structure is:

```json
{
  "timestamp": "experiment completion time",
  "dataset": "animals",
  "image_size": 128,
  "<feature>_params": {},
  "train_size": 800,
  "val_size": 200,
  "accuracy": 0.0,
  "classification_report": {}
}
```

Metrics are overwritten on every run; there is no experiment history. Models and extracted features are not saved.

Each script defines `predict_image(path)` after training. It applies matching preprocessing and returns `"Cat"` or `"Dog"`:

```python
print(predict_image("path/to/new_image.jpg"))
```

The existing scripts end with one cat and one dog example. Replace those paths to test another image. Importing a script is not lightweight: because there is no `if __name__ == "__main__":` guard, import triggers loading, training, evaluation, metric writing, and example inference.

## Reproducibility

The split is repeatable for the same ordered file list:

```python
train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)
```

For the closest reproduction of committed metrics:

1. Use the same 500 cat and 500 dog files.
2. Preserve filenames and directory structure.
3. Run from the repository root.
4. Use compatible dependency versions.
5. Do not add or remove images before rerunning.

Exact Python and resolved package versions were not recorded, so bit-for-bit reproduction is not guaranteed. The saved local timestamps are:

| Experiment | Timestamp |
|---|---|
| HOG | `2026-01-22T11:10:02.714352` |
| LBP | `2026-01-22T11:13:40.211973` |
| GLCM | `2026-01-22T11:17:11.940842` |

No timezone is stored.

## Interpretation

- **HOG performs best** because cat/dog recognition benefits from spatially localized shape and edge information. HOG retains coarse spatial structure through overlapping blocks.
- **GLCM ranks second** because fur and grayscale organization are useful, but 48 global statistics cannot fully represent shape, face geometry, pose, or spatial layout.
- **LBP performs worst in its current form** because a global histogram discards texture location. Backgrounds, fur, lighting, and compression may also create similar local patterns across classes.

These are interpretations of descriptor design and the observed metrics, not causal conclusions. One holdout split cannot establish statistical significance.

## Known limitations

### Evaluation

- One 80/20 holdout is used instead of repeated runs or cross-validation.
- There is no separate untouched test set.
- Confidence intervals and variance are not reported.
- Images are split individually. Near-duplicates or related images, if present, are not grouped and could inflate performance.

### Modeling

- Only default `LinearSVC` settings are tested; `C`, class weights, and kernels are not tuned.
- Features are not standardized. This especially affects GLCM properties with different numeric scales.
- Direct 128 × 128 resizing does not preserve aspect ratio and can distort shapes.
- Grayscale conversion discards color.
- There is no augmentation or robustness testing.
- Combined descriptors such as HOG + GLCM are not evaluated.

### Engineering

- Models are not serialized, so inference requires retraining.
- Feature matrices are not cached.
- Configuration is hard-coded rather than exposed through a CLI.
- Importing scripts runs the experiment and overwrites metrics.
- Prediction returns a label, not a calibrated probability.
- Uppercase extensions such as `.PNG` may not be found on case-sensitive systems.
- Corrupt images are silently skipped.
- There are no automated tests.
- Dependencies are not locked to exact versions.

### LBP histogram robustness

`svm_lbp.py` calculates `n_bins` separately from `lbp.max()` for every image. If an image lacks the highest possible uniform-LBP code, its histogram can be shorter than other histograms, causing a ragged array or conversion failure. For `uniform` LBP, a fixed `LBP_POINTS + 2` bin count is safer.

## Suggested next experiments

1. **Use k-fold cross-validation** and report mean and standard deviation for accuracy and macro F1.
2. **Create a final test set** used once after model selection.
3. **Tune the SVM**, especially `C`, and compare kernels where practical.
4. **Scale features** with `StandardScaler` inside a scikit-learn pipeline, particularly for GLCM.
5. **Combine descriptors** to test whether shape and texture complement one another.
6. **Use spatial LBP**, computing histograms over a grid rather than the whole image.
7. **Quantize GLCM grayscale levels** and compare 16, 32, 64, and 256 levels.
8. **Preserve aspect ratio** with padding or controlled cropping.
9. **Add color descriptors** alongside grayscale features.
10. **Persist pipelines** with joblib, including preprocessing configuration and labels.
11. **Build a CLI** for feature type, paths, image size, seed, and output location.
12. **Save diagnostics** such as confusion matrices, misclassified galleries, time, and memory use.
13. **Add a transfer-learning baseline** for comparison with classical features.

## Troubleshooting

### `Image not found or unreadable`

Confirm the path exists, is relative to the launch directory, and is decodable by OpenCV.

### No images are discovered

Check for `animals/cat` and `animals/dog`, with lowercase `.jpg`, `.jpeg`, or `.png` extensions.

### `ModuleNotFoundError`

Activate the intended virtual environment and run:

```powershell
pip install -r requirements.txt
```

### `LinearSVC` convergence warning

The scripts allow 20,000 iterations. If warnings remain, scale features and tune tolerance and regularization before simply raising the limit.

### LBP array shape error

Per-image histogram lengths may differ. Use a fixed `LBP_POINTS + 2` bin count for uniform LBP.

## Scope

This is an educational comparison of classical computer-vision features. It is not packaged as a production inference service, and its validation metrics are not performance guarantees for unrelated imagery.
