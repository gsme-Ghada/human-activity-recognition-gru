# Human Activity Recognition with GRU (UCI HAR Smartphones)

A deep learning project that classifies human activities from smartphone sensor signals using a Gated Recurrent Unit (GRU) network. The approach follows the paper *"Recognition of human activity using GRU deep learning algorithm"* (Mohsen, 2023), adapted to the UCI HAR dataset.

## Overview

Human Activity Recognition (HAR) is the task of identifying what a person is doing (walking, sitting, etc.) from sensor data. This project:

1. Loads and analyses raw accelerometer and gyroscope signals.
2. Preprocesses them into fixed-length windows ready for a sequence model.
3. Trains a GRU classifier on the processed data.

The data is **time-series sensor data, not images**. Each sample is a short sequence of sensor readings, which is why a recurrent model such as a GRU is a natural fit.

## Dataset

**Human Activity Recognition Using Smartphones** (UCI Machine Learning Repository)
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

| Property | Value |
|---|---|
| Participants | 30 volunteers (age 19-48) |
| Device | Samsung Galaxy S II, worn on the waist |
| Sensors | 3-axis accelerometer and 3-axis gyroscope |
| Sampling rate | 50 Hz |
| Window | 2.56 s (128 readings), 50% overlap |
| Activities (6) | Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying |
| Original split | 21 subjects train (7,352 windows), 9 subjects test (2,947 windows), split by subject |

The dataset provides two representations:

- **561 engineered features** per window (time and frequency domain).
- **Raw inertial signals**: 9 channels x 128 time steps per window. This is what the GRU uses.

The 9 channels are `body_acc_{x,y,z}`, `body_gyro_{x,y,z}` and `total_acc_{x,y,z}`.

> The dataset is not included in this repository. Download it from the link above and extract it (the archive contains a nested zip) into the project folder.

## Repository Structure

```
.
├── README.md
├── har_data_processing_clean.ipynb   # data loading, EDA, preprocessing
├── UCI HAR Dataset/                  # raw data (not tracked by git)
└── processed/                        # generated arrays (not tracked by git)
    ├── X_train.npy  y_train.npy
    ├── X_val.npy    y_val.npy
    ├── X_test.npy   y_test.npy
    └── scaler_mean.npy  scaler_std.npy
```

## Data Processing Pipeline

Implemented in `har_data_processing_clean.ipynb`.

1. **Loading.** The 9 raw signal files are stacked into an array of shape `(samples, 128, 9)`. Labels are shifted to `0-5`.
2. **Exploratory analysis.**
   - Class distribution (train and test)
   - Windows per subject
   - Example signals per activity (accelerometer and gyroscope)
   - Static vs. dynamic activities (std of body acceleration magnitude)
   - Gravity direction per activity
   - Per-channel statistics and channel correlation
   - PCA of the 561 engineered features
3. **Train / validation split.** The original training set is split **by subject** (17 train subjects, 4 validation subjects, fixed seed 42). Windows overlap by 50%, so a random window-level split would leak near-duplicate samples between train and validation. The original test set is left untouched.
4. **Standardization.** Mean and standard deviation are computed per channel on the training set only and applied to validation and test.
5. **Export.** Arrays are saved as `.npy` files in `processed/`.

### Resulting shapes

| Set | Subjects | Shape |
|---|---|---|
| Train | 17 | `(5952, 128, 9)` |
| Validation | 4 | `(1400, 128, 9)` |
| Test | 9 | `(2947, 128, 9)` |

An optional 3-channel variant (`total_acc` only) can be built from channels 6-8 to mirror the accelerometer-only setup of the reference paper.

## Getting Started

### Requirements

- Python 3.9+
- numpy, pandas, matplotlib, scikit-learn, jupyter

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### Run

1. Download and extract the dataset so the folder `UCI HAR Dataset/` sits next to the notebook.
2. Open `har_data_processing_clean.ipynb` and set `DATA_DIR` in the first cell if your path differs.
3. Run all cells. The processed arrays will appear in `processed/`.

## Model

The reference paper uses the following GRU configuration, which serves as our starting point:

| Component | Setting |
|---|---|
| Architecture | 2 stacked GRU layers (32 units each) + softmax output (6 classes) |
| Optimizer | Adam, learning rate 0.0025 |
| Loss | Categorical cross-entropy |
| Batch size / epochs | 64 / 50 |

Input shape for this project is `(128, 9)` (or `(128, 3)` for the accelerometer-only variant), compared with `(90, 3)` in the paper.

## Evaluation

Planned metrics: accuracy, precision, recall, F1-score, confusion matrix, and ROC / precision-recall curves, evaluated on the held-out test set only once, after model selection on the validation set.

## Results

_To be added after training._

## Reference

S. Mohsen, "Recognition of human activity using GRU deep learning algorithm," *Multimedia Tools and Applications*, vol. 82, pp. 47733-47749, 2023. https://doi.org/10.1007/s11042-023-15571-y

D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, "A Public Domain Dataset for Human Activity Recognition Using Smartphones," ESANN, 2013.

## Team

_Add team members and roles here._
