# Human Activity Recognition from Smartphone Sensors

Deep learning course project. We re-implement the GRU model from *"Recognition of human activity using GRU deep learning algorithm"* (Mohsen, 2023), adapt it to the **UCI HAR** dataset, and evaluate an improved **multi-scale CNN-BiGRU with temporal attention**. A local web application (**MotionAI**) runs the trained models on real phone recordings.

> The data are time series from smartphone sensors, not images. Each sample is a 2.56-second window of accelerometer and gyroscope readings.

## Results at a glance

All models are evaluated on the **official UCI HAR test split** (9 subjects, 2,947 windows) that no training fold ever sees.

| Model | Runs | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Published GRU, WISDM dataset (for reference) | - | 97.08 | 97.11 | 97.09 | 97.10 |
| Simple GRU (1 layer) | 1 | 89.68 | 90.34 | 89.75 | 89.82 |
| Adapted paper GRU (2 layers) | 1 | 90.46 | 91.39 | 90.10 | 90.17 |
| Initial CNN-GRU | 3 seeds | 93.13 ± 2.12 | 93.63 | 93.28 | 93.22 |
| CNN-GRU + attention | 3 seeds | 93.22 ± 0.64 | 93.52 | 93.29 | 93.30 |
| **Selected multi-scale CNN-BiGRU + attention** | 3 seeds | **94.50 ± 0.24** | 94.74 | 94.50 | 94.46 |

Precision, recall and F1 are macro-averaged. The ± values are sample standard deviations (percentage points) across seeds 42, 43 and 44.

Notes:

- The published 97.08% is on a different dataset (WISDM) with a random split, so it is **not directly comparable** to the UCI HAR numbers.
- An earlier run of the adapted GRU in `Gru's paper and cnn modeling.ipynb` recorded 90.84%. The table uses the latest run from `original-gru.ipynb`.
- The test split was inspected during several experiments, so the final numbers are not a fully independent confirmation. Model selection itself used validation folds only.

### F1 per activity (test set, %)

| Activity | Simple GRU | Initial CNN-GRU (3-seed mean) | Selected model (3-seed mean) |
|---|---|---|---|
| Walking | 91.77 | 98.12 | 97.23 |
| Upstairs | 89.77 | 97.96 | 96.25 |
| Downstairs | 95.00 | 97.27 | 95.90 |
| Sitting | 82.30 | 82.54 | 87.25 |
| Standing | 82.74 | 83.90 | 91.49 |
| Laying | 97.33 | 99.51 | 98.63 |

The selected model improves mainly **sitting and standing**. The remaining confusion is mostly sitting vs. standing and walking vs. stairs.

## Dataset

**Human Activity Recognition Using Smartphones** (UCI Machine Learning Repository):
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

| Property | Value |
|---|---|
| Participants | 30 volunteers |
| Device | Smartphone worn at the waist |
| Sensors | 3-axis accelerometer and 3-axis gyroscope, 50 Hz |
| Window | 128 readings (2.56 s), 50% overlap |
| Activities | Walking, Upstairs, Downstairs, Sitting, Standing, Laying |
| Official split | 21 subjects / 7,352 windows for development, 9 subjects / 2,947 windows for test |

Model input is the raw inertial signals, a tensor of shape **(N, 128, 9)** with channels: `body_acc` x,y,z, `body_gyro` x,y,z, `total_acc` x,y,z. The 561 engineered features are only used for exploratory analysis (PCA).

## Data processing and validation protocol

Implemented in `har_data_processing_clean_final.ipynb`.

1. Load the nine signal files, stack them into `(N, 128, 9)`, shift labels to 0-5, keep subject IDs.
2. Exploratory analysis: class distribution, windows per subject, example signals, static vs. dynamic activities, gravity direction, channel statistics and correlation, PCA of the 561 features.
3. Split the 21 development subjects into **5 folds with `StratifiedGroupKFold` (seed 42)**, grouped by subject. Every subject is in the validation part of exactly one fold, so no person appears on both sides of a split.
4. **Per-fold standardization**: mean and standard deviation per channel are fitted on that fold's training windows only and applied to its validation windows.
5. A separate scaler is fitted on all 7,352 development windows and applied unchanged to the official test split. It is used for the final models and by the GUI.
6. Everything is saved to `processed/`:

```
processed/
├── fold_1/ ... fold_5/        X_train, y_train, X_val, y_val, scaler_mean, scaler_std
├── X_train_full.npy  y_train_full.npy     # all 21 development subjects (scaled)
├── X_test.npy        y_test.npy           # official test split (scaled)
├── scaler_mean_full.npy  scaler_std_full.npy
└── groups_train.npy  groups_test.npy  fold_id.npy
```

Fold sizes: 5824/1528, 5965/1387, 5719/1633, 5930/1422, 5970/1382 (train/validation windows).

## Models

| Model | Architecture |
|---|---|
| Simple GRU | GRU(32, ReLU) + dropout 0.3 + softmax (4,326 parameters) |
| Adapted paper GRU | 2 x GRU(32, ReLU), dropout 0.3 after each, softmax. Input changed from 90 x 3 to 128 x 9 |
| Initial CNN-GRU | Conv1D(64, k5) + BN + MaxPool, Conv1D(96, k3) + BN, GRU(64), Dense(32), softmax |
| **Selected model** | Conv1D(64, k5) + BN + MaxPool, parallel Conv1D (k = 3, 5, 7; 32 filters each) + BN, BiGRU(64 per direction), attention + average + max pooling (384 features), Dense(32), softmax |

Training settings: Adam, batch size 64, 50 epochs, no early stopping. Learning rate 0.0025 for the GRU baselines and 0.001 for the selected model (L2 1e-4, clipnorm 1.0, dropout 0.25). The selected model was chosen **by mean validation accuracy** over 5 folds: 14 configurations were screened with seed 42, and the leading candidates and controls were confirmed with seeds 43 and 44.

## Repository structure

```
.
├── har_data_processing_clean_final.ipynb   # preprocessing, EDA, folds, scaling
├── Simple_Baseline.ipynb                   # single-layer GRU baseline
├── original-gru.ipynb                      # adaptation of the paper's 2-layer GRU
├── Gru's paper and cnn modeling.ipynb      # original GRU and initial CNN-GRU experiments
├── advanced-cnn-gru-search.ipynb           # architecture search, confirmation, final evaluation
├── deeplearning.ipynb                      # WISDM bonus experiment
├── gru model-experiments.ipynb, grumodel-1.ipynb   # additional GRU experiments
├── Results/
│   ├── simple_baseline/                    # baseline metrics, curves, confusion matrices, model
│   ├── advanced_cnn_gru_search/            # search leaderboards, per-seed results, final models
│   ├── gru_final.keras, cnn_gru_final_all_development.keras
│   └── *.csv, *.png                        # cross-validation summaries and confusion matrices
├── GUI/                                    # MotionAI web application
├── UCI HAR Dataset/                        # raw dataset
└── processed/                              # arrays generated by the preprocessing notebook
```

The raw dataset and `processed/` are large. If they are missing from your copy, download the dataset from the link above and run the preprocessing notebook to regenerate `processed/`.

## Reproducing the experiments

1. Place `UCI HAR Dataset/` at the repository root and run `har_data_processing_clean_final.ipynb`.
2. Run `Simple_Baseline.ipynb`, `original-gru.ipynb` and `Gru's paper and cnn modeling.ipynb` for the baselines.
3. Run `advanced-cnn-gru-search.ipynb` for the architecture search and the final three-seed evaluation (writes to `Results/advanced_cnn_gru_search/`, including `selection.json` and `final_test_metrics.csv`).
4. Optional: `deeplearning.ipynb` for the WISDM bonus experiment.

Some notebooks were executed on Kaggle and others locally, so update the data and output paths at the top of each notebook (for example `DATA_DIR`). Training uses TensorFlow/Keras.

## MotionAI web application

A Flask app that loads the saved `.keras` models and the full-development scaler, accepts a recording from a real phone, reproduces the nine-channel preprocessing and shows the predicted activity from every available model.

Requirements are in `GUI/requirements.txt` (TensorFlow 2.20, Keras 3.13, Flask, NumPy, pandas, SciPy). From the project root:

```bash
python -m venv .venv_gui
source .venv_gui/bin/activate
pip install -r GUI/requirements.txt
python GUI/app.py          # or: ./GUI/run.sh
```

Open http://127.0.0.1:5001. The app needs `Results/` (selected model from `selection.json`, plus optional baselines) and `processed/scaler_mean_full.npy` / `scaler_std_full.npy`.

Input is a CSV with a header `time_s,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z`: acceleration including gravity and gyroscope on a common clock, at least 5 seconds at 40 Hz or higher (50 Hz recommended), recorded for example with the phyphox app. Details and limitations are in `GUI/README.md`. Run the tests with:

```bash
python -m unittest discover -s GUI/tests
```

## Limitations

- Results come from one benchmark dataset recorded with a specific device at the waist. Accuracy on arbitrary phone recordings has **not** been measured.
- The GUI approximates the dataset's filtering for raw phone data. Different devices, orientations and sampling rates can change predictions. In our demo recordings, upstairs was misclassified as downstairs by all models.
- The official test split was inspected repeatedly during development.
- The original GRU has single-run results only. Three-seed runs exist for the CNN-based models.
- The WISDM bonus experiment uses a random split of overlapping windows and should be treated as preliminary.
- Not for medical or safety decisions.

## References

1. S. Mohsen, "Recognition of human activity using GRU deep learning algorithm," *Multimedia Tools and Applications*, 82, 47733-47749, 2023. https://doi.org/10.1007/s11042-023-15571-y
2. D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, "A Public Domain Dataset for Human Activity Recognition Using Smartphones," ESANN, 2013. UCI repository DOI: https://doi.org/10.24432/C54S4K

## Team

_Add team members and their contributions here._
