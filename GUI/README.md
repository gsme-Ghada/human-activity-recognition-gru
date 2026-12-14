# MotionAI — local HAR application

A responsive Flask, HTML, CSS and vanilla JavaScript interface for **real user recordings**. It never trains a model, never chooses a test-set sample, and never invents predictions. All graphs on Analysis are generated from submitted measurements; the overview illustration is decorative. The dashboard uses evaluated UCI test accuracy or labeled saved test metrics when present.

## 1. Install inside the existing project

Extract the ZIP and place the `GUI` folder beside `Results` and `processed` (not inside Results):

```
human-activity-recognition-gru/
  GUI/
    app.py
    predictor.py
    sensor_processing.py
    templates/index.html
    static/style.css
    static/app.js
  Results/
    advanced_cnn_gru_search/  # extracted HAR_Final_Results also works
      selection.json
      final_<winner>_seed42.keras
      final_test_metrics.csv
      ...
    simple_baseline/baseline_seed42_final.keras
    har_gru_results/gru_final.keras
  processed/
    scaler_mean_full.npy
    scaler_std_full.npy
  .venv_gui/
```

The registry searches Results recursively for exactly three final models: Simple Baseline, Original Paper GRU and Improved CNN-GRU (`multiscale_bigru_attention_pool`, seed 42). Intermediate models stay on disk. It prefers matching selection metadata and falls back to the exact winner filename. If multiple result archives exist, keep the intended one in Results and archive the others outside it. It never loads fold checkpoints. Baseline and original GRU are optional; missing files appear disabled. The registry uses built-in Keras layers; `compile=False` avoids optimizer loading. Model files should be trusted exports from your own project.

From the project root, reuse the already working GUI environment:

```bash
./.venv_gui/bin/python GUI/app.py
```

Open http://127.0.0.1:5001. Stop with Ctrl+C. No installation or retraining is needed if the existing environment works. For a new environment only, use the pinned versions in requirements.txt.

## 2. Record your own movement

### CSV upload (works from the laptop, no HTTPS needed)

Use a phone application such as phyphox to capture acceleration **including gravity** and gyroscope simultaneously, ideally at 50 Hz or higher, for 10–20 seconds. A synchronized export must be arranged in the following header format (rename/reformat columns if the app exports different names):

```csv
time_s,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z
```

The timestamp is in seconds, strictly increasing, both sensors must use a common clock, and every row must contain both measurements. A standalone accelerometer-only file or gyroscope-only file is insufficient. The UI includes a downloadable header template and unit selectors. Do not concatenate unrelated sensor recordings. If your recorder exports the sensors in separate tables, align them using their shared timestamps before uploading. Raw data require at least 5 s, median rate ≥40 Hz, and no gap above 0.25 s; 50 Hz or higher is recommended. Keep the phone in a consistent waist-mounted orientation. Record one activity at a time for best interpretation.

Advanced input modes: `filtered` accepts nine **already filtered** UCI-compatible channels in this order, at 50 Hz, acceleration in g and gyroscope in rad/s:

```
body_acc_x,body_acc_y,body_acc_z,body_gyro_x,body_gyro_y,body_gyro_z,total_acc_x,total_acc_y,total_acc_z
```

`scaled` accepts the same named columns already standardized with the exact saved full-training scaler. Do not select scaled mode for raw values. The app never fits a scaler to user data.

### Comparison

The three final models run automatically for every upload. The first successful upload evaluates the exact weights on the local standardized `processed/X_test.npy` and `y_test.npy`, when available. Scores are cached in memory until the server restarts; if evaluation fails, saved seed-specific metrics are labeled as such, or shown as unavailable. An optional actual activity label is used only to compute the fraction of windows classified correctly, never as input to the network. Only use that option for single-activity recordings. No direct browser recording is provided.

## 3. Inference details and limitations

- Convert raw acceleration to g, rotation to rad/s; phyphox CSV should use rad/s.
- Approximate UCI HAR filtering using median filter and low-pass Butterworth, resample to 50 Hz, estimate gravity at 0.3 Hz, subtract from total acceleration. The original UCI inertial files were already filtered; this raw-phone pipeline is a new approximate adapter, not an exact reconstruction of the dataset acquisition process.
- Create 128-sample windows with 64-sample stride; standardize using the project full-training mean and std (std already contains epsilon). Run actual `.keras` inference for all available models.
- Display mean probability over windows, window-level predictions, signal plots and exportable timeline. Window overlap means counts are not exact activity durations.
- Different device axes, orientation, sampling rate and sensor conventions can change predictions. General real-phone accuracy has not been established; benchmark test metrics must not be represented as real-user accuracy. Confidence is not calibrated certainty. Six closed-set labels only; out-of-domain motion may be assigned an incorrect known class. Do not use for medical/safety decisions.

Sources: [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), [phyphox](https://phyphox.org/). Project integration follows the provided preprocessing, original GRU, baseline and advanced CNN-GRU notebooks.

## 4. Demo checklist

1. Open Model details, ensure selected model and full scaler are found; refresh after copying files.
2. Use a synchronized CSV from a real user. Only the three main models are included.
3. Analyze, inspect probabilities and sensor curves, then export the timeline.
4. Repeat with sitting/standing and walking. Record the actual activity separately to assess correctness. Never claim the benchmark accuracy for this demonstration without evaluation.

## 5. Development checks

Run `python -m unittest discover -s GUI/tests` from the project root with the environment active. Tests use synthetic sensor arrays and stub inference solely for software verification, not model performance. TensorFlow and your actual `.keras` exports are required for end-to-end inference.
