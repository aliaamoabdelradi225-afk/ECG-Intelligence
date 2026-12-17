# ECG Intelligence — integrated interactive app

This is a Python/Streamlit application connected to the preprocessing, feature extraction,
model definitions, evaluation and explainability approach in `ecg_heartbeat_classification_xai.ipynb`.

## Included classifiers (the eight classic algorithms)
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. MLP (sklearn)
5. KNN
6. SVM (RBF)
7. Naive Bayes
8. XGBoost

K-means and the optional Keras deep-learning bonus models are not included in this eight-item
classifier selector, matching the requested eight classic algorithms.

## Dataset required
Place these two files in the `data/` folder:
- `mitbih_train.csv`
- `mitbih_test.csv`

Each file must have 188 columns: 187 samples followed by the class label (0–4).
The files are from the MIT-BIH ECG Heartbeat Categorization dataset used by the notebook.
Do not put a label column in a user's inference CSV; inference expects 187 signal values.

Folder layout:
```
ECG_Intelligence_App/
  app.py
  requirements.txt
  README.md
  data/
    mitbih_train.csv
    mitbih_test.csv
```

## Run on Windows
1. Install Python 3.10 or 3.11.
2. Open Command Prompt in this folder.
3. Create and activate an environment:
   `python -m venv .venv`
   `.venv\Scripts\activate`
4. Install packages:
   `pip install -r requirements.txt`
5. Put the two MIT-BIH CSV files in `data/`.
6. Start the app:
   `streamlit run app.py`

## Inputs
### Digital ECG CSV
- One heartbeat: a single row with exactly 187 numeric values.
- Multiple heartbeats: each row has 187 numeric values; choose the row index.
- Values should follow the same representation as the MIT-BIH dataset (zero-padded beat samples, usually normalized).

### ECG image
The digitizer is an approximate image-to-signal step. It is designed for a clear, dark trace on a light background.
For this dataset, select exactly ONE heartbeat and crop away axes, text and neighboring beats. Adjust the crop and threshold, extract the waveform, and inspect the plotted 187-point signal before prediction.
Image digitization cannot guarantee recovery of the original measured electrical signal. The image route is therefore experimental and may be less reliable than uploading the original digital signal.

## What the app calculates
- Per-beat cleaning (baseline removal, 40 Hz low-pass Butterworth, Savitzky–Golay smoothing, min-max normalization)
- db4 wavelet, FFT-band energy and statistical features
- Variance filtering, StandardScaler and 99%-variance PCA fit on training split only
- Training-only class balancing when `imbalanced-learn` is available
- Validation metrics and official test metrics: accuracy, macro precision, macro recall, macro F1, confusion matrix and classification report
- Per-case feature comparison against normal training beats and occlusion importance
- Case-specific PDF report

## Important implementation notes
- The selected classifier is trained when you click **Train selected model**. Changing the parameters requires training again.
- The official test set is evaluated for reporting; do not repeatedly tune parameters against it. Prefer validation metrics for model selection.
- SVM uses `probability=True` here so that probability scores and occlusion-based explanations can be displayed. The notebook's original `SVC` did not enable probability estimates; this is a deliberate UI integration change.
- The notebook's class balancing is reproduced on the training portion only. If `imbalanced-learn` is unavailable, the app proceeds without SMOTE/undersampling.
- Image digitization maps pixel height to normalized amplitude; it does not restore physical voltage or calibration unless chart calibration is added separately.
- The software is an academic prototype and must not be used for medical diagnosis or treatment.
