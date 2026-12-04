# PulseMachine — Machine Failure Predictor ||  https://pulsemachine.onrender.com

PulseMachine is an end-to-end predictive maintenance machine learning project and FastAPI service that predicts binary industrial **machine failure** from real-time sensor telemetry. Built on the **AI4I 2020 Predictive Maintenance Dataset** (10,000 samples), it covers exploratory data analysis, class-imbalance handling, ensemble modeling, probability threshold optimization, model serialization, a web UI, and Docker deployment.

---

## Project Overview & Task

In industrial predictive maintenance, machine failures are rare (**3.39%** of observations) but costly:
- **False Negatives (FN)** mean missed failures, risking unplanned downtime and safety incidents.
- **False Positives (FP)** trigger unnecessary maintenance inspections.

The goal of this project is to build a calibrated binary classification pipeline (`MachineFailure`: `0` = Normal, `1` = Failure) that **maximizes failure recall while keeping precision high** to avoid excessive false alarms, and to serve predictions through a production-ready **FastAPI** backend and web interface.

---

## What Was Done

1. **Exploratory Data Analysis & Data Cleaning (`EDA/01_base_eda.ipynb`)**
   - Inspected `Data/ai4i2020.csv` (10,000 rows, 14 columns) and verified zero missing values and zero duplicate rows.
   - Dropped `UDI` and individual failure-mode indicator columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) to focus on overall `MachineFailure` prediction, exporting the 8-column dataset to `Data/cleaned_data.csv`.
   - Analyzed feature distributions, skewness, and correlations (`Torque [Nm]` showed the strongest positive linear correlation with `MachineFailure` at `0.191`, followed by `Tool wear [min]` at `0.105` and `Air temperature [K]` at `0.083`).

2. **Baseline Modeling (`EDA/02_baslinemodel.ipynb`)**
   - Built a preprocessing pipeline dropping `Product ID`, applying `StandardScaler` to the 5 numerical sensor features, and `OneHotEncoder(sparse_output=False, handle_unknown='ignore')` to `Type` (`L`, `M`, `H`).
   - Evaluated baseline **Logistic Regression** and **Decision Tree** models on a stratified 80/20 split, demonstrating that high accuracy (`96.75%`) on imbalanced data masks poor failure recall (`10.29%` for Logistic Regression).

3. **Class-Imbalance Handling, Ensembles & Tuning (`EDA/03_correct.ipynb`)**
   - Used leakage-free `StratifiedKFold` (5 folds, `random_state=42`) pipelines on the 8,000-sample training set, keeping the 2,000-sample test set strictly held out.
   - Compared `class_weight` sweeps, `RandomUnderSampler`, `RandomOverSampler`, `SMOTE`, and `SMOTENC`; selected `class_weight={0: 1, 1: 5}` for the strongest precision–recall balance.
   - Benchmarked **Decision Tree**, **Bagging**, **Random Forest**, **AdaBoost**, **Gradient Boosting**, and **XGBoost** using ROC-AUC, Precision-Recall (Average Precision), and threshold sweeps (`0.2`–`0.7`).
   - Tuned the top candidate (**BaggingClassifier** with `DecisionTreeClassifier`) via `RandomizedSearchCV` (60 candidates × 5 folds = 300 fits, optimizing `average_precision`).
   - Tuned the classification threshold using out-of-fold probabilities and selected **`threshold = 0.40`** for deployment.
   - Serialized the full scikit-learn preprocessing + model pipeline, threshold, and feature schema to `models/machine_failure_model.joblib`.

4. **API, Web UI & Containerization (`Api/`, `schema/`, `Docker/`)**
   - Built a **FastAPI** application (`Api/main.py`) with **Pydantic** input validation (`schema/input.py`), `/health` and `/predict` endpoints, and a built-in interactive web UI (`Api/static/index.html`).
   - Containerized the service with `Docker/Dockerfile` (`python:3.11-slim`).

---

## Dataset & Input Features

The cleaned dataset (`Data/cleaned_data.csv`) contains **10,000** records (**9,661** normal / `96.61%`, **339** failures / `3.39%`). The deployed model uses **6 input features**:

| Feature | Type | Range / Values | Description |
| :--- | :--- | :--- | :--- |
| `Type` | Categorical | `L`, `M`, `H` | Product quality variant (Low, Medium, High) |
| `Air temperature [K]` | Float | `295.3 – 304.5 K` (API: `290 < x < 400`) | Ambient air temperature in Kelvin |
| `Process temperature [K]` | Float | `305.7 – 313.8 K` (API: `300 < x < 400`) | Process temperature in Kelvin |
| `Rotational speed [rpm]` | Integer (API: `float`) | `1168 – 2886 rpm` (API: `1160 < x < 2900`) | Rotational speed of the machine |
| `Torque [Nm]` | Float | `3.8 – 76.6 Nm` (API: `2 < x < 80`) | Torque applied in Newton-meters |
| `Tool wear [min]` | Integer (API: `float`) | `0 – 253 min` (API: `0 <= x < 270`) | Cumulative tool wear in minutes |

---

## Results

### 1. Baseline Models (80/20 Held-Out Test Set, 2,000 Samples)

| Model | Accuracy | Precision (Class 1) | Recall (Class 1) | Confusion Matrix (`[TP, FN] / [FP, TN]`) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.9675` | `0.6364` | `0.1029` | `[[7, 61], [4, 1928]]` |
| **Decision Tree (`gini`)** | `0.9765` | `0.6479` | `0.6765` | `[[46, 22], [25, 1907]]` |

### 2. Imbalance-Handling Comparison (5-Fold CV on Training Set, Decision Tree)

| Strategy | Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: |
| **`class_weight={0: 1, 1: 5}`** | `0.9790` | `0.6973` | `0.6716` |
| **RandomOverSampler** | `0.9778` | `0.7048` | `0.5904` |
| **SMOTE** | `0.9619` | `0.4608` | `0.7380` |
| **SMOTENC** | `0.9471` | `0.3571` | `0.7011` |
| **RandomUnderSampler** | `0.8864` | `0.2136` | `0.8782` |

### 3. Model Comparison (5-Fold CV on Training Set, Default Threshold `0.50`)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree (`class_weight=1:5`)** | `0.9791` | `0.6998` | `0.6718` | `0.6842` |
| **XGBoost** | `0.9821` | `0.8034` | `0.6349` | `0.7065` |
| **Bagging (`n_estimators=50`, DT `1:5`)** | `0.9840` | `0.8845` | `0.6127` | `0.7213` |
| **Gradient Boosting** | `0.9834` | `0.8725` | `0.6017` | `0.7090` |
| **Random Forest (`n_estimators=50`)** | `0.9788` | `0.8675` | `0.4430` | `0.5832` |

### 4. Hyperparameter Tuning & Final Test Set Evaluation

`RandomizedSearchCV` (`average_precision` scoring, 5-fold CV) achieved a best CV Average Precision of **`0.8258`** with:
- `BaggingClassifier(n_estimators=200, max_samples=0.5, max_features=1.0, bootstrap=False)`
- Base estimator: `DecisionTreeClassifier(class_weight={0: 1, 1: 5}, criterion='entropy', max_depth=20, min_samples_leaf=2, min_samples_split=5)`

Evaluating the final tuned pipeline on the **2,000-sample held-out test set** (`1,932` normal, `68` failures):

| Threshold | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) | Confusion Matrix (`[TP, FN] / [FP, TN]`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` (Default) | `0.9870` | `0.85` | `0.75` | `0.80` | `[[51, 17], [9, 1923]]` |
| **`0.40` (Deployed)** | **`0.9870`** | **`0.83`** | **`0.78`** | **`0.80`** | **`[[53, 15], [11, 1921]]`** |

At the deployed **`0.40`** threshold, the model catches **53 of 68** actual machine failures (**78% recall**) while keeping false alarms to **11 out of 1,932** healthy machines (**0.57% false positive rate**).

---

## Project Structure

```text
PulseMachine/
├── Api/
│   ├── main.py                  # FastAPI app, model loading, /health & /predict endpoints
│   ├── model_check.py           # Quick script to verify serialized model keys & structure
│   └── static/
│       └── index.html           # Interactive web UI ("PulseMachine Failure Check")
├── Data/
│   ├── ai4i2020.csv             # Raw AI4I 2020 dataset (10,000 rows, 14 columns)
│   └── cleaned_data.csv         # Cleaned dataset (10,000 rows, 8 columns)
├── Docker/
│   └── Dockerfile               # Container definition (python:3.11-slim + Uvicorn)
├── EDA/
│   ├── 01_base_eda.ipynb        # EDA, data cleaning, correlation & distribution analysis
│   ├── 02_baslinemodel.ipynb    # Baseline Logistic Regression & Decision Tree models
│   └── 03_correct.ipynb         # Imbalance experiments, CV, ROC-AUC, tuning & export
├── Requirements/
│   └── requirements.txt         # Pinned Python dependencies
├── models/
│   └── machine_failure_model.joblib  # Serialized pipeline, threshold (0.4), & feature schema
├── schema/
│   └── input.py                 # Pydantic request schema & column mapping
└── Readme.md
```

---

## Getting Started

### Option 1: Run Locally from GitHub

1. **Clone the repository**
   ```bash
   git clone https://github.com/VivekXplore/PulseMachine.git
   cd PulseMachine
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS / Linux
   # venv\Scripts\activate         # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r Requirements/requirements.txt
   ```

4. **Start the FastAPI server**
   ```bash
   uvicorn Api.main:app --host 0.0.0.0 --port 8000 --reload
   ```

5. **Access the application**
   - **Web UI**: `http://localhost:8000`
   - **Interactive API Docs (Swagger)**: `http://localhost:8000/docs`
   - **Health Check**: `http://localhost:8000/health`

---

### Option 2: Run with Docker

> **Note:** Run `docker build` from the **repository root** so `Docker/Dockerfile` can access `Requirements/requirements.txt`, `Api/`, `models/`, and `schema/`.

1. **Build the Docker image**
   ```bash
   git clone https://github.com/VivekXplore/PulseMachine.git
   cd PulseMachine
   docker build -f Docker/Dockerfile -t pulsemachine .
   ```

2. **Run the container**
   ```bash
   docker run -d -p 8000:8000 --name pulsemachine-api pulsemachine
   ```

3. **Access the application**
   - Open `http://localhost:8000` in your browser for the Web UI, or `http://localhost:8000/docs` for Swagger UI.

---

## API Usage

### Health Check (`GET /health`)
```bash
curl http://localhost:8000/health
```
```json
{
  "status": "ok",
  "model_loaded": true,
  "threshold": 0.4
}
```

### Predict Machine Failure (`POST /predict`)
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "type": "L",
    "air_temperature_k": 298.5,
    "process_temperature_k": 308.9,
    "rotational_speed_rpm": 1410,
    "torque_nm": 62.4,
    "tool_wear_min": 210
  }'
```
Example response:
```json
{
  "machine_failure": true,
  "failure_probability": 0.715,
  "threshold": 0.4
}
```
