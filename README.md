<div align="center">

# 🛠️ Pump Sensor Failure Detector

### Real-time industrial pump monitoring from 52-channel sensor streams

### 🚀 **Check out the deployed model on [Streamlit App](https://pump-failure-detector.streamlit.app/)**

![Python](https://img.shields.io/badge/Python-3.12.16-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-EB4223?logo=xgboost&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.162.2-009688?logo=fastapi&logoColor=white)

*Built during a research internship at **[Veermata Jijabai Technological Institute](https://vjti.ac.in/vjti-aicte-idea-lab/)***

*Guided by **[Prof. Vikas Phalle](https://scholar.google.com/citations?user=bL1JfXIAAAAJ&hl=en)***

[Overview](#-overview) · [How It Works](#-how-it-works) · [Key Features](#-key-features) · [Project Structure](#-project-structure) · [Use Cases](#-use-cases)

</div>

---

## 📖 Overview

Industrial pump failures rarely announce themselves in advance — sensors drift, vibration patterns shift, and by the time an operator notices, the damage is done. Built during a summer research internship to close that operational gap, **Pump Sensor Failure Detector** ingests real-valued sensor telemetry and classifies each reading as `NORMAL`, `UNUSUAL`, `RECOVERING`, or `FAILURE` inside an interactive dashboard.

Raw data in `Sensors.csv` spans 52 motor, pump, and bearing channels across roughly 220,000 rows with severe class imbalance (fewer than 10 `BROKEN` rows). Rather than relying on a single classifier with inflated accuracy, the pipeline pairs a class-weighted **XGBoost** model and block-based temporal split with a z-score anomaly detector calibrated strictly on `NORMAL` training rows, then fuses both signals at inference time.

The inference pipeline runs as an embedded FastAPI service inside the Streamlit process, deployed to **Streamlit Community Cloud** for public access.

---

## 🧠 How It Works

### System Architecture

```mermaid
flowchart LR
    A[("Sensors\n(CSV file)")] --> B["app.py"]
    B --> C["model.joblib"]
    C --> D["backend.py\nFastAPI (embedded)"]
    D <--> E["frontend.py\nStreamlit UI"]
```

### Step-by-Step Pipeline

1. **Data preparation (`app.py`)**
* Loads `sensors.csv` with `index_col=0` so the row-index column does not leak into training as a spurious feature.
* Drops columns with more than 30% missing values and applies forward- and backward-fill to the remaining channels during **exploratory data analysis** and preprocessing.
* Parses timestamps, sorts rows chronologically, and maps machine status labels (`NORMAL`, `RECOVERING`, `BROKEN`) to `{0, 1, 2}` using `.map().astype(int)` to avoid object-dtype pitfalls in newer `pandas`.


2. **Temporal feature split**
* Groups chronological rows into 1,000-row blocks instead of using a random split, preventing adjacent-row leakage across train and test sets.
* Selects a split offset that retains all three classes in the test partition so **model evaluation** reflects real deployment conditions.


3. **Modelling & feature engineering (`app.py`)**
* Fits `StandardScaler` on training rows only, then trains `XGBClassifier` using `compute_sample_weight(class_weight='balanced')` to address extreme minority-class scarcity.
* Ranks all 52 sensors by fitted feature importance and searches `n = 2…50` to pick the top 9 features balancing test accuracy, weighted F1, and ROC-AUC:
`sensor_07`, `sensor_05`, `sensor_00`, `sensor_51`, `sensor_36`, `sensor_11`, `sensor_32`, `sensor_04`, `sensor_10`.


4. **Anomaly threshold calibration (`app.py`)**
* Computes each row's mean absolute z-score across the 9 selected sensors relative to `NORMAL` training statistics.
* Sets `anomaly_threshold` at the 99th percentile and `severe_threshold` at the 99.9th percentile of `NORMAL` training scores—without inspecting failure rows—to keep evaluation honest.


5. **Bundle serialization (`model.joblib`)**
* Saves a single self-contained artifact via `joblib.dump` containing:
* `model`: fitted `XGBClassifier` on the top-9 features
* `scaler`: `StandardScaler` fitted on the top-9 training rows
* `top_features`: ordered list of the 9 selected sensor names
* `baseline_mean/std`: `NORMAL` training statistics (`pd.Series`)
* `anomaly_threshold` & `severe_threshold`: 99th and 99.9th percentile cutoffs
* `fill_values`: training-set feature medians for missing-value imputation
* `labels`: `{0: "NORMAL", 1: "RECOVERING", 2: "BROKEN"}`
* `metrics`: test-set accuracy, weighted F1, and ROC-AUC
* `examples`: sample `NORMAL`, `RECOVERING`, and `BROKEN` readings


6. **Inference & UI serving (`backend.py` → `frontend.py`)**
* `backend.py` loads `model.joblib` once at startup and exposes two **REST API** endpoints:
* `GET /health` - returns feature names, thresholds, evaluation metrics, and example readings for service checks and **logging & monitoring**.
* `POST /detect` - accepts a batch of sensor rows in JSON, applies median fill → scaling → XGBoost → z-score anomaly scoring, and fuses predictions:
* `RECOVERING` if XGBoost predicts class `1`
* `FAILURE` if XGBoost predicts class `2` **or** `anomaly_score > severe_threshold`
* `UNUSUAL` if `anomaly_score > anomaly_threshold`
* `NORMAL` otherwise


* `frontend.py` queries `/health` on load and `/detect` on interaction without importing the model directly, keeping UI and inference decoupled.


---

## ⚡ Key Features

* **Dual-signal failure detection:** Fuses `XGBClassifier` status probabilities with z-score anomaly thresholds (`anomaly_threshold` and `severe_threshold`) to catch abnormal excursions that status labels alone might miss.
* **Leakage-resistant evaluation:** Uses 1,000-row temporal blocks and class-aware split selection so test accuracy, weighted F1, and ROC-AUC are not inflated by neighboring rows.
* **Self-contained `model.joblib` artifact:** Bundles the trained model, scaler, fill medians, anomaly thresholds, metrics, and example readings into one file for **reproducibility** across environments.
* **FastAPI inference service:** Exposes `GET /health` and `POST /detect` for batch scoring and health checks, keeping model serving isolated from the presentation layer.
* **Interactive Streamlit dashboard:** Provides a replay slider, per-reading status banner, anomaly gauge, class probability chart, timeline with shaded failure regions, and a detected-episode table.
* **Streamlit Community Cloud deployment:** The FastAPI backend runs as an embedded thread inside `frontend.py`, so the entire app deploys as a single Streamlit process with no separate server or container required.

---

## 📁 Project Structure

| File | Role |
| --- | --- |
| `sensors.csv` | Raw 52-channel industrial pump sensor dataset (~220,000 timestamped rows) used during offline training and evaluation |
| `app.py` | Offline training and calibration script: data cleaning, 1,000-row temporal split, balanced XGBoost training, top-9 feature selection, anomaly threshold tuning, and `model.joblib` export |
| `model.joblib` | Serialized inference bundle containing the top-9 XGBoost model, scaler, anomaly/severe thresholds, median fill values, evaluation metrics, and example readings |
| `backend.py` | **FastAPI** service loading `model.joblib` at startup and serving `GET /health` and `POST /detect` for batch inference and **logging & monitoring** |
| `frontend.py` | **Streamlit** dashboard calling the backend REST API to render the replay slider, status banner, anomaly gauge, probability chart, failure timeline, and episode table |
| `requirements.txt` | Pinned Python package versions (such as `pandas==3.1.1`, `xgboost==3.4.1`, `scikit-learn==1.9.1`) for deterministic builds |


---

## 🎯 Use Cases

* **Predictive maintenance & SCADA integration:** Connect external telemetry collectors or monitoring scripts to `POST /detect` and `GET /health` to flag `UNUSUAL` and `FAILURE` conditions early and track service health.
* **Multi-pump & multi-asset rollouts:** Run `app.py` on telemetry from other pumps or rotating equipment to produce a new `model.joblib` bundle, swapping the artifact without altering `backend.py` or `frontend.py`.
* **Scheduled batch scoring:** Send batches of CSV sensor rows to `POST /detect` from cron jobs or Azure workflows to generate periodic condition reports.
* **Model comparison & A/B testing:** Because the REST API separates inference from the Streamlit UI, a candidate `model.joblib` can run on a parallel container for side-by-side evaluation before promotion.
* **Automated CI/CD retraining:** Pair `app.py` with a **CI/CD** pipeline (such as GitHub Actions) that retrains on fresh sensor logs, checks evaluation metrics, and pushes an updated image to Azure Container Registry.

---

## 📄 License & Acknowledgements

Released under the **MIT License** (placeholder: add a `LICENSE` file and update the author name and year)[cite: 3].

Built with [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/), [XGBoost](https://xgboost.readthedocs.io/), [FastAPI](https://fastapi.tiangolo.com/), and [Streamlit](https://streamlit.io/).