# ⚡ EV Intelligence System

A production-ready, end-to-end machine learning project that performs **five** ML tasks on the Washington State Electric Vehicle Population dataset and surfaces results in a Streamlit dashboard.

---

## 📁 Project Structure

```
ev_intelligence/
├── data/
│   └── ev_population.csv          # Raw dataset
├── models/                        # Trained model artefacts (auto-created)
│   ├── range_regressor.joblib
│   ├── ev_type_classifier.joblib
│   ├── cafv_classifier.joblib
│   ├── market_model.joblib
│   ├── recommendation_catalogue.parquet
│   └── metadata.json
├── src/
│   ├── preprocess.py              # Data cleaning & feature engineering
│   ├── train.py                   # Train all models
│   └── predict.py                 # Unified inference pipeline
├── app/
│   └── app.py                     # Streamlit dashboard
├── notebooks/                     # (Optional) Jupyter exploration
├── requirements.txt
└── README.md
```

---

## 🧠 ML Models

| # | Task | Algorithm | Target |
|---|------|-----------|--------|
| 1 | **Range Regression** | RandomForestRegressor | Electric Range (miles) |
| 2 | **EV Type Classification** | RandomForestClassifier | BEV / PHEV |
| 3 | **CAFV Eligibility Classification** | GradientBoostingClassifier | Eligible / Not Eligible |
| 4 | **Recommendation Engine** | Scoring catalogue (range + popularity) | Top 3 EVs |
| 5 | **Market Insight Model** | RandomForestRegressor | EV demand score by city × year |

---

## 🚀 Quick Start

### 1. Clone / set up the project

```bash
cd ev_intelligence
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Place the dataset

Ensure the file is at:
```
data/ev_population.csv
```

### 4. Train all models

```bash
python src/train.py
```

Expected output:
```
EV Intelligence System – Model Training
============================================================
Loading and preprocessing data …
Dataset ready: 279,780 rows × 22 cols

[1/4] Training Range Regressor …   MAE=12.xx  |  R²=0.xxxx
[2/4] Training EV-Type Classifier … Accuracy=0.xxxx
[3/4] Training CAFV Eligibility Classifier … Accuracy=0.xxxx
[4/4] Training Market Insight Model … MAE=x.xx  |  R²=0.xxxx
[5/5] Building Recommendation Catalogue …
============================================================
```

### 5. Run the dashboard

```bash
streamlit run app/app.py
```

Open your browser at **http://localhost:8501**

---

## 🎛️ Using the Dashboard

1. **Select your vehicle configuration** (make, year, EV type, city, range, etc.)
2. Click **"🔍 Analyze EV Insights"**
3. Results appear in order:

| Section | What you see |
|---------|-------------|
| 📊 Core Predictions | Predicted range (miles) + EV type with confidence |
| 🏛️ Government Eligibility | CAFV status with probability breakdown |
| 🤖 Recommendations | Top 3 EVs matching your profile |
| 📈 Market Insights | Demand score, tier, and growth vs. average |
| 📊 Visualisations | Fleet charts, year trends, manufacturer rankings |

---

## 📸 Dashboard Screenshots

### 🏠 Input Page
![Input Page](screenshots/1_input_page.png)

---

### 📊 Core Predictions
![Core Predictions](screenshots/2_core_predictions.png)

---

### 🏛️ CAFV Eligibility
![CAFV Eligibility](screenshots/3_cafv-eligibility.png)

---

### 🤖 EV Recommendations
![EV Recommendations](screenshots/4_ev_recommendations.png)

---

### 📈 Market Insights
![Market Insights](screenshots/5_market-insights.png)

---

### 📉 Analytics Dashboard
![Analytics Dashboard](screenshots/6_analytics_dashboard.png)

---

## 🔬 Quick CLI Test (without Streamlit)

```bash
python src/predict.py
```

---

## ⚙️ Configuration Notes

- All feature column lists are defined in `src/preprocess.py → get_feature_sets()`.
  Change features there and they propagate to both `train.py` and `predict.py`.
- Model hyperparameters are in `src/train.py` — each trainer function is self-contained.
- The recommendation engine is **catalogue-based** (no retraining needed) — it scores
  vehicles by range similarity and fleet popularity.

---

## 📦 Dependencies

| Library | Purpose |
|---------|---------|
| pandas / numpy | Data processing |
| scikit-learn | ML pipelines, models, metrics |
| joblib | Model serialisation |
| streamlit | Web dashboard |
| plotly | Interactive charts |

---

## 🛠️ Troubleshooting

| Error | Fix |
|-------|-----|
| `FileNotFoundError: range_regressor.joblib` | Run `python src/train.py` first |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Streamlit not found | `pip install streamlit` |
| Data file missing | Copy CSV to `data/ev_population.csv` |
