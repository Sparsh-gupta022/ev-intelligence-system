"""
train.py
--------
Trains ALL five ML models for the EV Intelligence System and saves them
as joblib artefacts into the models/ directory.

Run:
    python src/train.py
"""

import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, r2_score,
    accuracy_score, classification_report,
)

warnings.filterwarnings("ignore")

# ── Path configuration ─────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
DATA_PATH  = ROOT / "data" / "ev_population.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Add src/ to path so we can import preprocess
sys.path.insert(0, str(ROOT / "src"))
from preprocess import prepare, get_feature_sets, get_unique_values


# ── Sklearn pipeline builders ──────────────────────────────────────────────────

def _make_preprocessor(num_cols: list, cat_cols: list) -> ColumnTransformer:
    """Build a ColumnTransformer that scales numerics and ordinal-encodes cats."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ],
        remainder="drop",
    )


def _split_features(df: pd.DataFrame, feature_cols: list, target_col: str):
    sub = df[feature_cols + [target_col]].dropna(subset=[target_col])
    X = sub[feature_cols]
    y = sub[target_col]
    return train_test_split(X, y, test_size=0.15, random_state=42)


# ── 1. Regression – Predict Electric Range ────────────────────────────────────

def train_range_regressor(df: pd.DataFrame) -> dict:
    print("\n[1/4] Training Range Regressor …")
    feature_cols = get_feature_sets()["regression"]
    target       = "range"

    # Use only rows where range > 0 (PHEVs often have 0 logged for full BEV range)
    df_r = df[df[target] > 0].copy()

    num_cols = ["year", "vehicle_age", "is_bev"]
    cat_cols = ["make_grouped", "model_grouped", "city_grouped"]

    X_train, X_test, y_train, y_test = _split_features(df_r, feature_cols, target)

    pipe = Pipeline([
        ("pre", _make_preprocessor(num_cols, cat_cols)),
        ("model", RandomForestRegressor(
            n_estimators=200, max_depth=15,
            min_samples_leaf=5, n_jobs=-1, random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)
    print(f"   MAE={mae:.2f} miles  |  R²={r2:.4f}")

    path = MODELS_DIR / "range_regressor.joblib"
    joblib.dump(pipe, path)
    return {"model": "range_regressor", "mae": mae, "r2": r2, "path": str(path)}


# ── 2. Classification – Predict EV Type (BEV / PHEV) ─────────────────────────

def train_ev_type_classifier(df: pd.DataFrame) -> dict:
    print("\n[2/4] Training EV-Type Classifier …")
    feature_cols = get_feature_sets()["ev_type_clf"]
    target       = "ev_type"

    num_cols = ["year", "vehicle_age", "range"]
    cat_cols = ["make_grouped", "model_grouped", "cafv"]

    X_train, X_test, y_train, y_test = _split_features(df, feature_cols, target)

    pipe = Pipeline([
        ("pre", _make_preprocessor(num_cols, cat_cols)),
        ("model", RandomForestClassifier(
            n_estimators=200, max_depth=12,
            class_weight="balanced", n_jobs=-1, random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    print(f"   Accuracy={acc:.4f}")
    print(classification_report(y_test, preds, zero_division=0))

    path = MODELS_DIR / "ev_type_classifier.joblib"
    joblib.dump(pipe, path)
    return {"model": "ev_type_classifier", "accuracy": acc, "path": str(path)}


# ── 3. Classification – Predict CAFV Eligibility ──────────────────────────────

def train_cafv_classifier(df: pd.DataFrame) -> dict:
    print("\n[3/4] Training CAFV Eligibility Classifier …")
    feature_cols = get_feature_sets()["cafv_clf"]
    target       = "cafv"

    # Drop "Unknown" rows so model learns clear signal
    df_c = df[df[target] != "Unknown"].copy()

    num_cols = ["year", "vehicle_age", "range", "is_bev"]
    cat_cols = ["make_grouped", "model_grouped"]

    X_train, X_test, y_train, y_test = _split_features(df_c, feature_cols, target)

    pipe = Pipeline([
        ("pre", _make_preprocessor(num_cols, cat_cols)),
        ("model", GradientBoostingClassifier(
            n_estimators=150, max_depth=5,
            learning_rate=0.1, random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    print(f"   Accuracy={acc:.4f}")
    print(classification_report(y_test, preds, zero_division=0))

    path = MODELS_DIR / "cafv_classifier.joblib"
    joblib.dump(pipe, path)
    return {"model": "cafv_classifier", "accuracy": acc, "path": str(path)}


# ── 4. Market Insight – Predict Relative EV Demand Score ──────────────────────

def train_market_model(df: pd.DataFrame) -> dict:
    """
    Market insight is framed as a regression that predicts a city-level
    'EV demand score' (log-normalised count of EVs in the dataset for that
    city×year combination), which is a practical proxy for adoption / growth.
    """
    print("\n[4/4] Training Market Insight Model …")

    # Build demand score target: log(count of EVs per city × year bucket)
    demand = (
        df.groupby(["city_grouped", "year_bucket"])
          .size()
          .reset_index(name="ev_count")
    )
    demand["demand_score"] = np.log1p(demand["ev_count"])

    df_m = df.merge(demand, on=["city_grouped", "year_bucket"], how="left")
    df_m["demand_score"] = df_m["demand_score"].fillna(0)

    feature_cols = get_feature_sets()["market"]
    target       = "demand_score"

    num_cols = ["year", "vehicle_age", "is_bev", "is_eligible"]
    cat_cols = ["make_grouped", "city_grouped", "year_bucket"]

    X_train, X_test, y_train, y_test = _split_features(df_m, feature_cols, target)

    pipe = Pipeline([
        ("pre", _make_preprocessor(num_cols, cat_cols)),
        ("model", RandomForestRegressor(
            n_estimators=150, max_depth=12,
            min_samples_leaf=3, n_jobs=-1, random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)
    print(f"   MAE={mae:.4f}  |  R²={r2:.4f}")

    path = MODELS_DIR / "market_model.joblib"
    joblib.dump(pipe, path)
    return {"model": "market_model", "mae": mae, "r2": r2, "path": str(path)}


# ── 5. Recommendation Catalogue (no training, pure lookup + scoring) ───────────

def build_recommendation_catalogue(df: pd.DataFrame) -> None:
    """
    Pre-compute a compact catalogue of unique Make×Model×Year combinations
    with their median range and EV type.  Saved as a parquet for fast lookup.
    """
    print("\n[5/5] Building Recommendation Catalogue …")

    catalogue = (
        df.groupby(["make", "model", "year", "ev_type"])
          .agg(
              median_range=("range", "median"),
              count=("range", "count"),
          )
          .reset_index()
          .sort_values("count", ascending=False)
    )
    path = MODELS_DIR / "recommendation_catalogue.csv"
    catalogue.to_csv(path, index=False)
    print(f"   Catalogue rows: {len(catalogue)}  →  {path}")


# ── Save metadata (unique values for UI dropdowns) ────────────────────────────

def save_metadata(df: pd.DataFrame) -> None:
    meta  = get_unique_values(df)
    # Also save top_makes / top_models / top_cities used during inference
    meta["known_makes"]  = df["make_grouped"].unique().tolist()
    meta["known_models"] = df["model_grouped"].unique().tolist()
    meta["known_cities"] = df["city_grouped"].unique().tolist()
    path = MODELS_DIR / "metadata.json"
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n   Metadata saved →  {path}")


# ── Main entry point ──────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("EV Intelligence System – Model Training")
    print("=" * 60)

    print("\nLoading and preprocessing data …")
    df = prepare(DATA_PATH)
    print(f"Dataset ready: {df.shape[0]:,} rows × {df.shape[1]} cols")

    results = []
    results.append(train_range_regressor(df))
    results.append(train_ev_type_classifier(df))
    results.append(train_cafv_classifier(df))
    results.append(train_market_model(df))
    build_recommendation_catalogue(df)
    save_metadata(df)

    print("\n" + "=" * 60)
    print("Training complete. Summary:")
    for r in results:
        metrics = {k: v for k, v in r.items() if k not in ("model", "path")}
        print(f"  {r['model']:30s}  {metrics}")
    print("=" * 60)


if __name__ == "__main__":
    main()
