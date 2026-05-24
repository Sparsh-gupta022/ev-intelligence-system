"""
predict.py
----------
Single inference pipeline for the EV Intelligence System.
Loads all trained models once and exposes `predict_all()` — the only
function the Streamlit app needs to call.
"""

import sys
import json
import warnings
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

ROOT       = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"
sys.path.insert(0, str(ROOT / "src"))

from preprocess import build_single_input, get_feature_sets, _year_bucket


# ── Model loader (cached – load once per process) ─────────────────────────────

@lru_cache(maxsize=1)
def _load_models() -> dict:
    """Load all serialised model artefacts into memory."""
    required = [
        "range_regressor.joblib",
        "ev_type_classifier.joblib",
        "cafv_classifier.joblib",
        "market_model.joblib",
        "recommendation_catalogue.csv",
        "metadata.json",
    ]
    for fname in required:
        path = MODELS_DIR / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}\n"
                "Run  python src/train.py  first."
            )

    with open(MODELS_DIR / "metadata.json") as f:
        meta = json.load(f)

    return {
        "range_reg":   joblib.load(MODELS_DIR / "range_regressor.joblib"),
        "ev_type_clf": joblib.load(MODELS_DIR / "ev_type_classifier.joblib"),
        "cafv_clf":    joblib.load(MODELS_DIR / "cafv_classifier.joblib"),
        "market":      joblib.load(MODELS_DIR / "market_model.joblib"),
        "catalogue":   pd.read_csv(MODELS_DIR / "recommendation_catalogue.csv"),
        "meta":        meta,
    }


# ── Core prediction helpers ────────────────────────────────────────────────────

def _predict_range(models: dict, row: pd.DataFrame) -> float:
    """Predict electric range in miles."""
    feature_cols = get_feature_sets()["regression"]
    X = row[feature_cols]
    pred = models["range_reg"].predict(X)[0]
    return round(float(max(pred, 0)), 1)


def _predict_ev_type(models: dict, row: pd.DataFrame) -> dict:
    """Predict BEV vs PHEV with probability."""
    feature_cols = get_feature_sets()["ev_type_clf"]
    X = row[feature_cols]
    label      = models["ev_type_clf"].predict(X)[0]
    prob_arr   = models["ev_type_clf"].predict_proba(X)[0]
    classes    = models["ev_type_clf"].classes_
    prob_dict  = {c: round(float(p) * 100, 1) for c, p in zip(classes, prob_arr)}
    confidence = round(float(max(prob_arr)) * 100, 1)
    return {"label": label, "confidence": confidence, "probabilities": prob_dict}


def _predict_cafv(models: dict, row: pd.DataFrame) -> dict:
    """Predict CAFV eligibility with probability."""
    feature_cols = get_feature_sets()["cafv_clf"]
    X = row[feature_cols]
    label      = models["cafv_clf"].predict(X)[0]
    prob_arr   = models["cafv_clf"].predict_proba(X)[0]
    classes    = models["cafv_clf"].classes_
    prob_dict  = {c: round(float(p) * 100, 1) for c, p in zip(classes, prob_arr)}
    confidence = round(float(max(prob_arr)) * 100, 1)
    return {"label": label, "confidence": confidence, "probabilities": prob_dict}


def _predict_market(models: dict, row: pd.DataFrame) -> dict:
    """Predict EV demand score and derive a human-readable growth level."""
    feature_cols = get_feature_sets()["market"]
    X = row[feature_cols]
    score = float(models["market"].predict(X)[0])
    score = max(0.0, score)

    # Convert log-scale score to demand tier
    if score >= 7.0:
        tier = "Very High"
    elif score >= 5.5:
        tier = "High"
    elif score >= 4.0:
        tier = "Moderate"
    elif score >= 2.5:
        tier = "Low"
    else:
        tier = "Very Low"

    # Approximate % growth vs. baseline (score of 3.0 = baseline)
    baseline       = 3.0
    growth_pct     = round((score - baseline) / max(baseline, 0.01) * 100, 1)

    return {
        "demand_score":  round(score, 3),
        "demand_tier":   tier,
        "growth_vs_avg": growth_pct,
    }


def _get_recommendations(
    models: dict,
    ev_type: str,
    electric_range: float,
    city: str,
    top_n: int = 3,
) -> list[dict]:
    """
    Rule-based + scoring recommendation from the pre-computed catalogue.
    Score = range_similarity + popularity_weight.
    """
    cat = models["catalogue"].copy()

    # Filter by EV type if user specified one
    if ev_type in ("BEV", "PHEV"):
        cat = cat[cat["ev_type"] == ev_type]
        if cat.empty:
            cat = models["catalogue"].copy()

    # Prefer vehicles with known range > 0
    cat = cat[cat["median_range"] > 0].copy()

    if cat.empty:
        return []

    # Range similarity score (inverse normalised absolute difference)
    max_range = cat["median_range"].max()
    cat["range_sim"]   = 1 - abs(cat["median_range"] - electric_range) / max(max_range, 1)

    # Popularity score (log-normalised count)
    cat["pop_score"]   = np.log1p(cat["count"]) / np.log1p(cat["count"].max())

    # Combined score
    cat["final_score"] = 0.6 * cat["range_sim"] + 0.4 * cat["pop_score"]

    top = cat.nlargest(top_n, "final_score")

    results = []
    for _, row in top.iterrows():
        results.append({
            "make":          str(row["make"]),
            "model":         str(row["model"]),
            "year":          int(row["year"]),
            "ev_type":       str(row["ev_type"]),
            "median_range":  round(float(row["median_range"]), 0),
            "score":         round(float(row["final_score"]), 3),
        })
    return results


# ── Public API: single entry point ────────────────────────────────────────────

def predict_all(
    make: str,
    model: str,
    year: int,
    city: str,
    ev_type: str,
    cafv: str,
    electric_range: float,
) -> dict:
    """
    Run all four models + recommendation engine for one user input.

    Parameters
    ----------
    make            : Vehicle manufacturer (e.g. "TESLA")
    model           : Vehicle model (e.g. "MODEL 3")
    year            : Model year (e.g. 2023)
    city            : City of registration (e.g. "Seattle")
    ev_type         : "BEV" or "PHEV"
    cafv            : "Eligible", "Not Eligible", or "Unknown"
    electric_range  : Known or estimated electric range in miles

    Returns
    -------
    dict with keys: range, ev_type, cafv, recommendations, market
    """
    models = _load_models()
    meta   = models["meta"]

    # Build normalised single-row input DataFrame
    row = build_single_input(
        make=make,
        model=model,
        year=year,
        city=city,
        ev_type=ev_type,
        cafv=cafv,
        electric_range=electric_range,
        known_makes=meta["known_makes"],
        known_models=meta["known_models"],
        known_cities=meta["known_cities"],
    )

    return {
        "range":           _predict_range(models, row),
        "ev_type":         _predict_ev_type(models, row),
        "cafv":            _predict_cafv(models, row),
        "recommendations": _get_recommendations(
            models, ev_type, electric_range, city, top_n=3
        ),
        "market":          _predict_market(models, row),
    }


def get_ui_options() -> dict:
    """Return dropdown options for the Streamlit UI."""
    models = _load_models()
    meta   = models["meta"]
    return {
        "makes":   meta["make"],
        "cities":  meta["city"],
        "states":  meta["state"],
        "year_min": meta["year_min"],
        "year_max": meta["year_max"],
    }


# ── CLI quick-test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pprint
    result = predict_all(
        make="TESLA",
        model="MODEL 3",
        year=2023,
        city="Seattle",
        ev_type="BEV",
        cafv="Eligible",
        electric_range=350,
    )
    pprint.pprint(result)
