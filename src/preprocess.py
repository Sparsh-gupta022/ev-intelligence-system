"""
preprocess.py
-------------
Data loading, cleaning, and feature engineering for the EV Intelligence System.
All transformations are deterministic and reusable across train/inference.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── Column name constants ─────────────────────────────────────────────────────
RAW_COLS = {
    "county":       "County",
    "city":         "City",
    "state":        "State",
    "postal":       "Postal Code",
    "year":         "Model Year",
    "make":         "Make",
    "model":        "Model",
    "ev_type":      "Electric Vehicle Type",
    "cafv":         "Clean Alternative Fuel Vehicle (CAFV) Eligibility",
    "range":        "Electric Range",
    "utility":      "Electric Utility",
}

# ── Label maps ────────────────────────────────────────────────────────────────
EV_TYPE_MAP = {
    "Battery Electric Vehicle (BEV)":          "BEV",
    "Plug-in Hybrid Electric Vehicle (PHEV)": "PHEV",
}

CAFV_MAP = {
    "Clean Alternative Fuel Vehicle Eligible":                            "Eligible",
    "Not eligible due to low battery range":                              "Not Eligible",
    "Eligibility unknown as battery range has not been researched":       "Unknown",
}

DATA_PATH = Path(__file__).parent.parent / "data" / "ev_population.csv"


# ── Public API ─────────────────────────────────────────────────────────────────

def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load raw CSV and return a DataFrame."""
    df = pd.read_csv(path, low_memory=False)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename columns, drop irrelevant columns, clean missing values,
    and normalise label strings.
    """
    # Rename to short keys
    rename_map = {v: k for k, v in RAW_COLS.items()}
    df = df.rename(columns=rename_map)

    # Keep only columns we care about
    keep = list(RAW_COLS.keys())
    df = df[[c for c in keep if c in df.columns]].copy()

    # Normalise target labels
    df["ev_type"] = df["ev_type"].map(EV_TYPE_MAP).fillna("BEV")
    df["cafv"]    = df["cafv"].map(CAFV_MAP).fillna("Unknown")

    # Fill numeric nulls with median
    df["range"] = pd.to_numeric(df["range"], errors="coerce")
    median_range = df.loc[df["range"] > 0, "range"].median()
    df["range"] = df["range"].fillna(median_range)

    # Fill categorical nulls with mode / placeholder
    for col in ["county", "city", "utility"]:
        df[col] = df[col].fillna("Unknown")

    df["state"]  = df["state"].fillna("WA")
    df["postal"] = df["postal"].fillna(0).astype(int)

    # Strip extra whitespace in strings
    str_cols = df.select_dtypes("object").columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())

    return df


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features used by the ML models."""
    df = df.copy()

    # Vehicle age (relative to max year in dataset)
    max_year = int(df["year"].max())
    df["vehicle_age"] = max_year - df["year"]

    # Binary flags
    df["is_bev"]      = (df["ev_type"] == "BEV").astype(int)
    df["is_eligible"] = (df["cafv"] == "Eligible").astype(int)

    # Top-N encoding for high-cardinality categoricals
    df["make_grouped"]  = _top_n_encode(df["make"],  n=15)
    df["model_grouped"] = _top_n_encode(df["model"], n=30)
    df["city_grouped"]  = _top_n_encode(df["city"],  n=20)

    # Year buckets for market-insight model
    df["year_bucket"] = pd.cut(
        df["year"],
        bins=[1998, 2014, 2018, 2021, 2024, 2030],
        labels=["pre-2015", "2015-18", "2019-21", "2022-24", "2025+"],
    ).astype(str)

    # Range bucket (useful for recommendations)
    df["range_bucket"] = pd.cut(
        df["range"],
        bins=[-1, 0, 50, 150, 250, 400],
        labels=["zero", "short", "medium", "long", "ultra"],
    ).astype(str)

    return df


def get_feature_sets() -> dict:
    """
    Return the feature column lists for every model.
    Centralised here so train.py and predict.py always agree.
    """
    return {
        "regression": [          # → predict Electric Range
            "year", "vehicle_age", "is_bev",
            "make_grouped", "model_grouped", "city_grouped",
        ],
        "ev_type_clf": [         # → predict BEV / PHEV
            "year", "vehicle_age", "range",
            "make_grouped", "model_grouped",
            "cafv",
        ],
        "cafv_clf": [            # → predict CAFV eligibility
            "year", "vehicle_age", "range",
            "is_bev", "make_grouped", "model_grouped",
        ],
        "market": [              # → predict demand / growth score
            "year", "vehicle_age", "is_bev", "is_eligible",
            "make_grouped", "city_grouped", "year_bucket",
        ],
    }


def prepare(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Full pipeline: load → clean → engineer features."""
    df = load_raw(path)
    df = clean(df)
    df = feature_engineer(df)
    return df


# ── Helpers ────────────────────────────────────────────────────────────────────

def _top_n_encode(series: pd.Series, n: int = 15) -> pd.Series:
    """Replace values outside the top-N most frequent with 'Other'."""
    top = series.value_counts().nlargest(n).index
    return series.where(series.isin(top), other="Other")


def get_unique_values(df: pd.DataFrame) -> dict:
    """Return unique sorted values for UI dropdowns."""
    return {
        "make":    sorted(df["make"].dropna().unique().tolist()),
        "model":   sorted(df["model"].dropna().unique().tolist()),
        "city":    sorted(df["city"].dropna().unique().tolist()),
        "county":  sorted(df["county"].dropna().unique().tolist()),
        "state":   sorted(df["state"].dropna().unique().tolist()),
        "utility": sorted(df["utility"].dropna().unique().tolist()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
    }


def build_single_input(
    make: str,
    model: str,
    year: int,
    city: str,
    ev_type: str,
    cafv: str,
    electric_range: float,
    known_makes: list,
    known_models: list,
    known_cities: list,
) -> pd.DataFrame:
    """
    Convert one row of user input into a preprocessed DataFrame
    ready for inference (mirrors feature_engineer logic for a single row).
    """
    max_year = 2027

    make_g  = make  if make  in known_makes  else "Other"
    model_g = model if model in known_models else "Other"
    city_g  = city  if city  in known_cities else "Other"

    record = {
        "year":          year,
        "vehicle_age":   max_year - year,
        "range":         electric_range,
        "is_bev":        1 if ev_type == "BEV" else 0,
        "cafv":          cafv,
        "make_grouped":  make_g,
        "model_grouped": model_g,
        "city_grouped":  city_g,
        "year_bucket":   _year_bucket(year),
        "is_eligible":   1 if cafv == "Eligible" else 0,
    }
    return pd.DataFrame([record])


def _year_bucket(year: int) -> str:
    if year <= 2014:
        return "pre-2015"
    elif year <= 2018:
        return "2015-18"
    elif year <= 2021:
        return "2019-21"
    elif year <= 2024:
        return "2022-24"
    else:
        return "2025+"


if __name__ == "__main__":
    print("Loading and preprocessing data …")
    df = prepare()
    print(f"Final shape: {df.shape}")
    print(df.head(3))
