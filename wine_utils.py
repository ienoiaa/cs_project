"""Shared preprocessing code for the White Wine Quality Tier project.

Both the notebook (training) and the Streamlit app (inference) import from this
file, so the saved pipeline always applies exactly the same transformations.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Raw input columns (snake_case versions of the UCI column names)
RAW_FEATURES = [
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
    "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
    "ph", "sulphates", "alcohol",
]

# Engineered features added by FeatureEngineer
ENGINEERED_FEATURES = ["bound_sulfur_dioxide", "free_so2_ratio", "sugar_alcohol_ratio"]

ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

CLASS_NAMES = ["Low", "Medium", "High"]  # encoded as 0, 1, 2

# Friendly labels, units and valid input ranges used by the app form.
# Ranges are a little wider than the min/max seen in the dataset so that
# realistic white-wine lab values pass, while impossible values are rejected.
FEATURE_INFO = {
    "fixed_acidity":        ("Fixed acidity", "g/L tartaric acid", 3.0, 16.0, 6.8, 0.1),
    "volatile_acidity":     ("Volatile acidity", "g/L acetic acid", 0.05, 1.2, 0.26, 0.01),
    "citric_acid":          ("Citric acid", "g/L", 0.0, 1.7, 0.32, 0.01),
    "residual_sugar":       ("Residual sugar", "g/L", 0.5, 70.0, 5.2, 0.1),
    "chlorides":            ("Chlorides", "g/L sodium chloride", 0.005, 0.40, 0.043, 0.001),
    "free_sulfur_dioxide":  ("Free sulfur dioxide", "mg/L", 1.0, 300.0, 34.0, 1.0),
    "total_sulfur_dioxide": ("Total sulfur dioxide", "mg/L", 5.0, 450.0, 134.0, 1.0),
    "density":              ("Density", "g/cm³", 0.985, 1.040, 0.9937, 0.0001),
    "ph":                   ("pH", "", 2.6, 4.0, 3.18, 0.01),
    "sulphates":            ("Sulphates", "g/L potassium sulphate", 0.2, 1.2, 0.47, 0.01),
    "alcohol":              ("Alcohol", "% vol", 7.5, 15.0, 10.4, 0.1),
}


def load_raw(path):
    """Read the UCI semicolon-separated file and give columns snake_case names."""
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def quality_to_tier(q):
    """Map quality score (0-10) to tier code: <=5 Low(0), 6 Medium(1), >=7 High(2)."""
    q = np.asarray(q)
    return np.where(q <= 5, 0, np.where(q == 6, 1, 2))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds three chemistry-based features. Row-wise only, so no leakage."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=RAW_FEATURES).copy()
        # SO2 that is chemically bound (not free) - linked to oxidation/age
        X["bound_sulfur_dioxide"] = X["total_sulfur_dioxide"] - X["free_sulfur_dioxide"]
        # Share of SO2 still free to protect the wine
        X["free_so2_ratio"] = X["free_sulfur_dioxide"] / X["total_sulfur_dioxide"].clip(lower=1)
        # Sweetness balance relative to alcohol
        X["sugar_alcohol_ratio"] = X["residual_sugar"] / X["alcohol"].clip(lower=1)
        return X[ALL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(ALL_FEATURES)


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Caps each column at percentiles learned on the TRAINING data only (winsorizing)."""

    def __init__(self, lower=0.005, upper=0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def validate_row(values):
    """Return a list of human-readable problems with one input row (dict)."""
    problems = []
    for col, (label, unit, lo, hi, _, _) in FEATURE_INFO.items():
        v = values.get(col)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            problems.append(f"{label} is required.")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            problems.append(f"{label} must be a number.")
            continue
        if not lo <= v <= hi:
            problems.append(f"{label} must be between {lo} and {hi} {unit}".strip() + ".")
    fso2, tso2 = values.get("free_sulfur_dioxide"), values.get("total_sulfur_dioxide")
    try:
        if float(fso2) > float(tso2):
            problems.append("Free sulfur dioxide cannot be higher than total sulfur dioxide.")
    except (TypeError, ValueError):
        pass
    return problems


def normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def batch_predict(pipe, data):
    """Validate every row of an uploaded table and predict the valid ones.

    Returns (result_df, ok_mask). Invalid rows get a status message instead of a prediction.
    """
    data = normalize_columns(data)
    missing = [c for c in RAW_FEATURES if c not in data.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    X = data[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
    status = []
    for _, r in X.iterrows():
        probs = validate_row(r.to_dict())
        status.append("OK" if not probs else "; ".join(probs))
    ok = np.array([s == "OK" for s in status], dtype=bool)
    out = data.copy()
    out["status"] = status
    out["predicted_tier"] = ""
    out["confidence"] = np.nan
    if ok.any():
        proba = pipe.predict_proba(X[ok])
        out.loc[ok, "predicted_tier"] = [CLASS_NAMES[i] for i in proba.argmax(1)]
        out.loc[ok, "confidence"] = proba.max(1).round(3)
    return out, ok
