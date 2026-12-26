"""Reusable preprocessing pieces for the delivery-time model.

These classes live in their own module so the saved joblib pipeline can be
loaded again by predict.py (pickle needs to import them by name).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_COLUMNS = ["area", "food_type", "time_of_day", "distance_km", "items_in_order",
               "traffic_level", "weather", "vehicle_type"]
CAT_COLS = ["area", "food_type", "time_of_day", "traffic_level", "weather", "vehicle_type"]
NUM_COLS = ["distance_km", "items_in_order"]

# Spelling variants found in the data -> one canonical label (matched case-insensitively).
CANONICAL = {
    "area": {"jvc": "Jumeirah Village Circle", "jumeirah village circle": "Jumeirah Village Circle",
             "downtown": "Downtown Dubai", "downtown dubai": "Downtown Dubai",
             "dubai marina": "Dubai Marina", "business bay": "Business Bay", "al barsha": "Al Barsha",
             "deira": "Deira", "jumeirah": "Jumeirah", "dubai silicon oasis": "Dubai Silicon Oasis"},
    "food_type": {"burger": "Burgers", "burgers": "Burgers", "pizza": "Pizza",
                  "fried chicken": "Fried chicken", "grills": "Grills", "sandwiches": "Sandwiches",
                  "salads": "Salads", "seafood": "Seafood", "desserts": "Desserts"},
    "time_of_day": {"morning": "Morning", "lunch": "Lunch", "afternoon": "Afternoon",
                    "evening": "Evening", "late night": "Late night"},
    "traffic_level": {"low": "Low", "med": "Medium", "medium": "Medium", "high": "High"},
    "weather": {"clear": "Clear", "extreme heat": "Extreme heat", "sandstorm": "Sandstorm",
                "rain": "Rain", "fog": "Fog"},
    "vehicle_type": {"motorbike": "Motorbike", "motorcycle": "Motorbike", "car": "Car",
                     "bicycle": "Bicycle", "bike": "Bicycle"},
}

TRAFFIC_ORDER = {"Low": 1, "Medium": 2, "High": 3}
PEAK_PERIODS = {"Lunch", "Evening"}
BAD_WEATHER = ["Extreme heat", "Sandstorm", "Rain", "Fog"]
CANDIDATE_FEATURES = ["peak_flag", "dist_x_traffic", "dist_x_weather", "dist_x_vehicle", "items_x_peak"]


class InputCleaner(BaseEstimator, TransformerMixin):
    """Row-by-row fixes that need no fitting, so they cannot leak information.

    - unify spelling variants of category labels (unknown labels become NaN)
    - distances above 100 km are metre values typed into a km column -> divide by 1000
    - distance <= 0 or items <= 0 are impossible -> NaN (imputed later)
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col in RAW_COLUMNS:
            if col not in X.columns:
                X[col] = np.nan
        X = X[RAW_COLUMNS]
        for col in CAT_COLS:
            s = X[col].astype("object")
            key = s.where(s.isna(), s.astype(str).str.strip().str.lower())
            X[col] = key.map(CANONICAL[col]).astype("object")
        for col in NUM_COLS:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        d = X["distance_km"]
        X["distance_km"] = np.where(d > 100, d / 1000, d)
        X.loc[X["distance_km"] <= 0, "distance_km"] = np.nan
        X.loc[X["items_in_order"] <= 0, "items_in_order"] = np.nan
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(RAW_COLUMNS, dtype=object)


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Adds the engineered features named in `features` (applied after imputation)."""

    def __init__(self, features=()):
        self.features = features

    def fit(self, X, y=None):
        self.feature_names_out_ = np.array(list(self.transform(X.head(2)).columns), dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        dist = X["distance_km"].astype(float)
        peak = X["time_of_day"].isin(PEAK_PERIODS).astype(float)
        feats = set(self.features)
        if "peak_flag" in feats:
            X["peak_flag"] = peak
        if "dist_x_traffic" in feats:
            # 'Missing' traffic is treated as the middle level (Medium = 2)
            X["dist_x_traffic"] = dist * X["traffic_level"].map(TRAFFIC_ORDER).fillna(2).astype(float)
        if "dist_x_weather" in feats:
            for w in BAD_WEATHER:
                X[f"dist_x_{w.lower().replace(' ', '_')}"] = dist * (X["weather"] == w).astype(float)
        if "dist_x_vehicle" in feats:
            X["dist_x_bicycle"] = dist * (X["vehicle_type"] == "Bicycle").astype(float)
            X["dist_x_car"] = dist * (X["vehicle_type"] == "Car").astype(float)
        if "items_x_peak" in feats:
            # no preparation-time column exists; item count is the closest proxy for kitchen work
            X["items_x_peak"] = X["items_in_order"].astype(float) * peak
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_
