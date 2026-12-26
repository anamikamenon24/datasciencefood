"""Predict the delivery time (minutes) of a single food order.

Usage from Python:
    from predict import predict_delivery_time
    predict_delivery_time({"area": "Dubai Marina", "food_type": "Pizza", "time_of_day": "Evening",
                           "distance_km": 5.2, "items_in_order": 2, "traffic_level": "High",
                           "weather": "Clear", "vehicle_type": "Motorbike"})

Missing or unknown values are allowed (pass None); the saved pipeline cleans and imputes them.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # so pickle can import delivery_features
from delivery_features import RAW_COLUMNS  # noqa: E402

MODEL_PATH = HERE / "delivery_time_model.joblib"
_model = None


def _get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_delivery_time(order: dict) -> float:
    """Return the predicted delivery time in minutes for one order (a dict of its details)."""
    row = {col: order.get(col, np.nan) for col in RAW_COLUMNS}
    row = {k: (np.nan if v is None else v) for k, v in row.items()}
    X = pd.DataFrame([row], columns=RAW_COLUMNS)
    return float(_get_model().predict(X)[0])


if __name__ == "__main__":
    samples = [  # first three rows of dubai_food_delivery_time.csv (actual: 36, 66, 31 min)
        {"area": "Dubai Silicon Oasis", "food_type": "Salads", "time_of_day": "Morning", "distance_km": 6.8,
         "items_in_order": 3, "traffic_level": "Low", "weather": "Fog", "vehicle_type": "Motorbike"},
        {"area": "Jumeirah Village Circle", "food_type": "Fried chicken", "time_of_day": "Evening",
         "distance_km": 11.9, "items_in_order": 1, "traffic_level": "High", "weather": "Clear", "vehicle_type": "Car"},
        {"area": "Jumeirah", "food_type": "Pizza", "time_of_day": "Morning", "distance_km": 3.6,
         "items_in_order": 2, "traffic_level": None, "weather": "Clear", "vehicle_type": "Motorbike"},
    ]
    for s in samples:
        print(f"{s['area']:<25} {s['distance_km']:>5} km, traffic={s['traffic_level']}: "
              f"{predict_delivery_time(s):.1f} min")
