"""Helpers for the app: find the best saved model, predict RUL and choose a status."""

import json
from pathlib import Path

import joblib

from src.features import BASELINE_COLUMNS, add_rolling_features, last_row_per_engine
from src.metrics import METRICS_PATH
from src.preprocess import SCALER_PATH, apply_scaler, drop_constant_sensors
from src.windows import make_last_windows

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_FILES = {
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
    "LSTM": "lstm.keras",
}

# Our own assumptions, not official limits. A real team would set these with engineers.
URGENT_BELOW = 15
MAINTENANCE_BELOW = 30


def load_metrics(path=METRICS_PATH):
    """Return the saved metrics of all models as a dictionary."""
    return json.loads(Path(path).read_text())


def best_model_name(metrics):
    """Return the name of the model with the lowest RMSE."""
    return min(metrics, key=lambda name: metrics[name]["RMSE"])


def load_model(name):
    """Load one saved model by name."""
    path = MODELS_DIR / MODEL_FILES[name]
    if name == "LSTM":
        from tensorflow import keras  # imported here because TensorFlow is slow to load

        return keras.models.load_model(path)
    return joblib.load(path)


def predict_rul(name, model, raw_data):
    """Predict the RUL of every engine at its last recorded cycle.

    raw_data is unprocessed engine data. Returns a dictionary {engine_id: predicted RUL}.
    """
    data = apply_scaler(drop_constant_sensors(raw_data), joblib.load(SCALER_PATH))
    if name == "LSTM":
        predictions = model.predict(make_last_windows(data), verbose=0).flatten()
    else:
        predictions = model.predict(last_row_per_engine(add_rolling_features(data))[BASELINE_COLUMNS])
    engine_ids = sorted(data["engine_id"].unique())
    # An engine cannot have less than 0 cycles left.
    return {int(e): max(0.0, float(p)) for e, p in zip(engine_ids, predictions)}


def get_status(rul):
    """Turn a predicted RUL into 'urgent', 'plan maintenance' or 'healthy'."""
    if rul < URGENT_BELOW:
        return "urgent"
    if rul < MAINTENANCE_BELOW:
        return "plan maintenance"
    return "healthy"
