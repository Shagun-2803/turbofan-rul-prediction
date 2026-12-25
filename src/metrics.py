"""The three metrics used to score every model, and saving them to a JSON file."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

METRICS_PATH = Path(__file__).resolve().parent.parent / "reports" / "metrics.json"


def nasa_score(y_true, y_pred):
    """Return the NASA score (lower is better, 0 is perfect).

    With d = predicted - true, each engine adds:
    - exp(-d / 13) - 1 if d < 0 (too early: we predicted failure sooner than it came)
    - exp(d / 10) - 1 otherwise (too late: more dangerous, so it is punished more)
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13), np.exp(d / 10)) - 1))


def evaluate(y_true, y_pred):
    """Return a dictionary with RMSE, MAE and the NASA score."""
    return {
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "NASA score": nasa_score(y_true, y_pred),
    }


def save_metrics(model_name, metrics, path=METRICS_PATH):
    """Add or replace one model's metrics in the JSON file, keeping the other models."""
    path = Path(path)
    all_metrics = json.loads(path.read_text()) if path.is_file() else {}
    all_metrics[model_name] = metrics
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(all_metrics, indent=2))
