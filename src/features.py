"""Rolling mean features for the baseline models (Random Forest and XGBoost)."""

import pandas as pd

from src.preprocess import FEATURE_COLUMNS

ROLLING_WINDOWS = [5, 10]


def rolling_column_names(windows=ROLLING_WINDOWS):
    """Return the names of the rolling mean columns, for example 'sensor_2_mean_5'."""
    return [f"{sensor}_mean_{window}" for window in windows for sensor in FEATURE_COLUMNS]


# Everything the baseline models learn from: current readings plus the rolling means.
BASELINE_COLUMNS = FEATURE_COLUMNS + rolling_column_names()


def add_rolling_features(data, windows=ROLLING_WINDOWS):
    """Return a copy of the data with rolling means added for every feature sensor.

    - Grouping by engine means one engine's readings never mix with another's.
    - Each mean uses only the current and earlier cycles, never future ones.
    - In an engine's first cycles we average the few cycles we have (min_periods=1).
    """
    parts = [data]
    for window in windows:
        means = (
            data.groupby("engine_id")[FEATURE_COLUMNS]
            .rolling(window, min_periods=1)
            .mean()
            .reset_index(level="engine_id", drop=True)  # back to the original row labels
        )
        parts.append(means.add_suffix(f"_mean_{window}"))
    return pd.concat(parts, axis=1)


def last_row_per_engine(data):
    """Return the last recorded cycle of each engine, ordered by engine_id."""
    return data.sort_values(["engine_id", "cycle"]).groupby("engine_id").tail(1)
