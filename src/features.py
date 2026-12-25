"""Features for the tree models: rolling means, and optional 30-cycle history features."""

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


HISTORY_WINDOW = 30  # the same amount of history that the LSTM sees
HISTORY_COLUMNS = BASELINE_COLUMNS + [
    f"{sensor}_{kind}" for kind in ["mean_30", "std_30", "change_30"] for sensor in FEATURE_COLUMNS
]


def add_history_features(data):
    """Return a copy of the data with rolling means plus features about the last 30 cycles.

    For every feature sensor we add:
    - mean_30: the average of the last 30 cycles
    - std_30: how much the reading jumped around in the last 30 cycles
    - change_30: the newest 5-cycle average minus the 5-cycle average from 25 cycles ago.
      If the engine is younger than that, its very first reading is used instead.
    As before, engines never mix and future cycles are never used.
    """
    data = add_rolling_features(data)
    engines = data.groupby("engine_id")

    rolling = engines[FEATURE_COLUMNS].rolling(HISTORY_WINDOW, min_periods=1)
    mean_30 = rolling.mean().reset_index(level="engine_id", drop=True)
    std_30 = rolling.std().reset_index(level="engine_id", drop=True).fillna(0)  # one reading has no spread

    mean_5_columns = [f"{sensor}_mean_5" for sensor in FEATURE_COLUMNS]
    newest = data[mean_5_columns]
    oldest = engines[mean_5_columns].shift(HISTORY_WINDOW - 5)
    oldest = oldest.fillna(engines[mean_5_columns].transform("first"))
    change_30 = newest - oldest
    change_30.columns = FEATURE_COLUMNS

    return pd.concat(
        [data, mean_30.add_suffix("_mean_30"), std_30.add_suffix("_std_30"), change_30.add_suffix("_change_30")],
        axis=1,
    )


def last_row_per_engine(data):
    """Return the last recorded cycle of each engine, ordered by engine_id."""
    return data.sort_values(["engine_id", "cycle"]).groupby("engine_id").tail(1)
