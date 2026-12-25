"""Turn the engine data into 30-cycle windows for the LSTM."""

import numpy as np

from src.preprocess import FEATURE_COLUMNS

WINDOW_SIZE = 30


def make_training_windows(data, window_size=WINDOW_SIZE):
    """Cut every engine into overlapping windows that move forward one cycle at a time.

    Returns a tuple (X, y):
    - X has the shape (number of windows, window_size, number of sensors)
    - y is the RUL at the LAST cycle of each window
    Each window comes from a single engine, so engines never mix.
    """
    X, y = [], []
    for _, engine in data.groupby("engine_id"):
        engine = engine.sort_values("cycle")
        sensors = engine[FEATURE_COLUMNS].to_numpy(dtype="float32")
        rul = engine["RUL"].to_numpy(dtype="float32")
        for end in range(window_size, len(engine) + 1):
            X.append(sensors[end - window_size:end])
            y.append(rul[end - 1])
    return np.array(X), np.array(y)


def make_last_windows(data, window_size=WINDOW_SIZE):
    """Return the last window of each engine, ordered by engine_id.

    If an engine has fewer cycles than window_size, its first row is repeated at the
    start until the window is full.
    """
    windows = []
    for _, engine in data.groupby("engine_id"):
        engine = engine.sort_values("cycle")
        window = engine[FEATURE_COLUMNS].to_numpy(dtype="float32")[-window_size:]
        missing = window_size - len(window)
        if missing > 0:
            window = np.vstack([np.repeat(window[:1], missing, axis=0), window])
        windows.append(window)
    return np.array(windows)


def split_by_engine(data, n_validation=20, seed=42):
    """Split the data into (train, validation) with whole engines on each side.

    Neighbouring windows of one engine are nearly identical. Splitting by row would put
    near-copies on both sides and make the validation score look too good.
    """
    engines = np.sort(data["engine_id"].unique())
    rng = np.random.default_rng(seed)
    validation_engines = rng.choice(engines, size=n_validation, replace=False)
    is_validation = data["engine_id"].isin(validation_engines)
    return data[~is_validation], data[is_validation]
