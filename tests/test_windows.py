"""Tests for the LSTM windows, using tiny tables that can be checked by hand."""

import numpy as np
import pandas as pd

from src.preprocess import FEATURE_COLUMNS
from src.windows import make_last_windows, make_training_windows, split_by_engine


def make_data(lengths):
    """Build engines with the given lengths. A reading is engine_id * 100 + cycle."""
    rows = []
    for engine_id, length in enumerate(lengths, start=1):
        for cycle in range(1, length + 1):
            reading = float(engine_id * 100 + cycle)
            rows.append({"engine_id": engine_id, "cycle": cycle, "RUL": length - cycle,
                         **{sensor: reading for sensor in FEATURE_COLUMNS}})
    return pd.DataFrame(rows)


def test_training_windows_shape():
    """An engine with n cycles gives n - 30 + 1 windows, and a shorter one gives none."""
    X, y = make_training_windows(make_data([32, 30, 10]))
    assert X.shape == (3 + 1 + 0, 30, 14)
    assert y.shape == (4,)


def test_training_window_contents_and_label():
    """Windows slide by one cycle, and the label belongs to the window's last cycle."""
    X, y = make_training_windows(make_data([32]))
    assert X[0, :, 0].tolist() == list(range(101, 131))
    assert X[1, :, 0].tolist() == list(range(102, 132))
    assert y.tolist() == [2, 1, 0]


def test_windows_never_mix_engines():
    """All readings of one window belong to the same engine."""
    X, _ = make_training_windows(make_data([35, 40]))
    engine_of_reading = X[:, :, 0] // 100
    assert (engine_of_reading == engine_of_reading[:, :1]).all()


def test_last_window_is_the_end_of_each_engine():
    """The last window holds the final 30 cycles, one window per engine, in order."""
    windows = make_last_windows(make_data([50, 31]))
    assert windows.shape == (2, 30, 14)
    assert windows[0, :, 0].tolist() == list(range(121, 151))
    assert windows[1, :, 0].tolist() == list(range(202, 232))


def test_short_engine_is_padded_with_its_first_row():
    """An engine with 3 cycles gets 27 extra copies of its first row at the start."""
    window = make_last_windows(make_data([3]))[0]
    assert window[:, 0].tolist() == [101] * 27 + [101, 102, 103]


def test_split_keeps_engines_whole():
    """20 engines go to validation, none is on both sides, and no row is lost."""
    data = make_data([5] * 100)
    train, validation = split_by_engine(data)
    train_engines, validation_engines = set(train["engine_id"]), set(validation["engine_id"])
    assert len(validation_engines) == 20 and len(train_engines) == 80
    assert not train_engines & validation_engines
    assert len(train) + len(validation) == len(data)
    assert set(split_by_engine(data)[1]["engine_id"]) == validation_engines  # same seed, same split
