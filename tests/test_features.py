"""Tests for the rolling features, using tiny tables that can be checked by hand."""

import pandas as pd

from src.features import (
    BASELINE_COLUMNS, HISTORY_COLUMNS, add_history_features, add_rolling_features, last_row_per_engine,
)
from src.preprocess import FEATURE_COLUMNS


def make_data(engine_ids, values):
    """Build a small table where every feature sensor has the same given values."""
    data = pd.DataFrame({"engine_id": engine_ids})
    data["cycle"] = data.groupby("engine_id").cumcount() + 1
    for sensor in FEATURE_COLUMNS:
        data[sensor] = [float(v) for v in values]
    return data


def test_rolling_mean_values():
    """Early rows average what is available, then the window slides along."""
    result = add_rolling_features(make_data([1] * 6, [1, 2, 3, 4, 5, 6]))
    assert result["sensor_2_mean_5"].tolist() == [1, 1.5, 2, 2.5, 3, 4]
    assert result["sensor_2_mean_10"].tolist() == [1, 1.5, 2, 2.5, 3, 3.5]


def test_no_leakage_across_engines():
    """Engine 2 starts fresh: its first mean is its own first value."""
    result = add_rolling_features(make_data([1, 1, 1, 2, 2], [100, 100, 100, 1, 3]))
    assert result["sensor_2_mean_5"].tolist() == [100, 100, 100, 1, 2]


def test_no_leakage_from_the_future():
    """Changing the last cycle must not change the features of earlier cycles."""
    before = add_rolling_features(make_data([1] * 4, [1, 2, 3, 4]))
    after = add_rolling_features(make_data([1] * 4, [1, 2, 3, 999]))
    pd.testing.assert_frame_equal(before.iloc[:3], after.iloc[:3])


def test_columns_and_row_order():
    """14 sensors plus 2 x 14 rolling means, with rows in their original order."""
    data = make_data([2, 2, 1, 1], [5, 7, 1, 3])
    result = add_rolling_features(data)
    assert len(BASELINE_COLUMNS) == 42
    assert set(BASELINE_COLUMNS) <= set(result.columns)
    assert len(result) == len(data)
    assert result["sensor_2_mean_5"].tolist() == [5, 6, 1, 2]


def test_last_row_per_engine():
    """We get one row per engine, its final cycle, in engine order."""
    last = last_row_per_engine(make_data([1, 1, 1, 2, 2], [1, 2, 3, 4, 5]))
    assert last["engine_id"].tolist() == [1, 2]
    assert last["cycle"].tolist() == [3, 2]


def test_history_features_values():
    """A reading that grows by 1 per cycle: easy to check at cycle 40."""
    result = add_history_features(make_data([1] * 40, range(1, 41)))
    last = result.iloc[-1]
    assert last["sensor_2_mean_30"] == 25.5   # the average of 11 to 40
    assert last["sensor_2_change_30"] == 25   # 5-cycle average now, minus the one 25 cycles ago
    assert result["sensor_2_std_30"].iloc[0] == 0
    assert len(HISTORY_COLUMNS) == 42 + 3 * 14
    assert result[HISTORY_COLUMNS].notna().all().all()


def test_history_features_have_no_leakage():
    """Adding another engine or changing a future cycle must not change earlier rows."""
    alone = add_history_features(make_data([1] * 35, range(35)))
    with_other = add_history_features(make_data([1] * 35 + [2] * 3, [*range(35), 500, 600, 700]))
    pd.testing.assert_frame_equal(alone, with_other.iloc[:35])
    assert with_other["sensor_2_change_30"].iloc[35] == 0
    future_changed = add_history_features(make_data([1] * 35, [*range(34), 999]))
    pd.testing.assert_frame_equal(alone.iloc[:34], future_changed.iloc[:34])
