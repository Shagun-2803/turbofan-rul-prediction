"""Tests for the RUL labels, the scaler and the shapes.

The RUL tests use a tiny hand-made table so the right answers can be worked out by
hand. All other tests use the real FD001 files.
"""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data import DATA_DIR, RUL_CAP, add_rul, load_fd001
from src.preprocess import CONSTANT_SENSORS, FEATURE_COLUMNS, preprocess


@pytest.fixture(scope="module")
def raw():
    """Load the real data once, or skip the test if it has not been downloaded."""
    if not (DATA_DIR / "train_FD001.txt").is_file():
        pytest.skip("FD001 files are not in data/")
    return load_fd001()


@pytest.fixture(scope="module")
def processed(raw, tmp_path_factory):
    """Preprocess the real data, saving the scaler to a temporary folder."""
    path = tmp_path_factory.mktemp("models") / "scaler.joblib"
    train, test, scaler = preprocess(raw[0], raw[1], scaler_path=path)
    return {"train": train, "test": test, "scaler": scaler, "path": path}


# ---------- RUL ----------

def test_rul_counts_down_to_zero_for_each_engine():
    """Engine 1 lives 3 cycles and engine 2 lives 2, so each has its own countdown."""
    data = pd.DataFrame({"engine_id": [1, 1, 1, 2, 2], "cycle": [1, 2, 3, 1, 2]})
    assert add_rul(data)["RUL"].tolist() == [2, 1, 0, 1, 0]


def test_rul_is_capped():
    """An engine with 200 cycles starts at 199 left, which must be capped at 125."""
    data = pd.DataFrame({"engine_id": 1, "cycle": range(1, 201)})
    rul = add_rul(data)["RUL"]
    assert RUL_CAP == 125
    assert rul.iloc[0] == 125    # really 199 left
    assert rul.iloc[74] == 125   # cycle 75: exactly 125 left
    assert rul.iloc[75] == 124   # cycle 76: below the cap, so not changed


def test_rul_on_real_data(processed):
    """Every real engine ends at 0, and RUL stays between 0 and the cap."""
    train = processed["train"]
    assert (train.groupby("engine_id")["RUL"].last() == 0).all()
    assert train["RUL"].between(0, RUL_CAP).all()


# ---------- Scaler ----------

def test_scaler_learned_only_from_train(raw, processed):
    """The scaler's min and max are those of train, not those of train and test together."""
    raw_train, raw_test, _ = raw
    scaler = processed["scaler"]
    np.testing.assert_allclose(scaler.data_min_, raw_train[FEATURE_COLUMNS].min())
    np.testing.assert_allclose(scaler.data_max_, raw_train[FEATURE_COLUMNS].max())

    # Make sure the check means something: including test would give other values.
    both = pd.concat([raw_train, raw_test])[FEATURE_COLUMNS]
    same_min = np.allclose(scaler.data_min_, both.min(), rtol=0, atol=1e-9)
    same_max = np.allclose(scaler.data_max_, both.max(), rtol=0, atol=1e-9)
    assert not (same_min and same_max)


def test_train_is_scaled_to_0_1(processed):
    """After scaling, every training feature runs from exactly 0 to 1."""
    features = processed["train"][FEATURE_COLUMNS]
    np.testing.assert_allclose(features.min(), 0, atol=1e-9)
    np.testing.assert_allclose(features.max(), 1, atol=1e-9)


def test_test_data_uses_the_train_scaler(raw, processed):
    """Test values are scaled with the min and max of TRAIN."""
    low, high = raw[0][FEATURE_COLUMNS].min(), raw[0][FEATURE_COLUMNS].max()
    expected = (raw[1][FEATURE_COLUMNS] - low) / (high - low)
    np.testing.assert_allclose(processed["test"][FEATURE_COLUMNS], expected, atol=1e-9)


def test_saved_scaler_gives_the_same_result(raw, processed):
    """The scaler loaded from disk works exactly like the one in memory."""
    loaded = joblib.load(processed["path"])
    result = loaded.transform(raw[1][FEATURE_COLUMNS])
    np.testing.assert_allclose(result, processed["test"][FEATURE_COLUMNS])


# ---------- Shapes and columns ----------

def test_shapes(raw, processed):
    """No rows are lost, 7 sensors are dropped, and only train gains an RUL column."""
    raw_train, raw_test, _ = raw
    assert len(CONSTANT_SENSORS) == 7
    assert len(FEATURE_COLUMNS) == 14
    assert processed["train"].shape == (len(raw_train), raw_train.shape[1] - 7 + 1)
    assert processed["test"].shape == (len(raw_test), raw_test.shape[1] - 7)


def test_columns(processed):
    """Constant sensors are gone, and RUL exists only in train."""
    for name in ["train", "test"]:
        assert not set(CONSTANT_SENSORS) & set(processed[name].columns)
        assert processed[name].notna().all().all()
    assert "RUL" in processed["train"].columns
    assert "RUL" not in processed["test"].columns


def test_constant_list_matches_the_data(raw):
    """The hand-written list equals the sensors with std below 0.01 (the EDA rule)."""
    std = raw[0].filter(like="sensor_").std()
    assert std.index[std < 0.01].tolist() == CONSTANT_SENSORS


def test_raw_data_is_not_changed(raw, processed):
    """Preprocessing works on copies, so the raw tables stay as loaded."""
    fresh_train, fresh_test, _ = load_fd001()
    pd.testing.assert_frame_equal(raw[0], fresh_train)
    pd.testing.assert_frame_equal(raw[1], fresh_test)
