"""Prepare the FD001 data for modelling.

Steps: drop the constant sensors, add the RUL target to the training data, and
scale the sensors to the range 0 to 1 using the training data only.

Run from the project folder with:  python -m src.preprocess
"""

from pathlib import Path

import joblib
from sklearn.preprocessing import MinMaxScaler

from src.data import SENSOR_COLUMNS, add_rul, load_fd001

SCALER_PATH = Path(__file__).resolve().parent.parent / "models" / "scaler.joblib"

# Near-constant sensors found in notebooks/01_eda.ipynb (Step 5).
# This is the only place where the list is kept. Import it from here.
CONSTANT_SENSORS = [
    "sensor_1", "sensor_5", "sensor_6", "sensor_10", "sensor_16", "sensor_18", "sensor_19",
]

# The sensors our models learn from: everything that is not constant.
FEATURE_COLUMNS = [s for s in SENSOR_COLUMNS if s not in CONSTANT_SENSORS]


def drop_constant_sensors(data):
    """Return a copy of the data without the constant sensors."""
    return data.drop(columns=CONSTANT_SENSORS)


def fit_scaler(train):
    """Fit a MinMaxScaler on the feature columns of the TRAINING data and return it.

    The scaler remembers the smallest and largest value of each sensor. It must never
    see the test data, because in real life we would not have that data yet.
    """
    scaler = MinMaxScaler()
    scaler.fit(train[FEATURE_COLUMNS])
    return scaler


def apply_scaler(data, scaler):
    """Return a copy of the data with the feature columns scaled by a fitted scaler."""
    data = data.copy()
    data[FEATURE_COLUMNS] = scaler.transform(data[FEATURE_COLUMNS])
    return data


def preprocess(train, test, scaler_path=SCALER_PATH):
    """Run all steps and save the fitted scaler.

    Returns a tuple (train, test, scaler). Only train gets an RUL column, because the
    true RUL of the test engines is stored in a separate file.
    """
    train = add_rul(drop_constant_sensors(train))
    test = drop_constant_sensors(test)

    scaler = fit_scaler(train)
    train = apply_scaler(train, scaler)
    test = apply_scaler(test, scaler)

    scaler_path = Path(scaler_path)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)
    return train, test, scaler


def main():
    """Preprocess the real data and print a short summary."""
    raw_train, raw_test, _ = load_fd001()
    train, test, _ = preprocess(raw_train, raw_test)

    print("Train shape:", raw_train.shape, "->", train.shape)
    print("Test shape: ", raw_test.shape, "->", test.shape)
    print("Features used by the models:", len(FEATURE_COLUMNS))
    print("RUL range in train:", train["RUL"].min(), "to", train["RUL"].max())
    print(f"Train rows at the RUL cap: {(train['RUL'] == train['RUL'].max()).mean():.1%}")
    for name, data in [("train", train), ("test", test)]:
        values = data[FEATURE_COLUMNS]
        print(f"Scaled {name} values: {values.min().min():.3f} to {values.max().max():.3f}")
    print("Scaler saved to:", SCALER_PATH)


if __name__ == "__main__":
    main()
