"""Train the LSTM from notebook 03 with one random seed and save its test predictions.

A neural network starts from random numbers, so each seed gives a slightly different
model. Training several seeds shows how much of a result is luck.

Run from the project folder, once per seed:  python -m src.seed_study 42
"""

import argparse
import json
from pathlib import Path

import joblib
from tensorflow import keras

from src.data import RUL_CAP, add_rul, load_fd001
from src.metrics import evaluate
from src.preprocess import FEATURE_COLUMNS, SCALER_PATH, apply_scaler, drop_constant_sensors
from src.windows import WINDOW_SIZE, make_last_windows, make_training_windows, split_by_engine

SEEDS = [42, 1, 2, 3, 4]
SEED_DIR = Path(__file__).resolve().parent.parent / "reports" / "lstm_seeds"


def build_lstm():
    """Build the same network as in notebooks/03_lstm.ipynb."""
    model = keras.Sequential([
        keras.layers.Input(shape=(WINDOW_SIZE, len(FEATURE_COLUMNS))),
        keras.layers.LSTM(64, return_sequences=True),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(32),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1),
        keras.layers.Rescaling(RUL_CAP),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def train_one_seed(seed):
    """Train with one seed and return its metrics and test predictions.

    The 20 validation engines are the same for every seed, so only the network's own
    randomness changes.
    """
    keras.utils.set_random_seed(seed)
    raw_train, raw_test, test_rul = load_fd001()
    scaler = joblib.load(SCALER_PATH)
    train = apply_scaler(add_rul(drop_constant_sensors(raw_train)), scaler)
    test = apply_scaler(drop_constant_sensors(raw_test), scaler)

    fit_data, validation_data = split_by_engine(train, n_validation=20, seed=42)
    X_fit, y_fit = make_training_windows(fit_data)
    model = build_lstm()
    model.fit(
        X_fit, y_fit,
        validation_data=make_training_windows(validation_data),
        epochs=100, batch_size=128, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
    )
    predictions = model.predict(make_last_windows(test), verbose=0).flatten()
    return {
        "seed": seed,
        "metrics": evaluate(test_rul["RUL"], predictions),
        "predictions": [float(p) for p in predictions],
    }


def main():
    """Read the seed from the command line, train, and save the result as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    seed = parser.parse_args().seed
    result = train_one_seed(seed)
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    (SEED_DIR / f"seed_{seed}.json").write_text(json.dumps(result, indent=2))
    print("Seed", seed, result["metrics"])


if __name__ == "__main__":
    main()
