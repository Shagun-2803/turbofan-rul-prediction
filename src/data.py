"""Load the NASA C-MAPSS FD001 files and add the RUL target column."""

from pathlib import Path

import pandas as pd

# Folder that holds the raw text files: <project>/data
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# The raw files have no header row, so we name the 26 columns ourselves.
SETTING_COLUMNS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
COLUMN_NAMES = ["engine_id", "cycle"] + SETTING_COLUMNS + SENSOR_COLUMNS

# RUL values above this are replaced by this number.
RUL_CAP = 125


def load_fd001(data_dir=DATA_DIR):
    """Load the three FD001 files.

    Returns a tuple (train, test, test_rul):
    - train: every cycle of each training engine, until it fails
    - test: the cycles of each test engine, stopping some time before failure
    - test_rul: the true RUL of each test engine at its last recorded cycle
    """
    data_dir = Path(data_dir)
    file_names = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]

    missing = [name for name in file_names if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing in {data_dir}: {', '.join(missing)}")

    # sep=r"\s+" means "one or more spaces", so extra spaces at line ends are ignored.
    train = pd.read_csv(data_dir / file_names[0], sep=r"\s+", header=None, names=COLUMN_NAMES)
    test = pd.read_csv(data_dir / file_names[1], sep=r"\s+", header=None, names=COLUMN_NAMES)
    test_rul = pd.read_csv(data_dir / file_names[2], sep=r"\s+", header=None, names=["RUL"])

    # Line 1 of the RUL file belongs to engine 1, line 2 to engine 2, and so on.
    test_rul.insert(0, "engine_id", range(1, len(test_rul) + 1))
    return train, test, test_rul


def add_rul(train, cap=RUL_CAP):
    """Return a copy of the training data with an RUL column, capped at `cap`.

    RUL = last cycle of that engine - current cycle. This only works for training
    data, because training engines run all the way to failure.
    """
    train = train.copy()
    last_cycle = train.groupby("engine_id")["cycle"].transform("max")
    train["RUL"] = (last_cycle - train["cycle"]).clip(upper=cap)
    return train
