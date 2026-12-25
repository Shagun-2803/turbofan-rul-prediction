"""Tests for the prediction helpers and the Streamlit app."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.data import DATA_DIR
from src.predict import MODEL_FILES, MODELS_DIR, best_model_name, get_status, load_metrics

PROJECT_DIR = Path(__file__).resolve().parent.parent


def test_status_limits():
    """Under 15 is urgent, 15 to under 30 is plan maintenance, 30 and above is healthy."""
    assert get_status(0) == "urgent"
    assert get_status(14.9) == "urgent"
    assert get_status(15) == "plan maintenance"
    assert get_status(29.9) == "plan maintenance"
    assert get_status(30) == "healthy"


def test_best_model_has_lowest_rmse():
    """The best model is chosen by RMSE."""
    assert best_model_name({"A": {"RMSE": 20.0}, "B": {"RMSE": 15.0}, "C": {"RMSE": 18.0}}) == "B"


def test_readme_table_matches_metrics():
    """The results table in the README shows the numbers from reports/metrics.json."""
    lines = (PROJECT_DIR / "README.md").read_text(encoding="utf-8").replace("**", "").splitlines()
    for name, m in load_metrics().items():
        assert f"| {name} | {m['RMSE']:.2f} | {m['MAE']:.2f} | {m['NASA score']:,.0f} |" in lines


def test_readme_fair_comparison_matches_results():
    """The second README table shows the numbers from reports/challenge_results.json."""
    lines = (PROJECT_DIR / "README.md").read_text(encoding="utf-8").splitlines()
    results = json.loads((PROJECT_DIR / "reports" / "challenge_results.json").read_text())
    for name, m in results.items():
        rmse = m["RMSE"]
        assert (f"| {name} | {rmse['mean']:.2f} ({rmse['min']:.2f} to {rmse['max']:.2f}) "
                f"| {m['MAE']['mean']:.2f} | {m['NASA score']['mean']:,.0f} |") in lines


def test_app_runs_and_reacts_to_the_chosen_engine():
    """The app opens without errors and shows another engine when we pick one."""
    files = [MODELS_DIR / name for name in MODEL_FILES.values()] + [DATA_DIR / "test_FD001.txt"]
    if not all(file.is_file() for file in files):
        pytest.skip("Data or trained models are missing")
    app = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=90).run()
    assert not app.exception and not app.error
    cycles_before = app.metric[1].value
    app.selectbox[0].select(2).run()
    assert not app.exception
    assert app.metric[1].value != cycles_before
