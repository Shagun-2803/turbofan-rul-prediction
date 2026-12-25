"""Tests for the metrics, with answers worked out by hand."""

import json
import math

import pytest

from src.metrics import evaluate, nasa_score, save_metrics


def test_nasa_score_formula():
    """13 cycles early and 10 cycles late both give e - 1, and the scores add up."""
    assert nasa_score([50], [50]) == 0
    assert nasa_score([50], [37]) == pytest.approx(math.e - 1)
    assert nasa_score([50], [60]) == pytest.approx(math.e - 1)
    assert nasa_score([50, 50], [37, 60]) == pytest.approx(2 * (math.e - 1))


def test_nasa_score_punishes_late_more():
    """The same size of error costs more when the prediction is too late."""
    assert nasa_score([50], [70]) > nasa_score([50], [30])


def test_rmse_and_mae():
    """Errors of 3 and 4: MAE is 3.5 and RMSE is sqrt((9 + 16) / 2)."""
    result = evaluate([10, 10], [13, 6])
    assert result["MAE"] == pytest.approx(3.5)
    assert result["RMSE"] == pytest.approx(math.sqrt(12.5))


def test_save_metrics_keeps_other_models(tmp_path):
    """Saving one model again replaces it and leaves the others alone."""
    path = tmp_path / "metrics.json"
    save_metrics("A", {"RMSE": 1.0}, path)
    save_metrics("B", {"RMSE": 2.0}, path)
    save_metrics("A", {"RMSE": 3.0}, path)
    assert json.loads(path.read_text()) == {"A": {"RMSE": 3.0}, "B": {"RMSE": 2.0}}
