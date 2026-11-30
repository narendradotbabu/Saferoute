"""Training lifecycle tests for the ML satisfaction model."""
from unittest.mock import MagicMock, patch
import ml_model


def _rows(n=ml_model.MIN_TRAINING_SAMPLES):
    return [{
        "safety_rating": 1 + (i % 5), "route_length": 1.0 + i,
        "trip_duration": 4.0 + i, "time_of_day": "evening",
        "route_options": "safe", "rating_duration_s": 10,
        "hour": 18, "day_of_week": 2,
    } for i in range(n)]


def test_training_returns_unavailable_when_sklearn_missing():
    with patch.object(ml_model, "_sklearn_available", return_value=False):
        result = ml_model.train_satisfaction_model()
    assert result["trained"] is False
    assert "not installed" in result["reason"]


def test_training_returns_reason_when_database_read_fails():
    with patch.object(ml_model, "_sklearn_available", return_value=True), \
         patch.object(ml_model, "_fetch_training_rows", side_effect=RuntimeError("db down")):
        result = ml_model.train_satisfaction_model()
    assert result["trained"] is False
    assert "could not read" in result["reason"]


def test_training_requires_minimum_sample_count():
    with patch.object(ml_model, "_sklearn_available", return_value=True), \
         patch.object(ml_model, "_fetch_training_rows", return_value=_rows(3)):
        result = ml_model.train_satisfaction_model()
    assert result["trained"] is False
    assert result["n_samples"] == 3


def test_training_fit_failure_is_reported():
    class FakeRegressor:
        def __init__(self, **kwargs): pass
        def fit(self, *args, **kwargs): raise RuntimeError("fit failed")
    with patch.object(ml_model, "_sklearn_available", return_value=True), \
         patch.object(ml_model, "_fetch_training_rows", return_value=_rows()), \
         patch("sklearn.ensemble.GradientBoostingRegressor", FakeRegressor):
        result = ml_model.train_satisfaction_model()
    assert result["trained"] is False
    assert "training failed" in result["reason"]


def test_model_status_reports_untrained_state(monkeypatch):
    monkeypatch.setitem(ml_model._model_cache, "model", None)
    with patch.object(ml_model, "_load_from_disk_if_needed"), \
         patch.object(ml_model, "_sklearn_available", return_value=True):
        status = ml_model.get_model_status()
    assert status["trained"] is False
    assert status["min_samples_required"] == ml_model.MIN_TRAINING_SAMPLES


def test_disk_loader_does_nothing_when_model_already_cached(monkeypatch):
    sentinel = object()
    monkeypatch.setitem(ml_model._model_cache, "model", sentinel)
    with patch.object(ml_model, "_sklearn_available") as available:
        ml_model._load_from_disk_if_needed()
    available.assert_not_called()
