"""Feature engineering and graceful-fallback tests for the satisfaction model."""
import ml_model


def test_feature_vector_has_expected_width_and_one_hot_values():
    row = {
        "route_length": 3.2, "trip_duration": 12.0, "hour": 22,
        "day_of_week": 4, "time_of_day": "night",
        "route_options": "safe+shortest",
    }
    features = ml_model._row_to_features(row)
    assert len(features) == len(ml_model.FEATURE_NAMES)
    assert features[:4] == [3.2, 12.0, 22.0, 4.0]
    assert features[4 + ml_model.TIME_OF_DAY_BUCKETS.index("night")] == 1.0
    assert features[8 + ml_model.ROUTE_OPTIONS.index("safe")] == 1.0
    assert features[8 + ml_model.ROUTE_OPTIONS.index("shortest")] == 1.0


def test_missing_numeric_features_use_documented_sentinels():
    features = ml_model._row_to_features({
        "route_length": None, "trip_duration": None, "hour": None,
        "day_of_week": None,
    })
    assert features[:4] == [-1.0, -1.0, 12.0, 3.0]


def test_fast_submissions_receive_lower_training_weight():
    assert ml_model._sample_weight({"rating_duration_s": 2}) == ml_model.FAST_SUBMIT_WEIGHT
    assert ml_model._sample_weight({"rating_duration_s": 3}) == 1.0
    assert ml_model._sample_weight({"rating_duration_s": None}) == 1.0


def test_prediction_returns_none_without_cached_model(monkeypatch):
    monkeypatch.setattr(ml_model, "_load_from_disk_if_needed", lambda: None)
    monkeypatch.setitem(ml_model._model_cache, "model", None)
    assert ml_model.predict_satisfaction() is None


def test_prediction_clamps_values_to_one_through_five(monkeypatch):
    class FakeModel:
        def __init__(self, value):
            self.value = value
        def predict(self, X):
            assert X.shape == (1, len(ml_model.FEATURE_NAMES))
            return [self.value]

    monkeypatch.setattr(ml_model, "_load_from_disk_if_needed", lambda: None)
    monkeypatch.setitem(ml_model._model_cache, "model", FakeModel(8.7))
    assert ml_model.predict_satisfaction(hour=23) == 5.0
    monkeypatch.setitem(ml_model._model_cache, "model", FakeModel(-2))
    assert ml_model.predict_satisfaction(hour=23) == 1.0


def test_prediction_failure_degrades_to_none(monkeypatch):
    class BrokenModel:
        def predict(self, X):
            raise RuntimeError("model unavailable")
    monkeypatch.setattr(ml_model, "_load_from_disk_if_needed", lambda: None)
    monkeypatch.setitem(ml_model._model_cache, "model", BrokenModel())
    assert ml_model.predict_satisfaction() is None
