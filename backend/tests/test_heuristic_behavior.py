"""Deterministic tests for SafeRoute's location/time-aware A* heuristic."""
import heuristic


def test_haversine_same_point_is_zero():
    assert heuristic._haversine_m(12.9, 77.6, 12.9, 77.6) == 0


def test_haversine_bengaluru_to_nearby_point_is_positive():
    distance = heuristic._haversine_m(12.9, 77.6, 12.91, 77.6)
    assert 1000 < distance < 1200


def test_heuristic_is_one_when_start_equals_goal(monkeypatch):
    monkeypatch.setattr(heuristic, "_lookup_zone",
                        lambda lat, lon: {"crime_idx": 1.0, "lighting_idx": 0.0})
    factor = heuristic.heuristic(12.9, 77.6, 12.9, 77.6, hour=23, mode="safe")
    assert factor == 1.0


def test_night_and_poor_lighting_increase_safe_factor(monkeypatch):
    monkeypatch.setattr(heuristic, "_lookup_zone",
                        lambda lat, lon: {"crime_idx": 1.0, "lighting_idx": 0.0})
    day = heuristic.heuristic(12.8, 77.5, 13.0, 77.7, hour=14, mode="safe")
    night = heuristic.heuristic(12.8, 77.5, 13.0, 77.7, hour=23, mode="safe")
    assert night > day


def test_safe_mode_has_stronger_crime_influence_than_fastest(monkeypatch):
    monkeypatch.setattr(heuristic, "_lookup_zone",
                        lambda lat, lon: {"crime_idx": 1.0, "lighting_idx": 1.0})
    safe = heuristic.heuristic(12.8, 77.5, 13.0, 77.7, mode="safe")
    fast = heuristic.heuristic(12.8, 77.5, 13.0, 77.7, mode="fastest")
    assert safe > fast


def test_heuristic_never_exceeds_admissible_cap(monkeypatch):
    monkeypatch.setattr(heuristic, "_lookup_zone",
                        lambda lat, lon: {"crime_idx": 100.0, "lighting_idx": -10.0})
    factor = heuristic.heuristic(12.0, 77.0, 13.0, 78.0, hour=0, mode="safe")
    assert 1.0 <= factor <= heuristic.MAX_MULTIPLIER
