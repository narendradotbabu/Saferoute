"""Tests for route-mode orchestration and defensive routing helpers."""
from unittest.mock import patch
import routing


def test_normalize_clamps_scores_and_handles_none():
    assert routing._normalize(None) == 0.0
    assert routing._normalize(-0.4) == 0.0
    assert routing._normalize(1.7) == 1.0
    assert routing._normalize(0.42) == 0.42


def test_multi_route_returns_all_four_named_modes():
    fake = {"type": "FeatureCollection", "features": []}
    with patch.object(routing, "compute_route", return_value=fake) as compute:
        result = routing.compute_multi_route(77.5, 12.9, 77.6, 13.0)
    assert set(result) == {"shortest", "safe", "fastest", "optimal"}
    assert all(value is fake for value in result.values())
    assert compute.call_count == 4


def test_multi_route_uses_expected_weight_profiles():
    with patch.object(routing, "compute_route", return_value={"ok": True}) as compute:
        routing.compute_multi_route(77.5, 12.9, 77.6, 13.0)
    calls = {call.kwargs["mode"]: call.kwargs for call in compute.call_args_list}
    assert calls["shortest"]["w_distance"] == 1.0
    assert calls["shortest"]["w_safety"] == 0.0
    assert calls["safe"]["w_safety"] == 0.95
    assert calls["fastest"]["w_road"] == 0.70
    assert calls["optimal"]["w_distance"] == 0.10


def test_multi_route_keeps_individual_failure_as_error_object():
    with patch.object(routing, "compute_route", side_effect=[None, {"safe": 1}, None, {"optimal": 1}]):
        result = routing.compute_multi_route(77.5, 12.9, 77.6, 13.0)
    assert result["shortest"] == {"error": "no route"}
    assert result["safe"] == {"safe": 1}
    assert result["fastest"] == {"error": "no route"}
    assert result["optimal"] == {"optimal": 1}
