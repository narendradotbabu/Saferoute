"""Flask contract tests. All routing/database collaborators are mocked."""
from unittest.mock import patch
import app


def client():
    app.app.config.update(TESTING=True)
    return app.app.test_client()


def test_health_endpoint_is_available():
    response = client().get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_route_rejects_empty_json():
    response = client().post("/api/route", json={})
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_route_rejects_missing_destination():
    response = client().post("/api/route", json={"source": {"lat": 12.9, "lon": 77.6}})
    assert response.status_code == 400
    assert "source/destination" in response.get_json()["error"]


def test_route_passes_coordinates_and_clamped_weights_to_engine():
    expected = {"type": "FeatureCollection", "features": []}
    payload = {
        "source": {"lat": 12.9, "lon": 77.6},
        "destination": {"lat": 13.0, "lon": 77.7},
        "w_safety": 2, "w_road": -1, "w_deadend": 0.3,
        "w_distance": 0.4, "hour": 22, "mode": "safe",
    }
    with patch.object(app, "compute_route", return_value=expected) as route:
        response = client().post("/api/route", json=payload)
    assert response.status_code == 200
    assert response.get_json() == expected
    kwargs = route.call_args.kwargs
    assert kwargs["src_lat"] == 12.9 and kwargs["src_lon"] == 77.6
    assert kwargs["w_safety"] == 1.0
    assert kwargs["w_road"] == 0.0
    assert kwargs["w_deadend"] == 0.3
    assert kwargs["mode"] == "safe"


def test_route_reports_no_route_without_server_error():
    payload = {
        "source": {"lat": 12.9, "lon": 77.6},
        "destination": {"lat": 13.0, "lon": 77.7},
    }
    with patch.object(app, "compute_route", return_value=None):
        response = client().post("/api/route", json=payload)
    assert response.status_code == 400
    assert "No route found" in response.get_json()["error"]


def test_report_endpoint_returns_validation_error():
    with patch.object(app, "create_report", side_effect=ValueError("invalid issue_type")):
        response = client().post("/api/report", json={
            "latitude": 12.9, "longitude": 77.6, "issue_type": "bad-type"
        })
    assert response.status_code == 400
    assert "invalid issue_type" in response.get_json()["error"]


def test_ai_prediction_falls_back_when_model_is_unavailable():
    with patch.object(app.ml_model, "predict_satisfaction", return_value=None):
        response = client().post("/api/ai/predict", json={"route_option": "safe"})
    assert response.status_code == 200
    assert response.get_json() == {"predicted_rating": None, "available": False}
