"""API workflow tests for overlay, news, cache and admin contracts."""
from unittest.mock import patch
import app


def _client():
    app.app.config.update(TESTING=True)
    return app.app.test_client()


def test_reports_metadata_exposes_issue_types_and_severities():
    response = _client().get("/api/reports/meta")
    assert response.status_code == 200
    payload = response.get_json()
    assert "pothole" in payload["issue_types"]
    assert "high" in payload["severities"]


def test_reports_along_route_passes_coords_and_filters():
    coords = [[12.9, 77.6], [12.91, 77.61]]
    with patch.object(app, "reports_near_coords", return_value=[{"id": 3}]) as query:
        response = _client().post("/api/reports/route",
                                  json={"coords": coords, "issue_types": ["lighting"]})
    assert response.status_code == 200
    assert response.get_json() == {"reports": [{"id": 3}]}
    query.assert_called_once_with(coords, issue_types=["lighting"])


def test_reports_nearby_parses_query_parameters():
    with patch.object(app, "reports_nearby", return_value=[]) as query:
        response = _client().get(
            "/api/reports/nearby?lat=12.9&lon=77.6&radius_m=250&issue_types=lighting,crime"
        )
    assert response.status_code == 200
    query.assert_called_once_with(12.9, 77.6, radius_m=250.0,
                                  issue_types=["lighting", "crime"])


def test_reports_nearby_rejects_missing_coordinates():
    response = _client().get("/api/reports/nearby")
    assert response.status_code == 400


def test_news_status_returns_ingestion_status():
    with patch.object(app, "ingestion_status", return_value={"last_run": "ok"}):
        response = _client().get("/api/news/status")
    assert response.status_code == 200
    assert response.get_json() == {"last_run": "ok"}


def test_news_recent_returns_articles():
    with patch.object(app, "recent_news", return_value=[{"title": "Test"}]) as recent:
        response = _client().get("/api/news/recent?limit=5&area=Central")
    assert response.status_code == 200
    assert response.get_json() == {"articles": [{"title": "Test"}]}
    recent.assert_called_once_with(limit=5, area="Central")


def test_ai_model_status_returns_model_metadata():
    with patch.object(app.ml_model, "get_model_status",
                      return_value={"trained": False, "n_samples": 0}):
        response = _client().get("/api/ai/model-status")
    assert response.status_code == 200
    assert response.get_json()["trained"] is False


def test_admin_endpoint_fails_closed_when_token_is_unconfigured(monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    response = _client().post("/api/cache/refresh")
    assert response.status_code == 503


def test_admin_endpoint_rejects_wrong_token(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "correct-secret")
    response = _client().post("/api/cache/refresh",
                              headers={"X-Admin-Token": "wrong-secret"})
    assert response.status_code == 401


def test_admin_endpoint_runs_with_valid_token(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "correct-secret")
    with patch.object(app, "refresh_dynamic_views", return_value=True) as refresh:
        response = _client().post("/api/cache/refresh",
                                  headers={"X-Admin-Token": "correct-secret"})
    assert response.status_code == 200
    assert response.get_json() == {"refreshed": True}
    refresh.assert_called_once_with()


def test_ai_briefing_reports_unavailable_as_service_unavailable():
    with patch.object(app, "generate_route_briefing",
                      return_value={"available": False, "reason": "no key"}):
        response = _client().post("/api/ai/briefing", json={"route": {}})
    assert response.status_code == 503
    assert response.get_json()["available"] is False
