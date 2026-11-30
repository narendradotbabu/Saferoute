"""Additional API branch and workflow tests for SafeRoute."""
from unittest.mock import MagicMock, patch
import app


def client():
    app.app.config.update(TESTING=True)
    return app.app.test_client()


def route_payload():
    return {"source": {"lat": 12.9, "lon": 77.6},
            "destination": {"lat": 13.0, "lon": 77.7}}


def test_index_renders_frontend():
    response = client().get("/")
    assert response.status_code == 200
    assert b"html" in response.data.lower()


def test_route_handles_malformed_coordinate_value():
    response = client().post("/api/route", json={
        "source": {"lat": "north", "lon": 77.6},
        "destination": {"lat": 13, "lon": 77.7},
    })
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_multi_route_success_enriches_predictions():
    routes = {
        "safe": {"features": [{"properties": {"distance_km": 2.0, "eta_min": 4.0}}]},
        "fastest": {"error": "no route"},
        "optimal": {"features": [{"properties": {"distance_km": 3.0, "eta_min": 6.0}}]},
    }
    with patch.object(app, "get_suggested_weights", return_value={
        "w_safety": 0.4, "w_road": 0.3, "w_deadend": 0.3
    }), patch.object(app, "compute_multi_route", return_value=routes), \
         patch.object(app.ml_model, "predict_satisfaction", side_effect=[4.4, None]) as predict:
        response = client().post("/api/route/multi", json={**route_payload(), "hour": 22})
    assert response.status_code == 200
    body = response.get_json()
    assert body["safe"]["features"][0]["properties"]["ai_predicted_rating"] == 4.4
    assert "ai_predicted_rating" not in body["optimal"]["features"][0]["properties"]
    assert predict.call_count == 2


def test_multi_route_returns_failure_shape_when_engine_returns_none():
    with patch.object(app, "get_suggested_weights", return_value={}), \
         patch.object(app, "compute_multi_route", return_value=None):
        response = client().post("/api/route/multi", json=route_payload())
    assert response.status_code == 200
    assert response.get_json()["error"] == "Routing failed"


def test_multi_route_catches_engine_exception():
    with patch.object(app, "get_suggested_weights", side_effect=RuntimeError("learning down")):
        response = client().post("/api/route/multi", json=route_payload())
    assert response.status_code == 200
    assert "learning down" in response.get_json()["error"]


def test_weights_uses_suggested_weights_without_options():
    with patch.object(app, "get_suggested_weights", return_value={"w_safety": 0.5}) as fn:
        response = client().get("/api/weights?time_of_day=night")
    assert response.get_json() == {"w_safety": 0.5}
    fn.assert_called_once_with(time_of_day="night")


def test_weights_uses_option_filter_and_trims_values():
    with patch.object(app, "get_weights_for_options", return_value={"w_road": 0.8}) as fn:
        response = client().get("/api/weights?options=safety,%20road,,&time_of_day=evening")
    assert response.get_json() == {"w_road": 0.8}
    fn.assert_called_once_with(["safety", "road"], "evening")


def test_weights_all_returns_four_time_bands():
    with patch.object(app, "get_suggested_weights", side_effect=lambda time_of_day: {"band": time_of_day}):
        response = client().get("/api/weights/all")
    assert set(response.get_json()) == {"morning", "afternoon", "evening", "night"}


def test_weights_all_uses_options_for_each_band():
    with patch.object(app, "get_weights_for_options", side_effect=lambda opts, band: {"band": band}) as fn:
        response = client().get("/api/weights/all?options=safety,road")
    assert len(response.get_json()) == 4
    assert fn.call_count == 4


def test_feedback_rejects_invalid_rating_before_database_access():
    with patch.object(app, "get_conn") as get_conn:
        response = client().post("/api/feedback", json={
            "safety_rating": 6, "road_rating": 4, "deadend_rating": 4,
            "src_lat": 12.9, "src_lon": 77.6, "dst_lat": 13, "dst_lon": 77.7,
        })
    assert response.status_code == 400
    get_conn.assert_not_called()


def test_feedback_rejects_missing_coordinate():
    response = client().post("/api/feedback", json={
        "safety_rating": 4, "road_rating": 4, "deadend_rating": 4,
        "src_lat": 12.9, "src_lon": 77.6, "dst_lat": 13,
    })
    assert response.status_code == 400


def test_feedback_success_persists_and_starts_background_training(monkeypatch):
    conn = MagicMock()
    cursor = MagicMock()
    conn.cursor.return_value = cursor
    monkeypatch.setattr(app, "get_conn", lambda: conn)
    monkeypatch.setattr(app, "_snap_node", MagicMock(side_effect=[101, 202]))
    monkeypatch.setattr(app, "invalidate_cache", MagicMock())
    thread = MagicMock()
    monkeypatch.setattr(app.threading, "Thread", MagicMock(return_value=thread))
    monkeypatch.setattr(app, "release_conn", MagicMock())

    response = client().post("/api/feedback", json={
        "safety_rating": 5, "road_rating": 4, "deadend_rating": 3,
        "src_lat": 12.9, "src_lon": 77.6, "dst_lat": 13, "dst_lon": 77.7,
        "overall_rating": 4, "route_edges": [10, 11],
        "route_length": 2.5, "trip_duration": 6,
        "perceived_duration": "not-a-valid-value",
        "comments": "x" * 1100, "device_type": "mobile",
    })
    assert response.status_code == 200
    assert response.get_json() == {"status": "saved"}
    conn.commit.assert_called_once()
    app.invalidate_cache.assert_called_once()
    thread.start.assert_called_once()
    assert cursor.execute.called


def test_feedback_rolls_back_on_database_failure(monkeypatch):
    conn = MagicMock()
    conn.cursor.side_effect = RuntimeError("database unavailable")
    monkeypatch.setattr(app, "get_conn", lambda: conn)
    monkeypatch.setattr(app, "release_conn", MagicMock())
    response = client().post("/api/feedback", json={
        "safety_rating": 4, "road_rating": 4, "deadend_rating": 4,
        "src_lat": 12.9, "src_lon": 77.6, "dst_lat": 13, "dst_lon": 77.7,
    })
    assert response.status_code == 400
    conn.rollback.assert_called_once()


def test_submit_report_accepts_short_coordinate_aliases():
    with patch.object(app, "create_report", return_value={"id": 9, "snapped_to_road": True}):
        response = client().post("/api/report", json={
            "lat": 12.9, "lon": 77.6, "issue_type": "pothole"
        })
    assert response.status_code == 200
    assert response.get_json()["id"] == 9


def test_submit_report_rejects_missing_coordinates():
    response = client().post("/api/report", json={"issue_type": "pothole"})
    assert response.status_code == 400


def test_reports_route_returns_500_on_query_failure():
    with patch.object(app, "reports_near_coords", side_effect=RuntimeError("query failed")):
        response = client().post("/api/reports/route", json={"coords": [[12.9, 77.6]]})
    assert response.status_code == 500
    assert response.get_json() == {"reports": []}


def test_reports_nearby_returns_500_on_database_failure():
    with patch.object(app, "reports_nearby", side_effect=RuntimeError("db down")):
        response = client().get("/api/reports/nearby?lat=12.9&lon=77.6")
    assert response.status_code == 500
    assert response.get_json() == {"reports": []}


def test_news_refresh_requires_admin_token(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    with patch.object(app, "run_news_ingestion", return_value={"inserted": 1}) as run:
        denied = client().post("/api/news/refresh")
        allowed = client().post("/api/news/refresh", headers={"X-Admin-Token": "secret"})
    assert denied.status_code == 401
    assert allowed.status_code == 200
    run.assert_called_once()


def test_news_refresh_returns_bad_gateway_for_ingestion_error(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    with patch.object(app, "run_news_ingestion", return_value={"error": "provider down"}):
        response = client().post("/api/news/refresh", headers={"X-Admin-Token": "secret"})
    assert response.status_code == 502


def test_news_backfill_uses_requested_days(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    with patch.object(app, "backfill_past_month", return_value={"processed": 7}) as backfill:
        response = client().post("/api/news/backfill", json={"days": 7},
                                 headers={"X-Admin-Token": "secret"})
    assert response.status_code == 200
    backfill.assert_called_once_with(days=7)


def test_news_backfill_reports_provider_error(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    with patch.object(app, "backfill_past_month", return_value={"error": "limit"}):
        response = client().post("/api/news/backfill",
                                 headers={"X-Admin-Token": "secret"})
    assert response.status_code == 502


def test_news_recent_returns_500_for_bad_limit():
    response = client().get("/api/news/recent?limit=invalid")
    assert response.status_code == 500


def test_news_route_returns_500_on_provider_failure():
    with patch.object(app, "news_near_coords", side_effect=RuntimeError("feed down")):
        response = client().post("/api/news/route", json={"coords": []})
    assert response.status_code == 500
    assert response.get_json() == {"articles": []}


def test_ai_predict_success_and_failure_shapes():
    with patch.object(app.ml_model, "predict_satisfaction", return_value=4.25):
        ok = client().post("/api/ai/predict", json={"route_length_km": 2, "route_option": "safe"})
    with patch.object(app.ml_model, "predict_satisfaction", return_value=None):
        unavailable = client().post("/api/ai/predict", json={})
    assert ok.get_json() == {"predicted_rating": 4.25, "available": True}
    assert unavailable.get_json() == {"predicted_rating": None, "available": False}


def test_ai_retrain_returns_202_when_not_trained(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    with patch.object(app.ml_model, "train_satisfaction_model",
                      return_value={"trained": False, "reason": "not enough data"}):
        response = client().post("/api/ai/retrain", headers={"X-Admin-Token": "secret"})
    assert response.status_code == 202


def test_ai_retrain_returns_200_when_trained(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    with patch.object(app.ml_model, "train_satisfaction_model",
                      return_value={"trained": True, "n_samples": 20}):
        response = client().post("/api/ai/retrain", headers={"X-Admin-Token": "secret"})
    assert response.status_code == 200


def test_cache_refresh_static_and_rebuild_routes(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    headers = {"X-Admin-Token": "secret"}
    with patch.object(app, "refresh_static_views", return_value=True) as static, \
         patch.object(app, "rebuild_dynamic_view_definitions", return_value=False) as rebuild:
        r1 = client().post("/api/cache/refresh-static", headers=headers)
        r2 = client().post("/api/cache/rebuild-definitions", headers=headers)
    assert r1.get_json() == {"refreshed": True}
    assert r2.get_json() == {"rebuilt": False}
    static.assert_called_once()
    rebuild.assert_called_once()


def test_debug_route_rejects_missing_coordinates(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    response = client().get("/api/debug/route",
                            headers={"X-Admin-Token": "secret"})
    assert response.status_code == 400


def test_debug_route_returns_valid_edge_count(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    conn = MagicMock()
    cur = MagicMock()
    cur.fetchone.return_value = {"n": 123}
    conn.cursor.return_value = cur
    monkeypatch.setattr(app, "get_conn", lambda: conn)
    monkeypatch.setattr(app, "release_conn", MagicMock())
    with patch("cost_engine.build_cost_sql", return_value="SELECT 1"):
        response = client().get(
            "/api/debug/route?src_lat=12.9&src_lon=77.6&dst_lat=13&dst_lon=77.7",
            headers={"X-Admin-Token": "secret"})
    assert response.status_code == 200
    assert response.get_json() == {"valid_edges": 123}


def test_debug_route_releases_connection_when_database_fails(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    conn = MagicMock()
    conn.cursor.side_effect = RuntimeError("db down")
    release = MagicMock()
    monkeypatch.setattr(app, "get_conn", lambda: conn)
    monkeypatch.setattr(app, "release_conn", release)

    response = client().get(
        "/api/debug/route?src_lat=12.9&src_lon=77.6&dst_lat=13&dst_lon=77.7",
        headers={"X-Admin-Token": "secret"},
    )

    assert response.status_code == 400
    assert "db down" in response.get_json()["error"]
    release.assert_called_once_with(conn)
    conn.rollback.assert_not_called()


def test_cache_status_returns_counts():
    conn = MagicMock()
    cur = MagicMock()
    cur.fetchone.return_value = {"dead_end_nodes": 2, "crime_agg": 3,
                                 "report_agg": 4, "news_agg": 5}
    conn.cursor.return_value = cur
    with patch.object(app, "get_conn", return_value=conn), \
         patch.object(app, "dict_cur", return_value=cur), \
         patch.object(app, "release_conn"):
        response = client().get("/api/cache/status")
    assert response.status_code == 200
    assert response.get_json()["news_agg"] == 5


def test_cache_status_returns_error_on_database_failure():
    with patch.object(app, "get_conn", side_effect=RuntimeError("db unavailable")), \
         patch.object(app, "release_conn"):
        response = client().get("/api/cache/status")
    assert response.status_code == 400
