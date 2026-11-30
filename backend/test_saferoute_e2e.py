"""
SafeRoute end-to-end API tests.

Run from backend/ after the isolated saferoute_test database is populated:

    export SAFEROUTE_TEST_DB=saferoute_test
    export SAFEROUTE_DB_HOST=localhost
    export SAFEROUTE_DB_PORT=5432
    export SAFEROUTE_DB_USER=chandu
    export SAFEROUTE_DB_PASSWORD='YOUR_TEST_DATABASE_PASSWORD'
    export SAFEROUTE_E2E=1
    export SAFEROUTE_APP_MODULE=app
    pytest -v -s test_saferoute_e2e.py

This suite calls the real Flask routes and real PostgreSQL/PostGIS database.
It intentionally does NOT mock the route engine or database writes.

SAFETY:
- Refuses to run unless current database is exactly saferoute_test.
- Inserts are committed by the application, verified from a second connection,
  and then explicitly deleted by unique test markers.
- Does not invoke external NewsAPI/LLM providers or destructive admin refreshes.
- Route coordinates are a Bengaluru test location; adjust if your OSM extract
  does not cover this point.
"""

from __future__ import annotations

import importlib
import os
import uuid

import pytest

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError as exc:
    raise RuntimeError("Install psycopg2-binary: pip install psycopg2-binary") from exc


DB_NAME = os.getenv("SAFEROUTE_TEST_DB", "saferoute_test")
DB_HOST = os.getenv("SAFEROUTE_DB_HOST", "localhost")
DB_PORT = int(os.getenv("SAFEROUTE_DB_PORT", "5432"))
DB_USER = os.getenv("SAFEROUTE_DB_USER", "chandu")
DB_PASSWORD = os.getenv("SAFEROUTE_DB_PASSWORD",)

# Bengaluru coordinates. Use a nearby pair inside the imported OSM graph.
SRC = {"lat": 12.9716, "lon": 77.5946}
DST = {"lat": 12.9750, "lon": 77.5990}

pytestmark = pytest.mark.skipif(
    os.getenv("SAFEROUTE_E2E") != "1",
    reason="Set SAFEROUTE_E2E=1 to run real SafeRoute end-to-end tests",
)


def db_connect():
    if DB_NAME != "saferoute_test":
        pytest.fail(
            f"Safety stop: refusing E2E writes to {DB_NAME!r}. "
            "Set SAFEROUTE_TEST_DB=saferoute_test."
        )
    kwargs = dict(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        connect_timeout=5,
        application_name="saferoute_e2e_pytest",
    )
    if DB_PASSWORD:
        kwargs["password"] = DB_PASSWORD
    return psycopg2.connect(**kwargs)


@pytest.fixture(scope="session")
def database_guard():
    conn = db_connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT current_database(),
                       EXISTS (SELECT 1 FROM pg_extension WHERE extname='postgis'),
                       EXISTS (SELECT 1 FROM pg_extension WHERE extname='pgrouting')
                """
            )
            name, has_postgis, has_pgrouting = cur.fetchone()
        assert name == "saferoute_test"
        assert has_postgis, "PostGIS is not installed in saferoute_test"
        assert has_pgrouting, "pgRouting is not installed in saferoute_test"
    finally:
        conn.rollback()
        conn.close()


@pytest.fixture(scope="session")
def flask_app(database_guard):
    # db.py reads DB_* variables once at import time. Override them BEFORE
    # importing app so API requests cannot accidentally use backend/.env's
    # development/production database (for example, "mew").
    os.environ["DB_NAME"] = DB_NAME
    os.environ["DB_HOST"] = DB_HOST
    os.environ["DB_PORT"] = str(DB_PORT)
    os.environ["DB_USER"] = DB_USER
    if DB_PASSWORD:
        os.environ["DB_PASSWORD"] = DB_PASSWORD
    else:
        pytest.fail(
            "Set SAFEROUTE_DB_PASSWORD. The Flask app must use the same "
            "isolated test-database credentials as this test suite."
        )

    module_name = os.getenv("SAFEROUTE_APP_MODULE", "app")
    module = importlib.import_module(module_name)

    # Verify the already-initialized application DB pool is configured for
    # the isolated test database before any API test can perform a write.
    db_module = importlib.import_module("db")
    assert db_module.DB_CONFIG["dbname"] == "saferoute_test"
    application = getattr(module, "app", None)
    if application is None and hasattr(module, "create_app"):
        application = module.create_app()
    assert application is not None, (
        f"{module_name} must expose Flask `app` or `create_app()`"
    )
    application.config.update(TESTING=True)
    return application


@pytest.fixture
def client(flask_app):
    return flask_app.test_client()


@pytest.fixture
def db_guarded_conn(database_guard):
    conn = db_connect()
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()


def fetch_one(query, params):
    """Read committed application writes using a fresh independent connection."""
    conn = db_connect()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, params)
            return cur.fetchone()
    finally:
        conn.close()


def cleanup(query, params):
    conn = db_connect()
    try:
        with conn.cursor() as cur:
            cur.execute(query, params)
        conn.commit()
    finally:
        conn.close()


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_frontend_root_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"html" in response.data.lower()


def test_weights_endpoint_returns_numeric_weights(client):
    response = client.get("/api/weights?time_of_day=evening")
    assert response.status_code == 200
    body = response.get_json()
    assert isinstance(body, dict)
    assert body
    assert any(isinstance(v, (int, float)) for v in body.values())


def test_weights_all_contains_all_time_bands(client):
    response = client.get("/api/weights/all")
    assert response.status_code == 200
    assert set(response.get_json()) == {
        "morning", "afternoon", "evening", "night"
    }


def test_route_rejects_missing_source_and_destination(client):
    response = client.post("/api/route", json={})
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_route_rejects_non_numeric_coordinates(client):
    response = client.post("/api/route", json={
        "source": {"lat": "north", "lon": SRC["lon"]},
        "destination": DST,
    })
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_real_route_calculation(client):
    response = client.post("/api/route", json={
        "source": SRC,
        "destination": DST,
        "mode": "optimal",
        "hour": 19,
    })
    assert response.status_code == 200, response.get_data(as_text=True)[:1000]
    body = response.get_json()
    assert isinstance(body, dict)
    assert body, "Route endpoint returned an empty JSON object"


def test_real_multi_route_calculation(client):
    response = client.post("/api/route/multi", json={
        "source": SRC,
        "destination": DST,
        "hour": 19,
    })
    assert response.status_code == 200, response.get_data(as_text=True)[:1000]
    body = response.get_json()
    assert isinstance(body, dict)
    assert any(key in body for key in ("safe", "fastest", "optimal"))


def test_report_metadata_endpoint(client):
    response = client.get("/api/reports/meta")
    assert response.status_code == 200
    body = response.get_json()
    assert body["issue_types"]
    assert body["severities"]


def test_report_write_is_committed_and_visible_on_new_connection(client):
    marker = f"e2e-report-{uuid.uuid4()}"
    response = client.post("/api/report", json={
        "latitude": SRC["lat"],
        "longitude": SRC["lon"],
        "issue_type": "pothole",
        "severity": "medium",
        "description": marker,
        "device_type": "web",
    })
    assert response.status_code == 200, response.get_data(as_text=True)[:1000]
    assert response.get_json().get("status") == "saved"

    try:
        row = fetch_one(
            """
            SELECT id, issue_type, severity, status
            FROM user_reports
            WHERE description = %s
            ORDER BY id DESC LIMIT 1
            """,
            (marker,),
        )
        assert row is not None, "Report API returned success but committed row is missing"
        assert row["issue_type"] == "pothole"
        assert row["severity"] == "medium"
    finally:
        cleanup("DELETE FROM user_reports WHERE description = %s", (marker,))


@pytest.mark.parametrize("payload", [
    {"issue_type": "pothole"},
    {"latitude": 12.97, "longitude": 77.59},
    {"latitude": "not-a-latitude", "longitude": 77.59, "issue_type": "pothole"},
])
def test_report_rejects_invalid_payloads(client, payload):
    response = client.post("/api/report", json=payload)
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_nearby_reports_endpoint_returns_expected_shape(client):
    response = client.get(
        f"/api/reports/nearby?lat={SRC['lat']}&lon={SRC['lon']}&radius_m=500"
    )
    assert response.status_code == 200, response.get_data(as_text=True)[:1000]
    assert isinstance(response.get_json().get("reports"), list)


def test_nearby_reports_rejects_missing_coordinates(client):
    response = client.get("/api/reports/nearby")
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_feedback_write_is_committed_and_visible_on_new_connection(
    client, monkeypatch
):
    # Avoid launching an asynchronous model-training thread in the test process.
    import app as app_module

    monkeypatch.setattr(
        app_module.threading,
        "Thread",
        lambda *args, **kwargs: type("NoopThread", (), {"start": lambda self: None})(),
    )

    session_id = str(uuid.uuid4())
    payload = {
        "src_lat": SRC["lat"],
        "src_lon": SRC["lon"],
        "dst_lat": DST["lat"],
        "dst_lon": DST["lon"],
        "safety_rating": 5,
        "road_rating": 4,
        "deadend_rating": 4,
        "overall_rating": 5,
        "would_use_again": True,
        "perceived_duration": "as_expected",
        "route_length": 1.2,
        "trip_duration": 5.0,
        "time_of_day": "evening",
        "route_options": "safe",
        "rating_duration_s": 8,
        "session_id": session_id,
        "device_type": "web",
        "comments": "SafeRoute E2E persistence test",
    }

    response = client.post("/api/feedback", json=payload)
    assert response.status_code == 200, response.get_data(as_text=True)[:1000]
    assert response.get_json() == {"status": "saved"}

    try:
        row = fetch_one(
            """
            SELECT id, safety_rating, road_rating, deadend_rating,
                   overall_rating, session_id
            FROM user_feedback
            WHERE session_id = %s
            ORDER BY id DESC LIMIT 1
            """,
            (session_id,),
        )
        assert row is not None, "Feedback API succeeded but committed row is missing"
        assert row["safety_rating"] == 5
        assert row["overall_rating"] == 5
    finally:
        cleanup("DELETE FROM user_feedback WHERE session_id = %s", (session_id,))


def test_feedback_rejects_rating_outside_one_to_five(client):
    response = client.post("/api/feedback", json={
        "src_lat": SRC["lat"], "src_lon": SRC["lon"],
        "dst_lat": DST["lat"], "dst_lon": DST["lon"],
        "safety_rating": 6, "road_rating": 4, "deadend_rating": 4,
    })
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_news_status_endpoint(client):
    response = client.get("/api/news/status")
    assert response.status_code == 200
    assert isinstance(response.get_json(), dict)


def test_news_recent_endpoint(client):
    response = client.get("/api/news/recent?limit=5")
    assert response.status_code == 200
    assert isinstance(response.get_json().get("articles"), list)


def test_news_refresh_fails_closed_without_admin_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "e2e-test-secret")
    response = client.post("/api/news/refresh")
    assert response.status_code == 401


def test_cache_status_reads_real_materialized_views(client):
    response = client.get("/api/cache/status")
    assert response.status_code == 200, response.get_data(as_text=True)[:1000]
    body = response.get_json()
    assert {"dead_end_nodes", "crime_agg", "report_agg", "news_agg"} <= set(body)


def test_ai_prediction_endpoint_has_stable_response_shape(client):
    response = client.post("/api/ai/predict", json={
        "route_length_km": 2.0,
        "trip_duration_min": 6.0,
        "route_option": "safe",
        "hour": 19,
    })
    assert response.status_code == 200
    body = response.get_json()
    assert "available" in body
    assert "predicted_rating" in body
    if body["available"]:
        assert isinstance(body["predicted_rating"], (int, float))


def test_ai_model_status_endpoint(client):
    response = client.get("/api/ai/model-status")
    assert response.status_code == 200
    assert isinstance(response.get_json(), dict)


def test_admin_debug_endpoint_rejects_unauthorized_request(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "e2e-test-secret")
    response = client.get(
        f"/api/debug/route?src_lat={SRC['lat']}&src_lon={SRC['lon']}"
        f"&dst_lat={DST['lat']}&dst_lon={DST['lon']}"
    )
    assert response.status_code == 401


def test_database_test_connection_is_not_production(database_guard):
    assert DB_NAME == "saferoute_test"
