"""Real PostgreSQL/PostGIS functional tests.

These tests perform committed writes. They MUST only target a dedicated
SafeRoute test database whose name ends in '_test' or starts with 'test_'.
Set SAFEROUTE_TEST_DB_* variables; never point these tests at production.
"""
from __future__ import annotations

import os
import uuid
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.integration


def _test_db_config():
    name = os.getenv("SAFEROUTE_TEST_DB_NAME", "")
    if not name:
        pytest.skip("Set SAFEROUTE_TEST_DB_NAME to enable real DB integration tests")
    lowered = name.lower()
    if not (lowered.endswith("_test") or lowered.startswith("test_")):
        pytest.fail(
            "Refusing to run write integration tests: "
            "SAFEROUTE_TEST_DB_NAME must end in '_test' or start with 'test_'"
        )
    required = {
        "dbname": name,
        "user": os.getenv("SAFEROUTE_TEST_DB_USER"),
        "password": os.getenv("SAFEROUTE_TEST_DB_PASSWORD"),
        "host": os.getenv("SAFEROUTE_TEST_DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("SAFEROUTE_TEST_DB_PORT", "5432")),
    }
    if not required["user"] or required["password"] is None:
        pytest.fail("Set SAFEROUTE_TEST_DB_USER and SAFEROUTE_TEST_DB_PASSWORD")
    return required


@pytest.fixture(scope="session")
def saferoute_test_db():
    """Swap the app's shared DB pool to the explicitly named test database."""
    psycopg2 = pytest.importorskip("psycopg2")
    from psycopg2.pool import ThreadedConnectionPool
    import db

    cfg = _test_db_config()
    old_config, old_pool = db.DB_CONFIG, db._pool
    test_pool = None
    try:
        test_pool = ThreadedConnectionPool(
            minconn=1,
            maxconn=int(os.getenv("SAFEROUTE_TEST_DB_POOL_MAX", "5")),
            **cfg,
        )
        db.DB_CONFIG = cfg
        db._pool = test_pool

        conn = test_pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT current_database(), PostGIS_Version()")
                actual_name, postgis_version = cur.fetchone()
            assert actual_name == cfg["dbname"]
            assert postgis_version
        finally:
            test_pool.putconn(conn)

        yield cfg
    finally:
        if test_pool is not None:
            test_pool.closeall()
        db._pool = old_pool
        db.DB_CONFIG = old_config


@pytest.fixture
def write_session(saferoute_test_db):
    """Unique ownership key; clean only rows created by this test."""
    import db

    session_id = str(uuid.uuid4())
    yield session_id

    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            # The SafeRoute schema defines session_id on both write tables.
            cur.execute("DELETE FROM user_reports WHERE session_id = %s", (session_id,))
            cur.execute("DELETE FROM user_feedback WHERE session_id = %s", (session_id,))
        conn.commit()
    finally:
        db.release_conn(conn)


@pytest.fixture
def app_client(saferoute_test_db):
    import app
    app.app.config.update(TESTING=True)
    return app.app.test_client()


def _sample_road_point(saferoute_test_db):
    """Return a real point on an imported OSM road; fail clearly if OSM is absent."""
    import db
    from psycopg2.extras import RealDictCursor

    conn = db.get_conn()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT
                    ST_Y(ST_PointOnSurface(geom)) AS lat,
                    ST_X(ST_PointOnSurface(geom)) AS lon
                FROM osm_roads
                WHERE geom IS NOT NULL
                LIMIT 1
            """)
            row = cur.fetchone()
        assert row is not None, "osm_roads has no geometry rows; load the OSM test fixture"
        return float(row["lat"]), float(row["lon"])
    finally:
        db.release_conn(conn)


def test_postgis_schema_and_spatial_functions(saferoute_test_db):
    import db
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT ST_SRID(ST_SetSRID(ST_MakePoint(77.6, 12.9), 4326))")
            assert cur.fetchone()[0] == 4326
            cur.execute("""
                SELECT to_regclass('public.osm_roads'),
                       to_regclass('public.user_reports'),
                       to_regclass('public.user_feedback'),
                       to_regclass('public.news_crime_reports')
            """)
            assert all(cur.fetchone())
    finally:
        db.release_conn(conn)


def test_report_api_write_read_moderate_delete_lifecycle(
    app_client, saferoute_test_db, write_session
):
    """POST report -> committed row -> nearby API read -> UPDATE -> hidden -> DELETE."""
    lat, lon = _sample_road_point(saferoute_test_db)
    payload = {
        "latitude": lat,
        "longitude": lon,
        "issue_type": "pothole",
        "severity": "high",
        "description": "pytest integration lifecycle",
        "session_id": write_session,
        "device_type": "web",
    }

    created = app_client.post("/api/report", json=payload)
    assert created.status_code == 200, created.get_json()
    body = created.get_json()
    assert body["status"] == "saved"
    assert body["id"] > 0
    assert body["snapped_to_road"] is True
    assert body["road_id"] is not None

    nearby = app_client.get(
        f"/api/reports/nearby?lat={lat}&lon={lon}&radius_m=100&issue_types=pothole"
    )
    assert nearby.status_code == 200
    matches = [r for r in nearby.get_json()["reports"] if r["id"] == body["id"]]
    assert len(matches) == 1
    assert matches[0]["severity"] == "high"
    assert matches[0]["description"] == "pytest integration lifecycle"

    import db
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE user_reports SET status = 'resolved' WHERE id = %s AND session_id = %s",
                (body["id"], write_session),
            )
            assert cur.rowcount == 1
        conn.commit()
    finally:
        db.release_conn(conn)

    hidden = app_client.get(
        f"/api/reports/nearby?lat={lat}&lon={lon}&radius_m=100&issue_types=pothole"
    )
    assert all(r["id"] != body["id"] for r in hidden.get_json()["reports"])

    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM user_reports WHERE id = %s AND session_id = %s",
                (body["id"], write_session),
            )
            assert cur.rowcount == 1
        conn.commit()
    finally:
        db.release_conn(conn)


def test_report_insert_updates_live_materialized_aggregate(
    saferoute_test_db, write_session
):
    """Exercise report INSERT -> road snapping -> REFRESH CONCURRENTLY -> aggregate read."""
    import db
    import reports

    lat, lon = _sample_road_point(saferoute_test_db)
    result = reports.create_report(
        latitude=lat,
        longitude=lon,
        issue_type="pothole",
        severity="high",
        description="cache integration probe",
        session_id=write_session,
        device_type="pytest",
    )
    assert result["road_id"] is not None
    assert result["snapped_to_road"] is True

    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT road_w FROM mv_report_agg WHERE road_id = %s",
                (result["road_id"],),
            )
            row = cur.fetchone()
        assert row is not None
        assert row[0] is not None and row[0] > 0
    finally:
        db.release_conn(conn)


def test_feedback_api_persists_real_user_feedback(
    app_client, saferoute_test_db, write_session, monkeypatch
):
    """Exercise the real feedback INSERT and then read the committed row back."""
    import app
    import db
    from psycopg2.extras import RealDictCursor

    lat, lon = _sample_road_point(saferoute_test_db)

    # Prevent background training from racing the assertions; the INSERT
    # and all database interactions remain real.
    fake_thread = MagicMock()
    monkeypatch.setattr(app.threading, "Thread", MagicMock(return_value=fake_thread))
    monkeypatch.setattr(app, "invalidate_cache", MagicMock())

    payload = {
        "safety_rating": 5,
        "road_rating": 4,
        "deadend_rating": 3,
        "overall_rating": 4,
        "would_use_again": True,
        "src_lat": lat,
        "src_lon": lon,
        "dst_lat": lat + 0.001,
        "dst_lon": lon + 0.001,
        "route_edges": [],
        "route_length": 1.25,
        "trip_duration": 4.5,
        "time_of_day": "afternoon",
        "route_options": "safe",
        "rating_duration_s": 12,
        "session_id": write_session,
        "device_type": "web",
        "comments": "real database integration test",
    }
    response = app_client.post("/api/feedback", json=payload)
    assert response.status_code == 200, response.get_json()
    assert response.get_json() == {"status": "saved"}
    fake_thread.start.assert_called_once()

    conn = db.get_conn()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT safety_rating, road_rating, deadend_rating,
                       overall_rating, would_use_again, route_length,
                       trip_duration, route_options, session_id, comments
                FROM user_feedback
                WHERE session_id = %s
            """, (write_session,))
            row = cur.fetchone()
        assert row is not None
        assert row["safety_rating"] == 5
        assert row["road_rating"] == 4
        assert row["deadend_rating"] == 3
        assert row["overall_rating"] == 4
        assert row["would_use_again"] is True
        assert float(row["route_length"]) == pytest.approx(1.25)
        assert row["route_options"] == "safe"
        assert row["session_id"] == write_session
        assert row["comments"] == "real database integration test"
    finally:
        db.release_conn(conn)


def test_news_crime_report_insert_update_delete_and_constraint(
    saferoute_test_db, write_session
):
    """Exercise actual news_crime_reports writes and PostgreSQL CHECK/UNIQUE constraints."""
    import db
    import psycopg2

    article_url = f"https://pytest.invalid/{write_session}"
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO news_crime_reports
                    (article_url, headline, source_name, crime_type, severity, status)
                VALUES (%s, %s, %s, 'theft', 'medium', 'active')
                RETURNING id
            """, (article_url, "Integration test article", "pytest"))
            article_id = cur.fetchone()[0]
        conn.commit()

        with conn.cursor() as cur:
            cur.execute(
                "UPDATE news_crime_reports SET status = 'dismissed' WHERE id = %s",
                (article_id,),
            )
            assert cur.rowcount == 1
        conn.commit()

        with conn.cursor() as cur:
            cur.execute(
                "SELECT status FROM news_crime_reports WHERE id = %s",
                (article_id,),
            )
            assert cur.fetchone()[0] == "dismissed"

        with pytest.raises(psycopg2.errors.UniqueViolation):
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO news_crime_reports
                        (article_url, headline, crime_type, severity)
                    VALUES (%s, 'duplicate', 'theft', 'low')
                """, (article_url,))
        conn.rollback()

        with conn.cursor() as cur:
            cur.execute("DELETE FROM news_crime_reports WHERE id = %s", (article_id,))
            assert cur.rowcount == 1
        conn.commit()
    finally:
        # Safety cleanup even if an assertion fails after the insert.
        try:
            conn.rollback()
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM news_crime_reports WHERE article_url = %s",
                    (article_url,),
                )
            conn.commit()
        finally:
            db.release_conn(conn)


def test_invalid_report_is_rejected_without_database_write(
    app_client, saferoute_test_db, write_session
):
    response = app_client.post("/api/report", json={
        "latitude": 12.9,
        "longitude": 77.6,
        "issue_type": "not-a-real-report-type",
        "session_id": write_session,
    })
    assert response.status_code == 400

    import db
    conn = db.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM user_reports WHERE session_id = %s",
                (write_session,),
            )
            assert cur.fetchone()[0] == 0
    finally:
        db.release_conn(conn)


def test_route_api_with_real_osm_graph_when_coordinates_are_configured(
    app_client, saferoute_test_db
):
    """Optional end-to-end pgRouting test using a known connected OSM pair."""
    names = (
        "SAFEROUTE_TEST_SRC_LAT", "SAFEROUTE_TEST_SRC_LON",
        "SAFEROUTE_TEST_DST_LAT", "SAFEROUTE_TEST_DST_LON",
    )
    values = [os.getenv(name) for name in names]
    if not all(values):
        pytest.skip("Set SAFEROUTE_TEST_SRC/DST_LAT/LON for real pgRouting E2E test")

    src_lat, src_lon, dst_lat, dst_lon = map(float, values)
    response = app_client.post("/api/route", json={
        "source": {"lat": src_lat, "lon": src_lon},
        "destination": {"lat": dst_lat, "lon": dst_lon},
        "w_safety": 0.4,
        "w_road": 0.3,
        "w_deadend": 0.3,
    })
    assert response.status_code == 200, response.get_json()
    result = response.get_json()
    assert result["type"] == "FeatureCollection"
    assert result["features"]
    feature = result["features"][0]
    assert feature["geometry"]["type"] in {"LineString", "MultiLineString"}
    assert feature["geometry"]["coordinates"]
    props = feature["properties"]
    assert props["distance_km"] > 0
    assert props["eta_min"] > 0
