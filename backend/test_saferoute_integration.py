"""
SafeRoute database integration and functional tests.

Run from the backend directory:
    pip install pytest psycopg2-binary
    export SAFEROUTE_TEST_DB=saferoute_test
    export SAFEROUTE_DB_HOST=localhost
    export SAFEROUTE_DB_PORT=5432
    export SAFEROUTE_DB_USER=chandu
    export SAFEROUTE_DB_PASSWORD='YOUR_TEST_DATABASE_PASSWORD'
    pytest -v -s test_saferoute_integration.py

Optional expensive materialized-view refresh tests:
    SAFEROUTE_REFRESH_MVS=1 pytest -v -s test_saferoute_integration.py

IMPORTANT:
- This file refuses to connect unless the database name is saferoute_test (or
  SAFEROUTE_ALLOW_NON_TEST_DB=1 is explicitly set).
- Every test that writes data runs inside a transaction and rolls it back.
- No production credentials are embedded in this file.
"""

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

import pytest

try:
    import psycopg2
    from psycopg2 import sql
    from psycopg2.extras import RealDictCursor
except ImportError as exc:  # pragma: no cover - environment setup
    raise RuntimeError(
        "psycopg2 is required. Install it with: pip install psycopg2-binary"
    ) from exc


# ---------------------------------------------------------------------------
# Connection and safety
# ---------------------------------------------------------------------------

DB_NAME = os.getenv("SAFEROUTE_TEST_DB", "saferoute_test")
DB_HOST = os.getenv("SAFEROUTE_DB_HOST", "localhost")
DB_PORT = int(os.getenv("SAFEROUTE_DB_PORT", "5432"))
DB_USER = os.getenv("SAFEROUTE_DB_USER", "chandu")
DB_PASSWORD = os.getenv("SAFEROUTE_DB_PASSWORD")
DB_SCHEMA = os.getenv("SAFEROUTE_DB_SCHEMA", "public")

EXPECTED_MVS = {
    "crime_road_map",
    "mv_crime_agg",
    "mv_dead_end_nodes",
    "mv_news_agg",
    "road_costs",
    "mv_report_agg",
}

def _connect():
    if DB_NAME != "saferoute_test" and os.getenv("SAFEROUTE_ALLOW_NON_TEST_DB") != "1":
        pytest.fail(
            f"Refusing to run write tests against database {DB_NAME!r}. "
            "Set SAFEROUTE_TEST_DB=saferoute_test. For a deliberately isolated "
            "non-default test DB, set SAFEROUTE_ALLOW_NON_TEST_DB=1."
        )

    kwargs: dict[str, Any] = {
        "host": DB_HOST,
        "port": DB_PORT,
        "dbname": DB_NAME,
        "user": DB_USER,
        "connect_timeout": 5,
        "application_name": "saferoute_pytest",
    }
    if DB_PASSWORD:
        kwargs["password"] = DB_PASSWORD

    conn = psycopg2.connect(**kwargs)
    conn.autocommit = False
    return conn


@pytest.fixture(scope="session")
def db_identity():
    """Prove that the test process is connected to the intended database."""
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT current_database(), current_user,
                       PostGIS_Full_Version(),
                       EXISTS (
                           SELECT 1 FROM pg_extension WHERE extname = 'pgrouting'
                       )
                """
            )
            db, user, postgis_version, has_pgrouting = cur.fetchone()
        assert db == DB_NAME
        assert "postgis" in postgis_version.lower()
        assert has_pgrouting, "pgRouting extension is not installed in this database"
        return {"database": db, "user": user, "postgis": postgis_version,
                "pgrouting": has_pgrouting}
    finally:
        conn.rollback()
        conn.close()


@pytest.fixture
def conn(db_identity):
    """
    One independent transaction per test.

    Any writes made by the test are discarded in the fixture teardown,
    including successful INSERTs and UPDATEs.
    """
    connection = _connect()
    try:
        yield connection
    finally:
        try:
            connection.rollback()
        finally:
            connection.close()


@pytest.fixture
def cur(conn):
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    try:
        yield cursor
    finally:
        cursor.close()


def table_exists(cur, table: str, schema: str = DB_SCHEMA) -> bool:
    cur.execute(
        """
        SELECT EXISTS (
            SELECT 1
            FROM information_schema.tables
            WHERE table_schema = %s AND table_name = %s
        )
        """,
        (schema, table),
    )
    return bool(cur.fetchone()["exists"])


def matview_exists(cur, view: str, schema: str = DB_SCHEMA) -> bool:
    cur.execute(
        """
        SELECT EXISTS (
            SELECT 1
            FROM pg_matviews
            WHERE schemaname = %s AND matviewname = %s
        )
        """,
        (schema, view),
    )
    return bool(cur.fetchone()["exists"])


def columns_for(cur, table: str, schema: str = DB_SCHEMA) -> set[str]:
    cur.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = %s AND table_name = %s
        """,
        (schema, table),
    )
    return {row["column_name"] for row in cur.fetchall()}


def require_table(cur, table: str) -> None:
    if not table_exists(cur, table):
        pytest.skip(f"Required table {DB_SCHEMA}.{table} is not present")


def first_two_graph_nodes(cur) -> tuple[int, int]:
    require_table(cur, "osm_roads_vertices_pgr")
    cur.execute(
        """
        SELECT id
        FROM osm_roads_vertices_pgr
        WHERE id IS NOT NULL
        ORDER BY id
        LIMIT 2
        """
    )
    rows = cur.fetchall()
    if len(rows) < 2:
        pytest.skip("At least two pgRouting vertices are required")
    return int(rows[0]["id"]), int(rows[1]["id"])


# ---------------------------------------------------------------------------
# Environment, extensions, schema and data-integrity checks
# ---------------------------------------------------------------------------

def test_database_is_the_isolated_test_database(db_identity):
    assert db_identity["database"] == "saferoute_test"


def test_required_extensions_are_installed(cur):
    cur.execute(
        """
        SELECT extname, extversion
        FROM pg_extension
        WHERE extname IN ('postgis', 'pgrouting', 'plpgsql')
        ORDER BY extname
        """
    )
    extensions = {row["extname"]: row["extversion"] for row in cur.fetchall()}
    assert "postgis" in extensions
    assert "pgrouting" in extensions
    assert "plpgsql" in extensions


def test_core_tables_exist(cur):
    expected = {
        "osm_roads",
        "osm_roads_vertices_pgr",
        "crime_road_link",
        "lighting_road_link",
        "user_reports",
        "user_feedback",
        "news_crime_reports",
    }
    missing = sorted(name for name in expected if not table_exists(cur, name))
    assert not missing, f"Missing expected tables in {DB_SCHEMA}: {missing}"


def test_core_tables_contain_expected_columns(cur):
    expected_columns = {
        "osm_roads": {"id", "geom", "source", "target", "cost", "reverse_cost", "len_m"},
        "crime_road_link": {
            "id", "crime_id", "road_id", "distance_m", "crime_risk_score",
            "crime_geom", "road_geom",
        },
        "user_reports": {
            "id", "latitude", "longitude", "geom", "issue_type", "severity",
            "description", "road_id", "distance_m", "status", "reported_at",
        },
        "user_feedback": {
            "id", "src_node", "dst_node", "safety_rating", "road_rating",
            "deadend_rating", "created_at", "route_options", "flagged",
        },
        "news_crime_reports": {
            "id", "article_url", "headline", "fetched_at", "crime_type",
            "severity", "status",
        },
        "lighting_road_link": {"id", "lighting_id", "road_id", "distance_m"},
    }
    for table, required in expected_columns.items():
        require_table(cur, table)
        actual = columns_for(cur, table)
        missing = sorted(required - actual)
        assert not missing, f"{table} is missing columns: {missing}"


def test_core_spatial_columns_have_expected_srid(cur):
    require_table(cur, "user_reports")
    # user_reports.geom is GEOGRAPHY(Point,4326) in the supplied schema.
    cur.execute(
        """
        SELECT srid
        FROM geography_columns
        WHERE f_table_schema = %s
          AND f_table_name = 'user_reports'
          AND f_geography_column = 'geom'
        """,
        (DB_SCHEMA,),
    )
    row = cur.fetchone()
    assert row is not None and row["srid"] == 4326

    # osm_roads.geom is GEOMETRY(LineString,4326).
    cur.execute(
        "SELECT Find_SRID(%s, 'osm_roads', 'geom') AS srid",
        (DB_SCHEMA,),
    )
    assert cur.fetchone()["srid"] == 4326


def test_source_road_graph_has_usable_edges(cur):
    require_table(cur, "osm_roads")
    cur.execute(
        """
        SELECT COUNT(*) AS total,
               COUNT(*) FILTER (
                   WHERE source IS NOT NULL AND target IS NOT NULL
                     AND cost IS NOT NULL AND cost > 0
               ) AS routable
        FROM osm_roads
        """
    )
    row = cur.fetchone()
    assert row["total"] > 0, "osm_roads is empty"
    assert row["routable"] > 0, "No positive-cost routable edges found"


def test_materialized_views_exist_and_are_populated(cur):
    actual = set()
    for view in EXPECTED_MVS:
        if matview_exists(cur, view):
            actual.add(view)
    missing = sorted(EXPECTED_MVS - actual)
    assert not missing, f"Missing expected materialized views: {missing}"

    cur.execute(
        """
        SELECT matviewname, ispopulated
        FROM pg_matviews
        WHERE schemaname = %s
        """,
        (DB_SCHEMA,),
    )
    unpopulated = [r["matviewname"] for r in cur.fetchall() if not r["ispopulated"]]
    assert not unpopulated, f"Unpopulated materialized views: {unpopulated}"


def test_foreign_key_orphans_are_absent(cur):
    checks = [
        (
            "crime_road_link",
            "SELECT COUNT(*) AS n FROM crime_road_link x "
            "LEFT JOIN osm_roads r ON r.id=x.road_id WHERE r.id IS NULL",
        ),
        (
            "lighting_road_link",
            "SELECT COUNT(*) AS n FROM lighting_road_link x "
            "LEFT JOIN osm_roads r ON r.id=x.road_id WHERE r.id IS NULL",
        ),
        (
            "user_reports",
            "SELECT COUNT(*) AS n FROM user_reports x "
            "LEFT JOIN osm_roads r ON r.id=x.road_id "
            "WHERE x.road_id IS NOT NULL AND r.id IS NULL",
        ),
        (
            "news_crime_reports",
            "SELECT COUNT(*) AS n FROM news_crime_reports x "
            "LEFT JOIN osm_roads r ON r.id=x.road_id "
            "WHERE x.road_id IS NOT NULL AND r.id IS NULL",
        ),
    ]
    for table, query in checks:
        require_table(cur, table)
        cur.execute(query)
        count = cur.fetchone()["n"]
        assert count == 0, f"{table} has {count} invalid road_id references"


# ---------------------------------------------------------------------------
# Write tests: real INSERT / SELECT / UPDATE / DELETE, rolled back per test
# ---------------------------------------------------------------------------

def test_user_report_insert_read_update_delete(cur):
    require_table(cur, "user_reports")
    required = {
        "latitude", "longitude", "geom", "issue_type", "severity",
        "description", "status", "device_type",
    }
    missing = required - columns_for(cur, "user_reports")
    assert not missing, f"user_reports missing columns: {sorted(missing)}"

    description = f"pytest integration report {uuid.uuid4()}"
    cur.execute(
        """
        INSERT INTO user_reports
            (latitude, longitude, geom, issue_type, severity,
             description, status, device_type)
        VALUES
            (12.9716, 77.5946,
             ST_SetSRID(ST_MakePoint(77.5946, 12.9716), 4326)::geography,
             'pothole', 'high', %s, 'pending', 'web')
        RETURNING id, latitude, longitude, issue_type, severity, status,
                  ST_SRID(geom) AS srid
        """,
        (description,),
    )
    inserted = cur.fetchone()
    assert inserted["id"] is not None
    assert inserted["srid"] == 4326
    assert inserted["status"] == "pending"

    cur.execute(
        "SELECT description FROM user_reports WHERE id = %s",
        (inserted["id"],),
    )
    assert cur.fetchone()["description"] == description

    cur.execute(
        """
        UPDATE user_reports
        SET status = 'verified'
        WHERE id = %s
        RETURNING status
        """,
        (inserted["id"],),
    )
    assert cur.fetchone()["status"] == "verified"

    cur.execute("DELETE FROM user_reports WHERE id = %s RETURNING id",
                (inserted["id"],))
    assert cur.fetchone()["id"] == inserted["id"]


@pytest.mark.parametrize(
    ("issue_type", "severity"),
    [
        ("not_a_valid_issue", "high"),
        ("pothole", "urgent"),
    ],
)
def test_user_report_rejects_invalid_check_values(cur, issue_type, severity):
    require_table(cur, "user_reports")
    cur.execute("SAVEPOINT invalid_report")
    with pytest.raises(psycopg2.Error):
        cur.execute(
            """
            INSERT INTO user_reports
                (latitude, longitude, geom, issue_type, severity, status)
            VALUES
                (12.9716, 77.5946,
                 ST_SetSRID(ST_MakePoint(77.5946, 12.9716), 4326)::geography,
                 %s, %s, 'pending')
            """,
            (issue_type, severity),
        )
    cur.execute("ROLLBACK TO SAVEPOINT invalid_report")


def test_user_feedback_insert_read_update_delete(cur):
    require_table(cur, "user_feedback")
    src, dst = first_two_graph_nodes(cur)
    feedback_columns = columns_for(cur, "user_feedback")
    required = {"src_node", "dst_node", "safety_rating", "road_rating", "deadend_rating"}
    assert required <= feedback_columns

    cur.execute(
        """
        INSERT INTO user_feedback
            (src_node, dst_node, safety_rating, road_rating,
             deadend_rating, overall_rating, time_of_day,
             comments, route_options, device_type, flagged)
        VALUES (%s, %s, 5, 4, 3, 4, 'evening',
                'pytest feedback', 'shortest', 'web', FALSE)
        RETURNING id, safety_rating, road_rating, deadend_rating,
                  overall_rating, flagged
        """,
        (src, dst),
    )
    row = cur.fetchone()
    assert row["id"] is not None
    assert row["safety_rating"] == 5
    assert row["flagged"] is False

    cur.execute(
        """
        UPDATE user_feedback
        SET overall_rating = 5, flagged = TRUE
        WHERE id = %s
        RETURNING overall_rating, flagged
        """,
        (row["id"],),
    )
    updated = cur.fetchone()
    assert updated["overall_rating"] == 5
    assert updated["flagged"] is True

    cur.execute("DELETE FROM user_feedback WHERE id = %s RETURNING id",
                (row["id"],))
    assert cur.fetchone()["id"] == row["id"]


def test_user_feedback_rejects_rating_outside_one_to_five(cur):
    require_table(cur, "user_feedback")
    src, dst = first_two_graph_nodes(cur)
    cur.execute("SAVEPOINT invalid_feedback")
    with pytest.raises(psycopg2.Error):
        cur.execute(
            """
            INSERT INTO user_feedback
                (src_node, dst_node, safety_rating, road_rating, deadend_rating)
            VALUES (%s, %s, 6, 4, 3)
            """,
            (src, dst),
        )
    cur.execute("ROLLBACK TO SAVEPOINT invalid_feedback")


def test_user_feedback_rejects_invalid_time_of_day(cur):
    require_table(cur, "user_feedback")
    src, dst = first_two_graph_nodes(cur)
    cur.execute("SAVEPOINT invalid_feedback_time")
    with pytest.raises(psycopg2.Error):
        cur.execute(
            """
            INSERT INTO user_feedback
                (src_node, dst_node, safety_rating, road_rating,
                 deadend_rating, time_of_day)
            VALUES (%s, %s, 4, 4, 4, 'midnight-ish')
            """,
            (src, dst),
        )
    cur.execute("ROLLBACK TO SAVEPOINT invalid_feedback_time")


def test_news_insert_read_update_delete(cur):
    require_table(cur, "news_crime_reports")
    article_url = f"https://pytest.invalid/{uuid.uuid4()}"
    cur.execute(
        """
        INSERT INTO news_crime_reports
            (article_url, headline, source_name, crime_type, severity, status)
        VALUES (%s, 'SafeRoute pytest news item', 'pytest',
                'other', 'medium', 'active')
        RETURNING id, article_url, headline, crime_type, severity, status
        """,
        (article_url,),
    )
    row = cur.fetchone()
    assert row["id"] is not None
    assert row["status"] == "active"

    cur.execute(
        """
        SELECT COUNT(*) AS n
        FROM news_crime_reports
        WHERE article_url = %s
        """,
        (article_url,),
    )
    assert cur.fetchone()["n"] == 1

    cur.execute(
        """
        UPDATE news_crime_reports
        SET status = 'dismissed'
        WHERE id = %s
        RETURNING status
        """,
        (row["id"],),
    )
    assert cur.fetchone()["status"] == "dismissed"

    cur.execute("DELETE FROM news_crime_reports WHERE id = %s RETURNING id",
                (row["id"],))
    assert cur.fetchone()["id"] == row["id"]


def test_news_duplicate_article_url_is_rejected(cur):
    require_table(cur, "news_crime_reports")
    article_url = f"https://pytest.invalid/duplicate-{uuid.uuid4()}"
    cur.execute(
        """
        INSERT INTO news_crime_reports
            (article_url, headline, crime_type, severity)
        VALUES (%s, 'First article', 'other', 'low')
        """,
        (article_url,),
    )
    cur.execute("SAVEPOINT duplicate_article")
    with pytest.raises(psycopg2.errors.UniqueViolation):
        cur.execute(
            """
            INSERT INTO news_crime_reports
                (article_url, headline, crime_type, severity)
            VALUES (%s, 'Duplicate article', 'other', 'high')
            """,
            (article_url,),
        )
    cur.execute("ROLLBACK TO SAVEPOINT duplicate_article")


def test_news_rejects_invalid_severity(cur):
    require_table(cur, "news_crime_reports")
    cur.execute("SAVEPOINT invalid_news_severity")
    with pytest.raises(psycopg2.Error):
        cur.execute(
            """
            INSERT INTO news_crime_reports
                (article_url, headline, crime_type, severity)
            VALUES (%s, 'Invalid severity test', 'other', 'critical')
            """,
            (f"https://pytest.invalid/{uuid.uuid4()}",),
        )
    cur.execute("ROLLBACK TO SAVEPOINT invalid_news_severity")


# ---------------------------------------------------------------------------
# Spatial and pgRouting functional tests against the real test database
# ---------------------------------------------------------------------------

def test_postgis_point_distance_and_intersection(cur):
    cur.execute(
        """
        SELECT
            ST_SRID(a) AS srid,
            ST_DistanceSphere(a, b) AS distance_m,
            ST_Intersects(a, ST_Buffer(a::geography, 10)::geometry) AS intersects
        FROM (
            SELECT
                ST_SetSRID(ST_MakePoint(77.5946, 12.9716), 4326) AS a,
                ST_SetSRID(ST_MakePoint(77.5950, 12.9716), 4326) AS b
        ) p
        """
    )
    row = cur.fetchone()
    assert row["srid"] == 4326
    assert 0 < row["distance_m"] < 100
    assert row["intersects"] is True


def test_nearest_road_lookup_uses_spatial_indexable_query(cur):
    require_table(cur, "osm_roads")
    cur.execute(
        """
        SELECT id,
               ST_Distance(
                   geom::geography,
                   ST_SetSRID(ST_MakePoint(77.5946, 12.9716), 4326)::geography
               ) AS distance_m
        FROM osm_roads
        WHERE geom IS NOT NULL
        ORDER BY geom <-> ST_SetSRID(ST_MakePoint(77.5946, 12.9716), 4326)
        LIMIT 1
        """
    )
    row = cur.fetchone()
    assert row is not None
    assert row["id"] is not None
    assert row["distance_m"] >= 0


def test_pgrouting_dijkstra_returns_a_path_for_a_real_edge(cur):
    require_table(cur, "osm_roads")
    cur.execute(
        """
        SELECT source, target
        FROM osm_roads
        WHERE source IS NOT NULL
          AND target IS NOT NULL
          AND cost IS NOT NULL AND cost > 0
        ORDER BY id
        LIMIT 1
        """
    )
    edge = cur.fetchone()
    if not edge:
        pytest.skip("No usable edge for pgRouting test")

    src, dst = int(edge["source"]), int(edge["target"])
    cur.execute(
        """
        SELECT COUNT(*) AS n, COALESCE(SUM(agg_cost), 0) AS total_cost
        FROM pgr_dijkstra(
            'SELECT id, source, target, cost, reverse_cost
               FROM osm_roads
              WHERE source IS NOT NULL AND target IS NOT NULL
                AND cost IS NOT NULL AND cost > 0',
            %s, %s, directed := true
        )
        WHERE edge <> -1
        """,
        (src, dst),
    )
    result = cur.fetchone()
    assert result["n"] >= 1
    assert result["total_cost"] >= 0


def test_crime_road_link_scores_are_valid(cur):
    require_table(cur, "crime_road_link")
    cur.execute(
        """
        SELECT COUNT(*) AS total,
               COUNT(*) FILTER (
                   WHERE distance_m < 0 OR crime_risk_score < 0
                      OR crime_risk_score IS NULL
               ) AS invalid
        FROM crime_road_link
        """
    )
    row = cur.fetchone()
    assert row["total"] > 0
    assert row["invalid"] == 0


def test_lighting_road_link_distances_are_valid(cur):
    require_table(cur, "lighting_road_link")
    cur.execute(
        """
        SELECT COUNT(*) AS total,
               COUNT(*) FILTER (
                   WHERE distance_m < 0 OR distance_m IS NULL
               ) AS invalid
        FROM lighting_road_link
        """
    )
    row = cur.fetchone()
    assert row["total"] > 0
    assert row["invalid"] == 0


# ---------------------------------------------------------------------------
# Materialized-view refresh tests (opt-in because refreshes can be expensive)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    os.getenv("SAFEROUTE_REFRESH_MVS") != "1",
    reason="Set SAFEROUTE_REFRESH_MVS=1 to run potentially expensive view refreshes",
)
def test_materialized_views_can_be_refreshed(cur):
    for view in sorted(EXPECTED_MVS):
        if not matview_exists(cur, view):
            pytest.fail(f"Expected materialized view {view} is missing")
        # Identifiers are composed safely; view names come from a fixed allowlist.
        cur.execute(
            sql.SQL("REFRESH MATERIALIZED VIEW {}.{}").format(
                sql.Identifier(DB_SCHEMA), sql.Identifier(view)
            )
        )
        cur.execute(
            sql.SQL("SELECT COUNT(*) AS n FROM {}.{}").format(
                sql.Identifier(DB_SCHEMA), sql.Identifier(view)
            )
        )
        assert cur.fetchone()["n"] >= 0


# ---------------------------------------------------------------------------
# Transaction behaviour
# ---------------------------------------------------------------------------

def test_transaction_rollback_discards_insert(cur, conn):
    require_table(cur, "news_crime_reports")
    article_url = f"https://pytest.invalid/rollback-{uuid.uuid4()}"
    cur.execute(
        """
        INSERT INTO news_crime_reports
            (article_url, headline, crime_type, severity)
        VALUES (%s, 'Rollback verification', 'other', 'low')
        RETURNING id
        """,
        (article_url,),
    )
    inserted_id = cur.fetchone()["id"]
    conn.rollback()

    # Start a fresh transaction after rollback and verify the row is absent.
    cur.execute(
        "SELECT COUNT(*) AS n FROM news_crime_reports WHERE article_url = %s",
        (article_url,),
    )
    assert cur.fetchone()["n"] == 0
    assert inserted_id is not None


# ---------------------------------------------------------------------------
# Optional Flask functional smoke tests.
#
# The app's exact factory/module and API request contracts are project-specific.
# Set SAFEROUTE_APP_MODULE to a Python module exposing `app` or `create_app`,
# and SAFEROUTE_API_SMOKE=1. The health endpoint is configurable.
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    os.getenv("SAFEROUTE_API_SMOKE") != "1",
    reason="Set SAFEROUTE_API_SMOKE=1 after configuring the Flask app module",
)
def test_flask_health_endpoint():
    import importlib

    module_name = os.getenv("SAFEROUTE_APP_MODULE", "app")
    module = importlib.import_module(module_name)

    if hasattr(module, "create_app"):
        flask_app = module.create_app()
    elif hasattr(module, "app"):
        flask_app = module.app
    else:
        pytest.fail(
            f"{module_name!r} must expose Flask `app` or `create_app()`"
        )

    endpoint = os.getenv("SAFEROUTE_HEALTH_ENDPOINT", "/api/health")
    response = flask_app.test_client().get(endpoint)
    assert response.status_code == 200, (
        f"Health endpoint {endpoint} returned {response.status_code}: "
        f"{response.get_data(as_text=True)[:500]}"
    )


@pytest.mark.skipif(
    os.getenv("SAFEROUTE_API_SMOKE") != "1",
    reason="Set SAFEROUTE_API_SMOKE=1 after configuring the Flask app module",
)
def test_flask_route_endpoint_rejects_malformed_payload():
    import importlib

    module_name = os.getenv("SAFEROUTE_APP_MODULE", "app")
    module = importlib.import_module(module_name)

    if hasattr(module, "create_app"):
        flask_app = module.create_app()
    elif hasattr(module, "app"):
        flask_app = module.app
    else:
        pytest.fail(
            f"{module_name!r} must expose Flask `app` or `create_app()`"
        )

    endpoint = os.getenv("SAFEROUTE_ROUTE_ENDPOINT", "/api/route")
    response = flask_app.test_client().post(endpoint, json={})
    assert response.status_code in (400, 422), (
        f"Malformed route payload should be rejected with 400/422, got "
        f"{response.status_code}: {response.get_data(as_text=True)[:500]}"
    )
