"""Opt-in PostgreSQL/PostGIS smoke integration tests.

Set SAFEROUTE_RUN_DB_INTEGRATION=1 and the normal DB_* environment variables
to run these against a dedicated test database. These tests are read-only.
"""
import os
import pytest

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def postgis_connection():
    if os.getenv("SAFEROUTE_RUN_DB_INTEGRATION") != "1":
        pytest.skip("Set SAFEROUTE_RUN_DB_INTEGRATION=1 to enable DB integration tests")
    psycopg2 = pytest.importorskip("psycopg2")
    from db import DB_CONFIG
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        yield conn
    finally:
        conn.close()


def test_postgis_extension_is_available(postgis_connection):
    with postgis_connection.cursor() as cur:
        cur.execute("SELECT PostGIS_Version()")
        version = cur.fetchone()[0]
    assert version


def test_saferoute_core_tables_exist(postgis_connection):
    required = {
        "osm_roads", "osm_roads_vertices_pgr", "user_reports",
        "user_feedback", "south_crime_raw",
    }
    with postgis_connection.cursor() as cur:
        cur.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
        )
        existing = {row[0] for row in cur.fetchall()}
    missing = required - existing
    assert not missing, f"Missing SafeRoute tables in test DB: {sorted(missing)}"


def test_postgis_can_measure_bengaluru_distance(postgis_connection):
    with postgis_connection.cursor() as cur:
        cur.execute("""
            SELECT ST_Distance(
                ST_SetSRID(ST_MakePoint(77.6, 12.9), 4326)::geography,
                ST_SetSRID(ST_MakePoint(77.61, 12.9), 4326)::geography
            )
        """)
        distance_m = cur.fetchone()[0]
    assert 900 < distance_m < 1200
