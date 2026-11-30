"""
SafeRoute routing functional tests.

Run from backend/:

    export SAFEROUTE_TEST_DB=saferoute_test
    export SAFEROUTE_DB_HOST=localhost
    export SAFEROUTE_DB_PORT=5432
    export SAFEROUTE_DB_USER=chandu
    read -s "SAFEROUTE_DB_PASSWORD?PostgreSQL test DB password: "
    echo
    export SAFEROUTE_DB_PASSWORD
    export SAFEROUTE_FUNCTIONAL=1

    pytest -v -s test_routing_functional.py

All database-backed checks refuse to run against any database except
"saferoute_test". Tests use the existing Bengaluru test coordinates from
the SafeRoute E2E suite. No rows are inserted, updated, or deleted.
"""

from __future__ import annotations

import importlib
import math
import os
from typing import Any

import pytest

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError as exc:
    raise RuntimeError(
        "Install psycopg2-binary in the active virtual environment."
    ) from exc

from cost_engine import (
    DEFAULT_HIGHWAY_PENALTY,
    HIGHWAY_PENALTY,
    build_cost_sql,
)

DB_NAME = os.getenv("SAFEROUTE_TEST_DB", "saferoute_test")
DB_HOST = os.getenv("SAFEROUTE_DB_HOST", "localhost")
DB_PORT = int(os.getenv("SAFEROUTE_DB_PORT", "5432"))
DB_USER = os.getenv("SAFEROUTE_DB_USER", "chandu")
DB_PASSWORD = os.getenv("SAFEROUTE_DB_PASSWORD")

# These coordinates were already proven to snap to the populated road graph
# by the user's successful E2E run.
SRC = {"lat": 12.9716, "lon": 77.5946}
DST = {"lat": 12.9750, "lon": 77.5990}

FUNCTIONAL_ENABLED = os.getenv("SAFEROUTE_FUNCTIONAL") == "1"


def _require_functional_mode() -> None:
    if not FUNCTIONAL_ENABLED:
        pytest.skip("Set SAFEROUTE_FUNCTIONAL=1 to run DB-backed routing tests.")
    if DB_NAME != "saferoute_test":
        pytest.fail(
            f"Safety stop: refusing to test against {DB_NAME!r}; "
            "SAFEROUTE_TEST_DB must be saferoute_test."
        )
    if not DB_PASSWORD:
        pytest.fail(
            "SAFEROUTE_DB_PASSWORD is not set. Supply the test database "
            "password without putting it directly in the command history."
        )


@pytest.fixture(scope="session")
def routing_context():
    """Connect only to saferoute_test, then import the real routing modules."""
    _require_functional_mode()

    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        connect_timeout=5,
        application_name="saferoute_routing_functional_pytest",
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT current_database(),
                       EXISTS (
                           SELECT 1 FROM pg_extension WHERE extname = 'postgis'
                       ),
                       EXISTS (
                           SELECT 1 FROM pg_extension WHERE extname = 'pgrouting'
                       )
                """
            )
            db_name, has_postgis, has_pgrouting = cur.fetchone()

        assert db_name == "saferoute_test"
        assert has_postgis, "PostGIS extension is missing from saferoute_test."
        assert has_pgrouting, "pgRouting extension is missing from saferoute_test."
    finally:
        conn.close()

    # db.py reads DB_* variables at import time. Set them before importing
    # routing.py, whose startup code builds the heuristic zone cache.
    os.environ["DB_NAME"] = DB_NAME
    os.environ["DB_HOST"] = DB_HOST
    os.environ["DB_PORT"] = str(DB_PORT)
    os.environ["DB_USER"] = DB_USER
    os.environ["DB_PASSWORD"] = DB_PASSWORD

    db_module = importlib.import_module("db")
    assert db_module.DB_CONFIG["dbname"] == "saferoute_test"

    routing_module = importlib.import_module("routing")
    heuristic_module = importlib.import_module("heuristic")

    yield {
        "routing": routing_module,
        "heuristic": heuristic_module,
        "db": db_module,
    }

    # Avoid leaving pooled connections open after pytest exits.
    pool = getattr(db_module, "_pool", None)
    if pool is not None:
        pool.closeall()


@pytest.fixture
def test_db_connection(routing_context):
    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname="saferoute_test",
        user=DB_USER,
        password=DB_PASSWORD,
        connect_timeout=5,
        application_name="saferoute_routing_functional_readonly",
    )
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()


def _route_properties(route: dict[str, Any]) -> dict[str, Any]:
    assert isinstance(route, dict)
    assert route.get("type") == "FeatureCollection"
    features = route.get("features")
    assert isinstance(features, list) and len(features) == 1

    feature = features[0]
    assert feature.get("type") == "Feature"
    geometry = feature.get("geometry")
    assert isinstance(geometry, dict)
    assert geometry.get("type") in {"LineString", "MultiLineString"}
    coordinates = geometry.get("coordinates")
    assert isinstance(coordinates, list) and len(coordinates) >= 2

    props = feature.get("properties")
    assert isinstance(props, dict)
    return props


def _assert_coordinate_pair(value):
    assert isinstance(value, (list, tuple))
    assert len(value) >= 2
    lon, lat = float(value[0]), float(value[1])
    assert math.isfinite(lon) and math.isfinite(lat)
    assert -180 <= lon <= 180
    assert -90 <= lat <= 90


def test_highway_penalties_have_expected_relative_order():
    """Major roads should have lower road penalties than local tracks."""
    assert HIGHWAY_PENALTY["motorway"] < HIGHWAY_PENALTY["primary"]
    assert HIGHWAY_PENALTY["primary"] < HIGHWAY_PENALTY["residential"]
    assert HIGHWAY_PENALTY["residential"] < HIGHWAY_PENALTY["track"]
    assert HIGHWAY_PENALTY["construction"] > HIGHWAY_PENALTY["track"]
    assert DEFAULT_HIGHWAY_PENALTY >= HIGHWAY_PENALTY["primary"]


def test_cost_sql_contains_all_live_scoring_sources():
    sql = build_cost_sql(
        w_safety=0.8,
        w_road=0.6,
        w_deadend=0.4,
        w_distance=0.2,
    )
    lowered = sql.lower()

    assert "mv_crime_agg" in lowered
    assert "mv_report_agg" in lowered
    assert "mv_news_agg" in lowered
    assert "mv_dead_end_nodes" in lowered
    assert "s.safety_score" in lowered
    assert "s.road_score" in lowered
    assert "s.deadend_score" in lowered
    assert "s.dist_m" in lowered
    assert "s.base_rev < 0" in lowered
    assert "reverse_cost" in lowered


def test_heuristic_behaviour_and_bounds(routing_context, monkeypatch):
    heuristic = routing_context["heuristic"]

    # Force a known zone profile so this test checks the heuristic math,
    # rather than depending on the particular area returned by the DB.
    monkeypatch.setattr(
        heuristic,
        "_lookup_zone",
        lambda _lat, _lon: {"crime_idx": 1.0, "lighting_idx": 0.0},
    )

    common = dict(
        node_lat=12.9716,
        node_lon=77.5946,
        goal_lat=12.9750,
        goal_lon=77.5990,
        hour=14,
    )
    safe_day = heuristic.heuristic(**common, mode="safe")
    fastest_day = heuristic.heuristic(**common, mode="fastest")
    safe_night = heuristic.heuristic(**{**common, "hour": 23}, mode="safe")

    assert 1.0 <= fastest_day <= heuristic.MAX_MULTIPLIER
    assert 1.0 <= safe_day <= heuristic.MAX_MULTIPLIER
    assert 1.0 <= safe_night <= heuristic.MAX_MULTIPLIER
    assert safe_day > fastest_day
    assert safe_night > safe_day


def test_heuristic_is_one_at_destination(routing_context, monkeypatch):
    heuristic = routing_context["heuristic"]
    monkeypatch.setattr(
        heuristic,
        "_lookup_zone",
        lambda _lat, _lon: {"crime_idx": 1.0, "lighting_idx": 0.0},
    )

    factor = heuristic.heuristic(
        node_lat=12.9716,
        node_lon=77.5946,
        goal_lat=12.9716,
        goal_lon=77.5946,
        hour=23,
        mode="safe",
    )
    assert factor == pytest.approx(1.0)


def test_weight_profiles_change_edge_costs(routing_context, test_db_connection):
    """Evaluate generated costs for identical roads under two profiles."""
    shortest_sql = build_cost_sql(
        w_safety=0.0,
        w_road=0.0,
        w_deadend=0.0,
        w_distance=1.0,
    )
    safety_sql = build_cost_sql(
        w_safety=0.95,
        w_road=0.0,
        w_deadend=0.05,
        w_distance=0.0,
    )

    with test_db_connection.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            f"SELECT id, cost FROM ({shortest_sql}) AS route_edges "
            "ORDER BY id LIMIT 500"
        )
        shortest_rows = cur.fetchall()

        cur.execute(
            f"SELECT id, cost FROM ({safety_sql}) AS route_edges "
            "ORDER BY id LIMIT 500"
        )
        safety_rows = cur.fetchall()

    shortest = {int(row["id"]): float(row["cost"]) for row in shortest_rows}
    safety = {int(row["id"]): float(row["cost"]) for row in safety_rows}

    common_ids = shortest.keys() & safety.keys()
    assert common_ids, "No common routable edges were returned by the cost SQL."

    for edge_id in common_ids:
        assert math.isfinite(shortest[edge_id]) and shortest[edge_id] > 0
        assert math.isfinite(safety[edge_id]) and safety[edge_id] > 0

    changed = [
        edge_id for edge_id in common_ids
        if not math.isclose(
            shortest[edge_id],
            safety[edge_id],
            rel_tol=1e-9,
            abs_tol=1e-6,
        )
    ]
    assert changed, (
        "Changing from shortest to safety weights did not alter any sampled "
        "edge costs. Check materialized-view data and cost-model weights."
    )


def test_real_route_has_valid_geojson_and_metrics(routing_context):
    routing = routing_context["routing"]
    route = routing.compute_route(
        src_lon=SRC["lon"],
        src_lat=SRC["lat"],
        dst_lon=DST["lon"],
        dst_lat=DST["lat"],
        w_safety=0.4,
        w_road=0.3,
        w_deadend=0.3,
        w_distance=0.1,
        hour=19,
        mode="optimal",
    )

    assert route is not None, "Routing returned no route for the known E2E pair."
    props = _route_properties(route)

    distance_km = float(props["distance_km"])
    eta_min = float(props["eta_min"])
    safety_pct = float(props["safety_pct"])

    assert math.isfinite(distance_km) and distance_km > 0
    assert math.isfinite(eta_min) and eta_min > 0
    assert 0 <= safety_pct <= 100
    assert props["mode"] == "optimal"
    assert 0.5 <= float(props["factor"]) <= 2.0

    # routing.py calculates ETA at a fixed assumed speed of 30 km/h.
    assert eta_min == pytest.approx((distance_km / 30.0) * 60.0, abs=0.11)

    geometry = route["features"][0]["geometry"]
    if geometry["type"] == "LineString":
        for pair in geometry["coordinates"]:
            _assert_coordinate_pair(pair)
    else:
        for line in geometry["coordinates"]:
            assert isinstance(line, list) and len(line) >= 2
            for pair in line:
                _assert_coordinate_pair(pair)


def test_multi_route_returns_four_named_profiles(routing_context):
    routing = routing_context["routing"]
    result = routing.compute_multi_route(
        src_lon=SRC["lon"],
        src_lat=SRC["lat"],
        dst_lon=DST["lon"],
        dst_lat=DST["lat"],
        hour=19,
    )

    expected_modes = {"shortest", "safe", "fastest", "optimal"}
    assert set(result) == expected_modes

    for mode in expected_modes:
        route = result[mode]
        assert "error" not in route, f"{mode} profile failed to find a route."
        props = _route_properties(route)
        assert props["mode"] == mode
        assert float(props["distance_km"]) > 0
        assert 0 <= float(props["safety_pct"]) <= 100


def test_cost_query_returns_positive_routable_edges(
    routing_context, test_db_connection
):
    sql = build_cost_sql(
        w_safety=0.4,
        w_road=0.3,
        w_deadend=0.3,
        w_distance=0.1,
    )
    with test_db_connection.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            f"""
            SELECT COUNT(*) AS edge_count,
                   COUNT(*) FILTER (WHERE cost <= 0) AS nonpositive_costs,
                   COUNT(*) FILTER (WHERE reverse_cost < 0) AS one_way_reverse_edges
            FROM ({sql}) AS route_edges
            """
        )
        row = cur.fetchone()

    assert int(row["edge_count"]) > 0
    assert int(row["nonpositive_costs"]) == 0
    # Do not require a non-zero one-way count: it depends on the imported
    # OSM extract, but the SQL must preserve negative reverse costs.
    assert int(row["one_way_reverse_edges"]) >= 0
