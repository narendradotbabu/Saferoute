"""
Functional tests for heuristic.py.

Run from backend/:
    pytest -v -s test_heuristic_functional.py

These tests isolate database access with mocks, so they do not require a
running PostgreSQL/PostGIS instance.
"""

import math
from unittest.mock import Mock

import pytest

import heuristic


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

class FakeCursor:
    def __init__(self, fetchall_results=None, fetchone_result=None):
        self.fetchall_results = list(fetchall_results or [])
        self.fetchone_result = fetchone_result
        self.executed = []
        self.closed = False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        if not self.fetchall_results:
            return []
        return self.fetchall_results.pop(0)

    def fetchone(self):
        return self.fetchone_result

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def clear_zone_cache():
    heuristic._zone_cache.clear()
    yield
    heuristic._zone_cache.clear()


@pytest.fixture
def fake_db(monkeypatch):
    """Install a fake connection/cursor and prevent the real pool being used."""
    conn = Mock()
    cur = FakeCursor()
    released = []

    monkeypatch.setattr(heuristic, "get_conn", lambda: conn)
    monkeypatch.setattr(heuristic, "dict_cur", lambda _conn: cur)

    import db
    monkeypatch.setattr(db, "release_conn", lambda returned: released.append(returned))

    return conn, cur, released


# ---------------------------------------------------------------------------
# Constants and configuration
# ---------------------------------------------------------------------------

def test_heuristic_constants_are_valid():
    assert heuristic.BENGALURU_DIAMETER_M > 0
    assert heuristic.MAX_MULTIPLIER >= 1.0
    assert 0 <= heuristic.NIGHT_START_HOUR <= 23
    assert 0 <= heuristic.NIGHT_END_HOUR <= 23


def test_mode_coefficients_are_nonnegative_and_known():
    assert set(heuristic.MODE_COEFFICIENTS) == {"safe", "optimal", "fastest"}

    for coefficients in heuristic.MODE_COEFFICIENTS.values():
        assert coefficients["crime"] >= 0
        assert coefficients["lighting"] >= 0


def test_safe_mode_has_stronger_penalties_than_fastest():
    safe = heuristic.MODE_COEFFICIENTS["safe"]
    fastest = heuristic.MODE_COEFFICIENTS["fastest"]

    assert safe["crime"] > fastest["crime"]
    assert safe["lighting"] >= fastest["lighting"]


# ---------------------------------------------------------------------------
# Haversine distance
# ---------------------------------------------------------------------------

def test_haversine_same_point_is_zero():
    assert heuristic._haversine_m(12.9716, 77.5946, 12.9716, 77.5946) == pytest.approx(0)


def test_haversine_is_symmetric():
    forward = heuristic._haversine_m(12.9716, 77.5946, 13.0358, 77.5970)
    backward = heuristic._haversine_m(13.0358, 77.5970, 12.9716, 77.5946)

    assert forward == pytest.approx(backward, rel=1e-12)
    assert forward > 0


def test_haversine_one_degree_at_equator_is_about_111_km():
    distance = heuristic._haversine_m(0, 0, 0, 1)
    assert distance == pytest.approx(111_195, rel=0.002)


def test_haversine_handles_antimeridian_crossing():
    distance = heuristic._haversine_m(0, 179.9, 0, -179.9)
    assert 20_000 < distance < 23_000


# ---------------------------------------------------------------------------
# Zone-index construction
# ---------------------------------------------------------------------------

def test_build_zone_index_populates_normalized_crime_and_lighting(fake_db, capsys):
    conn, cur, released = fake_db
    cur.fetchall_results = [
        [{"area": "indiranagar", "crime_idx": 1.0},
         {"area": "koramangala", "crime_idx": 0.5}],
        [{"area": "indiranagar", "lighting_idx": 0.25},
         {"area": "mg road", "lighting_idx": 1.0}],
    ]

    heuristic.build_zone_index()

    assert heuristic._zone_cache == {
        "indiranagar": {"crime_idx": 1.0, "lighting_idx": 0.25},
        "koramangala": {"crime_idx": 0.5},
        "mg road": {"lighting_idx": 1.0},
    }
    assert len(cur.executed) == 2
    assert "south_crime_raw" in cur.executed[0][0]
    assert "lighting_road_link" in cur.executed[1][0]
    assert cur.closed
    assert released == [conn]
    assert "zone index built" in capsys.readouterr().out


def test_build_zone_index_merges_rows_for_same_normalized_key(fake_db):
    _, cur, _ = fake_db
    cur.fetchall_results = [
        [{"area": "indiranagar", "crime_idx": 0.8}],
        [{"area": "indiranagar", "lighting_idx": 0.4}],
    ]

    heuristic.build_zone_index()

    assert heuristic._zone_cache["indiranagar"] == {
        "crime_idx": 0.8,
        "lighting_idx": 0.4,
    }


def test_build_zone_index_releases_connection_when_query_fails(fake_db):
    conn, cur, released = fake_db

    def fail_execute(sql, params=None):
        raise RuntimeError("database unavailable")

    cur.execute = fail_execute

    with pytest.raises(RuntimeError, match="database unavailable"):
        heuristic.build_zone_index()

    assert cur.closed
    assert released == [conn]


# ---------------------------------------------------------------------------
# Coordinate-to-zone lookup
# ---------------------------------------------------------------------------

def test_lookup_zone_returns_cached_zone_for_nearest_area(fake_db):
    conn, cur, released = fake_db
    heuristic._zone_cache["indiranagar"] = {
        "crime_idx": 0.8,
        "lighting_idx": 0.2,
    }
    cur.fetchone_result = {"area": "indiranagar"}

    result = heuristic._lookup_zone(12.9784, 77.6408)

    assert result == {"crime_idx": 0.8, "lighting_idx": 0.2}
    sql, params = cur.executed[0]
    assert "south_crime_raw" in sql
    assert params == (77.6408, 12.9784)
    assert cur.closed
    assert released == [conn]


def test_lookup_zone_uses_global_cache_average_for_unknown_area(fake_db):
    _, cur, _ = fake_db
    heuristic._zone_cache.update({
        "area_a": {"crime_idx": 0.2, "lighting_idx": 0.4},
        "area_b": {"crime_idx": 0.8, "lighting_idx": 0.6},
    })
    cur.fetchone_result = {"area": "not_cached"}

    result = heuristic._lookup_zone(12.0, 77.0)

    assert result["crime_idx"] == pytest.approx(0.5)
    assert result["lighting_idx"] == pytest.approx(0.5)


def test_lookup_zone_uses_documented_defaults_when_cache_is_empty(fake_db):
    _, cur, _ = fake_db
    cur.fetchone_result = {"area": "unknown"}

    assert heuristic._lookup_zone(12.0, 77.0) == {
        "crime_idx": 0.3,
        "lighting_idx": 0.5,
    }


def test_lookup_zone_uses_defaults_for_missing_fields_in_global_average(fake_db):
    _, cur, _ = fake_db
    heuristic._zone_cache.update({
        "area_a": {"crime_idx": 0.2},
        "area_b": {"lighting_idx": 0.8},
    })
    cur.fetchone_result = {"area": "unknown"}

    result = heuristic._lookup_zone(12.0, 77.0)

    assert result["crime_idx"] == pytest.approx((0.2 + 0.3) / 2)
    assert result["lighting_idx"] == pytest.approx((0.5 + 0.8) / 2)


def test_lookup_zone_releases_connection_when_query_fails(fake_db):
    conn, cur, released = fake_db

    def fail_execute(sql, params=None):
        raise RuntimeError("lookup failed")

    cur.execute = fail_execute

    with pytest.raises(RuntimeError, match="lookup failed"):
        heuristic._lookup_zone(12.0, 77.0)

    assert cur.closed
    assert released == [conn]


# ---------------------------------------------------------------------------
# Main heuristic calculation
# ---------------------------------------------------------------------------

@pytest.fixture
def fixed_zone(monkeypatch):
    zone = {"crime_idx": 0.5, "lighting_idx": 0.5}
    monkeypatch.setattr(heuristic, "_lookup_zone", lambda lat, lon: zone)
    return zone


def test_heuristic_returns_one_at_goal(fixed_zone):
    factor = heuristic.heuristic(12.9716, 77.5946, 12.9716, 77.5946)

    assert factor == pytest.approx(1.0)


def test_heuristic_is_finite_and_within_documented_bounds(fixed_zone):
    factor = heuristic.heuristic(12.9716, 77.5946, 13.0358, 77.5970)

    assert math.isfinite(factor)
    assert 1.0 <= factor <= heuristic.MAX_MULTIPLIER


def test_heuristic_increases_with_distance_for_same_zone(fixed_zone):
    near = heuristic.heuristic(12.9700, 77.5946, 12.9716, 77.5946)
    far = heuristic.heuristic(12.9000, 77.5946, 12.9716, 77.5946)

    assert far > near >= 1.0


def test_heuristic_uses_goal_coordinates_for_zone_lookup(monkeypatch):
    calls = []

    def lookup(lat, lon):
        calls.append((lat, lon))
        return {"crime_idx": 0.5, "lighting_idx": 0.5}

    monkeypatch.setattr(heuristic, "_lookup_zone", lookup)

    heuristic.heuristic(12.0, 77.0, 13.0, 78.0)

    assert calls == [(13.0, 78.0)]


@pytest.mark.parametrize("mode", ["safe", "optimal", "fastest"])
def test_heuristic_supports_all_modes_and_returns_bounded_factor(fixed_zone, mode):
    factor = heuristic.heuristic(
        12.9716, 77.5946, 13.0358, 77.5970, mode=mode
    )

    assert 1.0 <= factor <= heuristic.MAX_MULTIPLIER


def test_unknown_mode_falls_back_to_optimal_coefficients(fixed_zone):
    unknown = heuristic.heuristic(
        12.9716, 77.5946, 13.0358, 77.5970, mode="unknown"
    )
    optimal = heuristic.heuristic(
        12.9716, 77.5946, 13.0358, 77.5970, mode="optimal"
    )

    assert unknown == pytest.approx(optimal)


def test_night_time_factor_is_not_less_than_day_factor(fixed_zone):
    day = heuristic.heuristic(
        12.9716, 77.5946, 13.0358, 77.5970, hour=14, mode="safe"
    )
    night = heuristic.heuristic(
        12.9716, 77.5946, 13.0358, 77.5970, hour=22, mode="safe"
    )

    assert night >= day


@pytest.mark.parametrize("hour", [20, 21, 23, 0, 1, 5])
def test_night_hours_apply_night_lighting_component(fixed_zone, hour):
    night = heuristic.heuristic(
        12.9716, 77.5946, 13.0358, 77.5970, hour=hour, mode="safe"
    )
    day = heuristic.heuristic(
        12.9716, 77.5946, 13.0358, 77.5970, hour=12, mode="safe"
    )

    assert night >= day


@pytest.mark.parametrize("hour", [6, 7, 12, 19])
def test_day_hours_do_not_apply_night_lighting_component(fixed_zone, hour):
    actual = heuristic.heuristic(
        12.9716, 77.5946, 13.0358, 77.5970, hour=hour, mode="safe"
    )
    noon = heuristic.heuristic(
        12.9716, 77.5946, 13.0358, 77.5970, hour=12, mode="safe"
    )

    assert actual == pytest.approx(noon)


def test_higher_crime_index_does_not_reduce_factor(monkeypatch):
    monkeypatch.setattr(
        heuristic, "_lookup_zone",
        lambda lat, lon: {"crime_idx": 0.0, "lighting_idx": 1.0},
    )
    low_crime = heuristic.heuristic(12.0, 77.0, 13.0, 78.0, mode="safe")

    monkeypatch.setattr(
        heuristic, "_lookup_zone",
        lambda lat, lon: {"crime_idx": 1.0, "lighting_idx": 1.0},
    )
    high_crime = heuristic.heuristic(12.0, 77.0, 13.0, 78.0, mode="safe")

    assert high_crime >= low_crime


def test_poorer_lighting_does_not_reduce_night_factor(monkeypatch):
    monkeypatch.setattr(
        heuristic, "_lookup_zone",
        lambda lat, lon: {"crime_idx": 0.5, "lighting_idx": 1.0},
    )
    well_lit = heuristic.heuristic(
        12.0, 77.0, 13.0, 78.0, hour=22, mode="safe"
    )

    monkeypatch.setattr(
        heuristic, "_lookup_zone",
        lambda lat, lon: {"crime_idx": 0.5, "lighting_idx": 0.0},
    )
    poorly_lit = heuristic.heuristic(
        12.0, 77.0, 13.0, 78.0, hour=22, mode="safe"
    )

    assert poorly_lit >= well_lit


def test_fastest_mode_is_not_more_inflated_than_safe_mode(fixed_zone):
    safe = heuristic.heuristic(
        12.0, 77.0, 13.0, 78.0, hour=22, mode="safe"
    )
    fastest = heuristic.heuristic(
        12.0, 77.0, 13.0, 78.0, hour=22, mode="fastest"
    )

    assert safe >= fastest


def test_maximum_multiplier_cap_is_respected(monkeypatch):
    monkeypatch.setattr(
        heuristic, "_lookup_zone",
        lambda lat, lon: {"crime_idx": 100.0, "lighting_idx": -100.0},
    )

    factor = heuristic.heuristic(
        0.0, 0.0, 80.0, 80.0, hour=22, mode="safe"
    )

    assert factor <= heuristic.MAX_MULTIPLIER


def test_default_arguments_produce_valid_factor(fixed_zone):
    factor = heuristic.heuristic(12.0, 77.0, 13.0, 78.0)

    assert math.isfinite(factor)
    assert 1.0 <= factor <= heuristic.MAX_MULTIPLIER
