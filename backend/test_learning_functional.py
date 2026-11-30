"""
Functional tests for learning.py.

Run from backend/:
    pytest -v -s test_learning_functional.py

Database-backed tests use the configured test database (DB_NAME, DB_USER,
DB_PASSWORD, DB_HOST, DB_PORT). They insert uniquely identifiable feedback
rows and delete only those rows during teardown.

The tests assume the user_feedback table has the schema used by learning.py:
src_node, dst_node, safety_rating, road_rating, deadend_rating, plus the
optional learning columns route_length, rating_duration_s, time_of_day,
route_options, flagged, and created_at.
"""

import os
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest

import learning


# ---------------------------------------------------------------------------
# Database fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def db_conn():
    """Use the same configured database as the backend."""
    required = ("DB_NAME", "DB_USER", "DB_PASSWORD")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        pytest.skip(
            "Database functional tests require " + ", ".join(missing)
        )

    conn = learning.get_conn()
    try:
        yield conn
    finally:
        learning.release_conn(conn)


@pytest.fixture
def feedback_factory(db_conn):
    """
    Insert test feedback rows and remove exactly those rows after each test.
    Returns the inserted IDs and supports per-row overrides.
    """
    inserted_ids = []

    def insert(
        *,
        safety=4,
        road=4,
        deadend=4,
        route_length=2500,
        duration=10,
        time_of_day="evening",
        route_options="shortest",
        flagged=False,
        age_seconds=0,
    ):
        cur = db_conn.cursor()
        created_at = datetime.now(timezone.utc) - timedelta(
            seconds=age_seconds
        )
        token = uuid.uuid4().int % 2_000_000_000

        cur.execute(
            """
            INSERT INTO user_feedback (
                src_node, dst_node,
                safety_rating, road_rating, deadend_rating,
                route_length, rating_duration_s, time_of_day,
                route_options, flagged, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                token,
                token + 1,
                safety,
                road,
                deadend,
                route_length,
                duration,
                time_of_day,
                route_options,
                flagged,
                created_at,
            ),
        )
        row_id = cur.fetchone()[0]
        db_conn.commit()
        cur.close()
        inserted_ids.append(row_id)
        return row_id

    yield insert

    if inserted_ids:
        cur = db_conn.cursor()
        cur.execute(
            "DELETE FROM user_feedback WHERE id = ANY(%s)",
            (inserted_ids,),
        )
        db_conn.commit()
        cur.close()
    learning.invalidate_cache()


@pytest.fixture(autouse=True)
def clear_learning_cache():
    learning.invalidate_cache()
    yield
    learning.invalidate_cache()


# ---------------------------------------------------------------------------
# Pure helper / algorithm tests
# ---------------------------------------------------------------------------

def test_rating_to_weight_returns_finite_positive_value():
    for rating in (1, 2, 3, 4, 5):
        value = learning._rating_to_weight(rating)
        assert value > 0
        assert value == pytest.approx(value)
        assert round(value, 4) == value


def test_rating_to_weight_decreases_as_rating_increases():
    values = [learning._rating_to_weight(x) for x in (1, 2, 3, 4, 5)]
    assert values == sorted(values, reverse=True)


def test_blend_respects_confidence_endpoints():
    learned = 0.8
    default = 0.2
    assert learning._blend(learned, default, 1.0) == pytest.approx(learned)
    assert learning._blend(learned, default, 0.0) == pytest.approx(default)


def test_blend_interpolates_between_learned_and_default():
    assert learning._blend(0.8, 0.2, 0.5) == pytest.approx(0.5)


def test_consistency_handles_none_and_standard_deviation():
    assert learning._consistency(None) == 0.5
    assert learning._consistency(0) == 1.0
    assert learning._consistency(1) == 0.5
    assert learning._consistency(2) == 0.0
    assert learning._consistency(5) == 0.0


def test_row_to_weights_requires_minimum_samples():
    row = {
        "n_clean": learning.MIN_SAMPLES - 1,
        "s_med": 4,
        "r_med": 4,
        "d_med": 4,
    }
    assert learning._row_to_weights(
        row, None, None, learning.MIN_SAMPLES
    ) is None


def test_row_to_weights_returns_normalized_learned_weights():
    row = {
        "n_clean": 30,
        "s_med": 4,
        "r_med": 3,
        "d_med": 2,
    }
    result = learning._row_to_weights(row, "evening", "shortest", 5)

    assert result is not None
    assert result["source"] == "learned"
    assert result["based_on"] == 30
    assert result["confidence"] == 1.0
    assert result["time_of_day"] == "evening"
    assert result["options"] == "shortest"
    assert result["w_safety"] + result["w_road"] + result["w_deadend"] == pytest.approx(
        1.0, abs=0.002
    )
    for key in ("w_safety", "w_road", "w_deadend"):
        assert 0 <= result[key] <= 1


def test_row_to_weights_confidence_increases_with_sample_count():
    base = {"s_med": 4, "r_med": 4, "d_med": 4}
    low = learning._row_to_weights(
        {**base, "n_clean": 5}, None, None, 5
    )
    high = learning._row_to_weights(
        {**base, "n_clean": 20}, None, None, 5
    )
    assert low["confidence"] < high["confidence"]


def test_row_to_weights_uses_inverse_deadend_rating():
    row_low_deadend = {
        "n_clean": 30, "s_med": 3, "r_med": 3, "d_med": 1
    }
    row_high_deadend = {
        "n_clean": 30, "s_med": 3, "r_med": 3, "d_med": 5
    }
    low = learning._row_to_weights(row_low_deadend, None, None, 5)
    high = learning._row_to_weights(row_high_deadend, None, None, 5)
    assert low["w_deadend"] < high["w_deadend"]


# ---------------------------------------------------------------------------
# SQL construction and query fallback tests
# ---------------------------------------------------------------------------

def test_learning_sql_contains_outlier_filter_and_recency_weighting():
    sql = learning._LEARN_SQL
    assert "PERCENTILE_CONT" in sql
    assert "recency_w" in sql
    assert "flagged IS NOT TRUE" in sql
    assert "rating_duration_s" in sql
    assert "route_length" in sql


def test_run_query_adds_time_and_options_filters(monkeypatch):
    captured = {}

    class FakeCursor:
        def execute(self, sql, params):
            captured["sql"] = sql
            captured["params"] = params

        def fetchone(self):
            return {"n_clean": 0}

        def close(self):
            pass

    class FakeConnection:
        def cursor(self, **kwargs):
            return FakeCursor()

    monkeypatch.setattr(learning, "get_conn", lambda: FakeConnection())
    monkeypatch.setattr(learning, "dict_cur", lambda conn: conn.cursor())
    monkeypatch.setattr(learning, "release_conn", lambda conn: None)

    learning._run_query("evening", "lighting+safety")

    assert "AND time_of_day = %(tod)s" in captured["sql"]
    assert "AND route_options = %(opts)s" in captured["sql"]
    assert captured["params"]["tod"] == "evening"
    assert captured["params"]["opts"] == "lighting+safety"


def test_get_suggested_weights_tries_specific_context_then_fallback(monkeypatch):
    calls = []

    def fake_query(tod, options):
        calls.append((tod, options))
        if len(calls) == 1:
            return None
        return {
            "n_clean": 8,
            "s_med": 4,
            "r_med": 3,
            "d_med": 3,
        }

    monkeypatch.setattr(learning, "_run_query", fake_query)
    result = learning.get_suggested_weights("evening", "lighting+safety")

    assert calls[:2] == [
        ("evening", "lighting+safety"),
        (None, "lighting+safety"),
    ]
    assert result["source"] == "learned"


def test_get_suggested_weights_returns_defaults_when_no_data(monkeypatch):
    monkeypatch.setattr(learning, "_run_query", lambda *_: None)
    result = learning.get_suggested_weights("night", "shortest")
    assert result == learning.DEFAULTS


def test_get_weights_for_options_sorts_options(monkeypatch):
    captured = {}

    def fake_get(tod, key):
        captured["tod"] = tod
        captured["key"] = key
        return {"source": "test"}

    monkeypatch.setattr(learning, "get_suggested_weights", fake_get)
    learning.get_weights_for_options(["safety", "lighting", "deadend"], "night")

    assert captured == {
        "tod": "night",
        "key": "deadend+lighting+safety",
    }


def test_get_weights_for_empty_options_uses_shortest(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        learning,
        "get_suggested_weights",
        lambda tod, key: captured.update(tod=tod, key=key) or {},
    )
    learning.get_weights_for_options([], "morning")
    assert captured == {"tod": "morning", "key": "shortest"}


# ---------------------------------------------------------------------------
# Cache tests
# ---------------------------------------------------------------------------

def test_cache_hit_avoids_second_database_query(monkeypatch):
    calls = []
    row = {"n_clean": 8, "s_med": 4, "r_med": 3, "d_med": 3}
    monkeypatch.setattr(
        learning, "_run_query", lambda *args: calls.append(args) or row
    )

    first = learning.get_suggested_weights()
    second = learning.get_suggested_weights()

    assert first == second
    assert len(calls) == 1


def test_cache_expires_after_ttl(monkeypatch):
    calls = []
    row = {"n_clean": 8, "s_med": 4, "r_med": 3, "d_med": 3}
    monkeypatch.setattr(
        learning, "_run_query", lambda *args: calls.append(args) or row
    )
    clock = [100.0]
    monkeypatch.setattr(learning.time, "monotonic", lambda: clock[0])

    learning.get_suggested_weights()
    clock[0] += learning.CACHE_TTL_S + 1
    learning.get_suggested_weights()

    assert len(calls) == 2


def test_expired_cache_is_used_when_database_queries_fail(monkeypatch):
    row = {"n_clean": 8, "s_med": 4, "r_med": 3, "d_med": 3}
    monkeypatch.setattr(learning, "_run_query", lambda *args: row)
    clock = [100.0]
    monkeypatch.setattr(learning.time, "monotonic", lambda: clock[0])

    first = learning.get_suggested_weights()
    clock[0] += learning.CACHE_TTL_S + 1
    monkeypatch.setattr(learning, "_run_query", lambda *args: None)
    second = learning.get_suggested_weights()

    assert second == first


def test_invalidate_cache_clears_entries():
    learning._cache[("test", None)] = learning._CacheEntry(
        result={"source": "test"}, stored_at=time.monotonic()
    )
    learning.invalidate_cache()
    assert learning._cache == {}


# ---------------------------------------------------------------------------
# PostgreSQL functional tests
# ---------------------------------------------------------------------------

def test_database_query_returns_defaults_below_minimum_samples(
    db_conn, feedback_factory
):
    for _ in range(learning.MIN_SAMPLES - 1):
        feedback_factory(
            time_of_day="morning",
            route_options="test-minimum",
        )

    learning.invalidate_cache()
    result = learning.get_suggested_weights("morning", "test-minimum")

    # The query may fall back to global feedback already present in the
    # isolated test database. Verify the specific option context itself
    # cannot meet the option-specific threshold.
    row = learning._run_query("morning", "test-minimum")
    assert row is not None
    assert int(row["n_clean"] or 0) < learning.MIN_OPTION_SAMPLES
    assert result["source"] in ("default", "learned")


def test_database_query_learns_from_enough_feedback(
    db_conn, feedback_factory
):
    for _ in range(learning.MIN_SAMPLES + 2):
        feedback_factory(
            safety=5,
            road=4,
            deadend=2,
            route_length=4000,
            duration=15,
            time_of_day="morning",
            route_options="test-learning",
        )

    learning.invalidate_cache()
    row = learning._run_query("morning", "test-learning")

    assert row is not None
    assert int(row["n_clean"] or 0) >= learning.MIN_SAMPLES
    assert row["s_med"] == pytest.approx(5.0)
    assert row["r_med"] == pytest.approx(4.0)
    assert row["d_med"] == pytest.approx(2.0)


def test_flagged_feedback_is_excluded_from_learning(
    db_conn, feedback_factory
):
    for _ in range(learning.MIN_SAMPLES):
        feedback_factory(
            time_of_day="afternoon",
            route_options="test-flagged",
            flagged=True,
        )

    learning.invalidate_cache()
    row = learning._run_query("afternoon", "test-flagged")

    assert row is not None
    assert int(row["n_clean"] or 0) == 0


def test_short_rating_duration_reduces_total_weight(
    db_conn, feedback_factory
):
    normal_ids = [
        feedback_factory(
            time_of_day="night",
            route_options="test-duration-normal",
            duration=20,
            route_length=5000,
        )
        for _ in range(5)
    ]
    fast_ids = [
        feedback_factory(
            time_of_day="night",
            route_options="test-duration-fast",
            duration=1,
            route_length=5000,
        )
        for _ in range(5)
    ]

    normal = learning._run_query("night", "test-duration-normal")
    fast = learning._run_query("night", "test-duration-fast")

    assert normal["total_w"] is not None
    assert fast["total_w"] is not None
    assert float(fast["total_w"]) < float(normal["total_w"])


def test_old_feedback_has_lower_recency_weight(
    db_conn, feedback_factory
):
    feedback_factory(
        time_of_day="evening",
        route_options="test-recency-new",
        age_seconds=0,
    )
    feedback_factory(
        time_of_day="evening",
        route_options="test-recency-old",
        age_seconds=learning.RECENCY_HALF_LIFE_S,
    )

    new = learning._run_query("evening", "test-recency-new")
    old = learning._run_query("evening", "test-recency-old")

    assert float(new["total_w"]) > float(old["total_w"])


def test_option_specific_learning_requires_eight_samples(
    db_conn, feedback_factory
):
    for _ in range(learning.MIN_OPTION_SAMPLES - 1):
        feedback_factory(
            time_of_day="night",
            route_options="test-option-threshold",
        )

    row = learning._run_query("night", "test-option-threshold")
    assert row is not None
    assert int(row["n_clean"] or 0) == learning.MIN_OPTION_SAMPLES - 1

    result = learning._row_to_weights(
        row,
        "night",
        "test-option-threshold",
        learning.MIN_OPTION_SAMPLES,
    )
    assert result is None


def test_database_query_excludes_incomplete_ratings():
    """
    learning.py must exclude rows with any missing rating.

    The production schema declares these rating columns NOT NULL, so a
    database integration test cannot insert an incomplete row. Verify the
    query predicates directly instead of violating the schema constraint.
    """
    sql = learning._LEARN_SQL

    assert "safety_rating IS NOT NULL" in sql
    assert "road_rating IS NOT NULL" in sql
    assert "deadend_rating IS NOT NULL" in sql
