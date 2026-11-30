"""
Functional tests for cache_refresh.py.

Run from backend/:
    pytest -v -s test_cache_refresh_functional.py

These tests isolate database operations with mocks. They verify SQL issued,
transaction handling, cleanup, generated view definitions, and scheduler
startup without refreshing a real database or starting a persistent thread.
"""

import threading
from unittest.mock import MagicMock, call

import pytest

import cache_refresh


@pytest.fixture
def fake_db(monkeypatch):
    conn = MagicMock(name="connection")
    cur = MagicMock(name="cursor")
    conn.cursor.return_value = cur

    get_conn = MagicMock(return_value=conn)
    release_conn = MagicMock()

    monkeypatch.setattr(cache_refresh, "get_conn", get_conn)
    monkeypatch.setattr(cache_refresh, "release_conn", release_conn)

    return {
        "conn": conn,
        "cur": cur,
        "get_conn": get_conn,
        "release_conn": release_conn,
    }


# ---------------------------------------------------------------------------
# Dynamic materialized-view refresh
# ---------------------------------------------------------------------------

def test_refresh_dynamic_views_executes_both_concurrent_refreshes(fake_db):
    assert cache_refresh.refresh_dynamic_views() is True

    fake_db["cur"].execute.assert_has_calls([
        call("REFRESH MATERIALIZED VIEW CONCURRENTLY mv_report_agg;"),
        call("REFRESH MATERIALIZED VIEW CONCURRENTLY mv_news_agg;"),
    ])
    assert fake_db["cur"].execute.call_count == 2
    fake_db["conn"].commit.assert_called_once()
    fake_db["conn"].rollback.assert_not_called()
    fake_db["cur"].close.assert_called_once()
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])


def test_dynamic_refresh_acquires_connection_once(fake_db):
    cache_refresh.refresh_dynamic_views()
    fake_db["get_conn"].assert_called_once_with()


def test_dynamic_refresh_returns_false_when_connection_fails(fake_db):
    fake_db["get_conn"].side_effect = RuntimeError("database unavailable")

    assert cache_refresh.refresh_dynamic_views() is False
    fake_db["conn"].commit.assert_not_called()
    fake_db["release_conn"].assert_called_once_with(None)


def test_dynamic_refresh_rolls_back_when_first_refresh_fails(fake_db):
    fake_db["cur"].execute.side_effect = RuntimeError("refresh failed")

    assert cache_refresh.refresh_dynamic_views() is False
    fake_db["conn"].rollback.assert_called_once()
    fake_db["conn"].commit.assert_not_called()
    fake_db["cur"].close.assert_not_called()
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])


def test_dynamic_refresh_rolls_back_when_second_refresh_fails(fake_db):
    fake_db["cur"].execute.side_effect = [None, RuntimeError("news refresh failed")]

    assert cache_refresh.refresh_dynamic_views() is False
    assert fake_db["cur"].execute.call_count == 2
    fake_db["conn"].rollback.assert_called_once()
    fake_db["conn"].commit.assert_not_called()
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])


def test_dynamic_refresh_does_not_report_success_before_commit(fake_db):
    fake_db["conn"].commit.side_effect = RuntimeError("commit failed")

    assert cache_refresh.refresh_dynamic_views() is False
    fake_db["conn"].rollback.assert_called_once()
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])


# ---------------------------------------------------------------------------
# Static materialized-view refresh
# ---------------------------------------------------------------------------

def test_refresh_static_views_executes_only_static_views(fake_db):
    assert cache_refresh.refresh_static_views() is True

    fake_db["cur"].execute.assert_has_calls([
        call("REFRESH MATERIALIZED VIEW CONCURRENTLY mv_dead_end_nodes;"),
        call("REFRESH MATERIALIZED VIEW CONCURRENTLY mv_crime_agg;"),
    ])
    assert fake_db["cur"].execute.call_count == 2
    fake_db["conn"].commit.assert_called_once()
    fake_db["conn"].rollback.assert_not_called()
    fake_db["cur"].close.assert_called_once()
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])


def test_static_refresh_does_not_refresh_dynamic_views(fake_db):
    cache_refresh.refresh_static_views()

    sql = " ".join(str(c.args[0]) for c in fake_db["cur"].execute.call_args_list)
    assert "mv_report_agg" not in sql
    assert "mv_news_agg" not in sql


def test_static_refresh_returns_false_when_connection_fails(fake_db):
    fake_db["get_conn"].side_effect = RuntimeError("connection refused")

    assert cache_refresh.refresh_static_views() is False
    fake_db["release_conn"].assert_called_once_with(None)


def test_static_refresh_rolls_back_and_releases_on_query_failure(fake_db):
    fake_db["cur"].execute.side_effect = RuntimeError("static refresh failed")

    assert cache_refresh.refresh_static_views() is False
    fake_db["conn"].rollback.assert_called_once()
    fake_db["conn"].commit.assert_not_called()
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])


# ---------------------------------------------------------------------------
# Dynamic view-definition rebuild
# ---------------------------------------------------------------------------

def test_rebuild_uses_cost_engine_case_helpers_and_half_lives(fake_db, monkeypatch):
    monkeypatch.setattr(cache_refresh, "_report_category_case", lambda: "REPORT_CATEGORY_CASE")
    monkeypatch.setattr(cache_refresh, "_report_severity_case", lambda: "REPORT_SEVERITY_CASE")
    monkeypatch.setattr(cache_refresh, "_news_severity_case", lambda: "NEWS_SEVERITY_CASE")
    monkeypatch.setattr(cache_refresh, "REPORT_HALF_LIFE_S", 12345)
    monkeypatch.setattr(cache_refresh, "NEWS_HALF_LIFE_S", 6789)

    assert cache_refresh.rebuild_dynamic_view_definitions() is True

    sql_calls = [c.args[0] for c in fake_db["cur"].execute.call_args_list]
    assert len(sql_calls) == 2

    report_sql, news_sql = sql_calls
    assert "DROP MATERIALIZED VIEW IF EXISTS mv_report_agg" in report_sql
    assert "CREATE MATERIALIZED VIEW mv_report_agg" in report_sql
    assert "REPORT_CATEGORY_CASE" in report_sql
    assert "REPORT_SEVERITY_CASE" in report_sql
    assert "12345.0" in report_sql
    assert "idx_mv_report_agg" in report_sql

    assert "DROP MATERIALIZED VIEW IF EXISTS mv_news_agg" in news_sql
    assert "CREATE MATERIALIZED VIEW mv_news_agg" in news_sql
    assert "NEWS_SEVERITY_CASE" in news_sql
    assert "6789.0" in news_sql
    assert "idx_mv_news_agg" in news_sql

    fake_db["conn"].commit.assert_called_once()
    fake_db["conn"].rollback.assert_not_called()
    fake_db["cur"].close.assert_called_once()
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])


def test_rebuild_report_definition_contains_expected_filters(fake_db):
    assert cache_refresh.rebuild_dynamic_view_definitions() is True
    report_sql = fake_db["cur"].execute.call_args_list[0].args[0]

    assert "road_id IS NOT NULL" in report_sql
    assert "status IN ('pending', 'verified')" in report_sql
    assert "GROUP BY road_id" in report_sql
    assert "road_w" in report_sql
    assert "safety_w" in report_sql
    assert "deadend_w" in report_sql


def test_rebuild_news_definition_contains_expected_filters(fake_db):
    assert cache_refresh.rebuild_dynamic_view_definitions() is True
    news_sql = fake_db["cur"].execute.call_args_list[1].args[0]

    assert "road_id IS NOT NULL" in news_sql
    assert "status = 'active'" in news_sql
    assert "COALESCE(published_at, fetched_at)" in news_sql
    assert "GROUP BY road_id" in news_sql
    assert "SUM(w) AS news_w" in news_sql


def test_rebuild_returns_false_and_rolls_back_if_first_definition_fails(fake_db):
    fake_db["cur"].execute.side_effect = RuntimeError("DDL failed")

    assert cache_refresh.rebuild_dynamic_view_definitions() is False
    fake_db["conn"].rollback.assert_called_once()
    fake_db["conn"].commit.assert_not_called()
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])


def test_rebuild_returns_false_and_rolls_back_if_second_definition_fails(fake_db):
    fake_db["cur"].execute.side_effect = [None, RuntimeError("news DDL failed")]

    assert cache_refresh.rebuild_dynamic_view_definitions() is False
    assert fake_db["cur"].execute.call_count == 2
    fake_db["conn"].rollback.assert_called_once()
    fake_db["conn"].commit.assert_not_called()
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])


def test_rebuild_returns_false_when_connection_cannot_be_acquired(fake_db):
    fake_db["get_conn"].side_effect = RuntimeError("database unavailable")

    assert cache_refresh.rebuild_dynamic_view_definitions() is False
    fake_db["release_conn"].assert_called_once_with(None)


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_scheduler_state():
    old_value = cache_refresh._scheduler_started
    cache_refresh._scheduler_started = False
    yield
    cache_refresh._scheduler_started = old_value


def test_scheduler_starts_daemon_thread(monkeypatch):
    thread = MagicMock()
    thread.start = MagicMock()
    thread_factory = MagicMock(return_value=thread)
    monkeypatch.setattr(cache_refresh.threading, "Thread", thread_factory)

    cache_refresh.start_cache_refresh_scheduler(interval_min=7)

    thread_factory.assert_called_once()
    kwargs = thread_factory.call_args.kwargs
    assert kwargs["target"] is cache_refresh._refresh_loop
    assert kwargs["args"] == (420,)
    assert kwargs["daemon"] is True
    thread.start.assert_called_once()
    assert cache_refresh._scheduler_started is True


def test_scheduler_is_idempotent(monkeypatch):
    thread_factory = MagicMock()
    monkeypatch.setattr(cache_refresh.threading, "Thread", thread_factory)

    cache_refresh.start_cache_refresh_scheduler(interval_min=5)
    cache_refresh.start_cache_refresh_scheduler(interval_min=10)

    thread_factory.assert_called_once()


def test_scheduler_sets_started_only_after_thread_start(monkeypatch):
    thread = MagicMock()
    thread.start.side_effect = RuntimeError("thread cannot start")
    monkeypatch.setattr(cache_refresh.threading, "Thread", MagicMock(return_value=thread))

    with pytest.raises(RuntimeError, match="thread cannot start"):
        cache_refresh.start_cache_refresh_scheduler()

    assert cache_refresh._scheduler_started is False


def test_refresh_loop_sleeps_then_refreshes(monkeypatch):
    events = []

    class StopLoop(Exception):
        pass

    def fake_sleep(seconds):
        events.append(("sleep", seconds))
        raise StopLoop

    def fake_refresh():
        events.append(("refresh", None))
        return True

    monkeypatch.setattr(cache_refresh.time, "sleep", fake_sleep)
    monkeypatch.setattr(cache_refresh, "refresh_dynamic_views", fake_refresh)

    with pytest.raises(StopLoop):
        cache_refresh._refresh_loop(300)

    # The loop refreshes after sleeping; the first sleep interrupts it.
    assert events == [("sleep", 300)]


def test_refresh_loop_refreshes_after_sleep(monkeypatch):
    events = []
    calls = {"count": 0}

    class StopLoop(Exception):
        pass

    def fake_sleep(seconds):
        events.append(("sleep", seconds))
        calls["count"] += 1
        if calls["count"] == 2:
            raise StopLoop

    def fake_refresh():
        events.append(("refresh", None))
        return True

    monkeypatch.setattr(cache_refresh.time, "sleep", fake_sleep)
    monkeypatch.setattr(cache_refresh, "refresh_dynamic_views", fake_refresh)

    with pytest.raises(StopLoop):
        cache_refresh._refresh_loop(60)

    assert events == [
        ("sleep", 60),
        ("refresh", None),
        ("sleep", 60),
    ]


# ---------------------------------------------------------------------------
# Resource-release and transaction contract checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "operation",
    [
        cache_refresh.refresh_dynamic_views,
        cache_refresh.refresh_static_views,
        cache_refresh.rebuild_dynamic_view_definitions,
    ],
)
def test_each_database_operation_releases_connection_on_success(fake_db, operation):
    assert operation() is True
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])


@pytest.mark.parametrize(
    "operation",
    [
        cache_refresh.refresh_dynamic_views,
        cache_refresh.refresh_static_views,
        cache_refresh.rebuild_dynamic_view_definitions,
    ],
)
def test_each_database_operation_rolls_back_and_releases_on_execute_failure(
    fake_db, operation
):
    fake_db["cur"].execute.side_effect = RuntimeError("simulated SQL error")

    assert operation() is False
    fake_db["conn"].rollback.assert_called_once()
    fake_db["conn"].commit.assert_not_called()
    fake_db["release_conn"].assert_called_once_with(fake_db["conn"])
