"""Cache definition and scheduler tests."""
from unittest.mock import MagicMock, patch
import cache_refresh


def test_rebuild_dynamic_view_definitions_commits_both_definitions():
    conn, cur = MagicMock(), MagicMock()
    conn.cursor.return_value = cur
    with patch.object(cache_refresh, "get_conn", return_value=conn), \
         patch.object(cache_refresh, "release_conn"):
        assert cache_refresh.rebuild_dynamic_view_definitions() is True
    assert cur.execute.call_count == 2
    assert "mv_report_agg" in cur.execute.call_args_list[0].args[0]
    assert "mv_news_agg" in cur.execute.call_args_list[1].args[0]
    conn.commit.assert_called_once()


def test_rebuild_dynamic_view_definitions_rolls_back_on_failure():
    conn, cur = MagicMock(), MagicMock()
    conn.cursor.return_value = cur
    cur.execute.side_effect = RuntimeError("DDL denied")
    with patch.object(cache_refresh, "get_conn", return_value=conn), \
         patch.object(cache_refresh, "release_conn"):
        assert cache_refresh.rebuild_dynamic_view_definitions() is False
    conn.rollback.assert_called_once()


def test_scheduler_starts_only_once(monkeypatch):
    monkeypatch.setattr(cache_refresh, "_scheduler_started", False)
    thread = MagicMock()
    with patch.object(cache_refresh.threading, "Thread", return_value=thread) as factory:
        cache_refresh.start_cache_refresh_scheduler(interval_min=3)
        cache_refresh.start_cache_refresh_scheduler(interval_min=3)
    factory.assert_called_once()
    assert factory.call_args.kwargs["daemon"] is True
    thread.start.assert_called_once()
    assert cache_refresh._scheduler_started is True


def test_refresh_loop_sleeps_then_refreshes_once():
    with patch.object(cache_refresh.time, "sleep") as sleep, \
         patch.object(cache_refresh, "refresh_dynamic_views") as refresh:
        # Stop the intentional infinite loop after its first refresh.
        sleep.side_effect = [None, KeyboardInterrupt]
        try:
            cache_refresh._refresh_loop(30)
        except KeyboardInterrupt:
            pass
    sleep.assert_called_with(30)
    refresh.assert_called_once()
