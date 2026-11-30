"""Cache refresh failure paths must not take down the API process."""
from unittest.mock import MagicMock, patch
import cache_refresh


def test_dynamic_refresh_commits_and_returns_true():
    conn = MagicMock()
    with patch.object(cache_refresh, "get_conn", return_value=conn):
        assert cache_refresh.refresh_dynamic_views() is True
    assert conn.cursor.return_value.execute.call_count == 2
    conn.commit.assert_called_once()


def test_dynamic_refresh_rolls_back_and_returns_false_on_database_error():
    conn = MagicMock()
    conn.cursor.return_value.execute.side_effect = RuntimeError("view unavailable")
    with patch.object(cache_refresh, "get_conn", return_value=conn):
        with patch.object(cache_refresh, "release_conn") as release:
            assert cache_refresh.refresh_dynamic_views() is False
    conn.rollback.assert_called_once()
    release.assert_called_once_with(conn)


def test_static_refresh_rolls_back_on_failure():
    conn = MagicMock()
    conn.cursor.return_value.execute.side_effect = RuntimeError("permission denied")
    with patch.object(cache_refresh, "get_conn", return_value=conn):
        assert cache_refresh.refresh_static_views() is False
    conn.rollback.assert_called_once()
