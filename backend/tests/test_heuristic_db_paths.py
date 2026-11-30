"""Zone-cache tests for the safety heuristic."""
from unittest.mock import MagicMock, patch
import heuristic


def test_build_zone_index_populates_crime_and_lighting_values():
    conn, cur = MagicMock(), MagicMock()
    cur.fetchall.side_effect = [
        [{"area": "central", "crime_idx": 0.8}],
        [{"area": "central", "lighting_idx": 0.6}],
    ]
    with patch.object(heuristic, "get_conn", return_value=conn), \
         patch.object(heuristic, "dict_cur", return_value=cur), \
         patch("db.release_conn") as release:
        heuristic._zone_cache.clear()
        heuristic.build_zone_index()
    assert heuristic._zone_cache["central"] == {"crime_idx": 0.8, "lighting_idx": 0.6}
    assert cur.execute.call_count == 2
    release.assert_called_once_with(conn)


def test_lookup_zone_returns_nearest_cached_area():
    conn, cur = MagicMock(), MagicMock()
    cur.fetchone.return_value = {"area": "central"}
    heuristic._zone_cache["central"] = {"crime_idx": 0.9, "lighting_idx": 0.2}
    with patch.object(heuristic, "get_conn", return_value=conn), \
         patch.object(heuristic, "dict_cur", return_value=cur), \
         patch("db.release_conn"):
        result = heuristic._lookup_zone(12.9, 77.6)
    assert result == {"crime_idx": 0.9, "lighting_idx": 0.2}


def test_lookup_zone_uses_global_cache_average_when_area_unknown():
    conn, cur = MagicMock(), MagicMock()
    cur.fetchone.return_value = {"area": "unknown"}
    heuristic._zone_cache.clear()
    heuristic._zone_cache.update({
        "a": {"crime_idx": 0.2, "lighting_idx": 0.4},
        "b": {"crime_idx": 0.8, "lighting_idx": 0.6},
    })
    with patch.object(heuristic, "get_conn", return_value=conn), \
         patch.object(heuristic, "dict_cur", return_value=cur), \
         patch("db.release_conn"):
        result = heuristic._lookup_zone(12.9, 77.6)
    assert result == {"crime_idx": 0.5, "lighting_idx": 0.5}


def test_lookup_zone_uses_default_values_when_cache_empty():
    conn, cur = MagicMock(), MagicMock()
    cur.fetchone.return_value = None
    heuristic._zone_cache.clear()
    with patch.object(heuristic, "get_conn", return_value=conn), \
         patch.object(heuristic, "dict_cur", return_value=cur), \
         patch("db.release_conn"):
        result = heuristic._lookup_zone(12.9, 77.6)
    assert result == {"crime_idx": 0.3, "lighting_idx": 0.5}


def test_lookup_zone_releases_connection_even_if_query_fails():
    conn, cur = MagicMock(), MagicMock()
    cur.execute.side_effect = RuntimeError("database down")
    with patch.object(heuristic, "get_conn", return_value=conn), \
         patch.object(heuristic, "dict_cur", return_value=cur), \
         patch("db.release_conn") as release:
        try:
            heuristic._lookup_zone(12.9, 77.6)
            assert False, "expected exception"
        except RuntimeError:
            pass
    release.assert_called_once_with(conn)
