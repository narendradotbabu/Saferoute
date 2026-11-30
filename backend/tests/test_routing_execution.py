"""Execution-path tests for the PostgreSQL/PostGIS routing pipeline.

Database calls are mocked; these tests exercise orchestration, fallback order,
GeoJSON assembly, metrics, and cleanup without requiring a live PostGIS server.
"""
from unittest.mock import MagicMock, patch
import routing


def _fake_db():
    conn = MagicMock(name="connection")
    cur = MagicMock(name="cursor")
    conn.cursor.return_value = cur
    return conn, cur


def _patch_route_setup(monkeypatch, conn, cur, *, src=101, dst=202):
    monkeypatch.setattr(routing, "get_conn", lambda: conn)
    monkeypatch.setattr(routing, "release_conn", lambda c: None)
    monkeypatch.setattr(routing, "_snap_node", MagicMock(side_effect=[src, dst]))
    monkeypatch.setattr(routing, "_get_node_coords",
                        MagicMock(side_effect=[(12.9, 77.6), (13.0, 77.7)]))
    monkeypatch.setattr(routing, "heuristic", lambda **kwargs: 1.25)
    monkeypatch.setattr(routing, "build_cost_sql", lambda *args: "SELECT 1 AS id, 1 AS cost")
    monkeypatch.setattr(routing, "_check_edge_count", lambda *args: 100)


def test_snap_node_returns_id_and_uses_lon_lat_parameters():
    cur = MagicMock()
    cur.fetchone.return_value = {"id": 77}
    assert routing._snap_node(cur, 77.6, 12.9) == 77
    assert cur.execute.call_args.args[1] == (77.6, 12.9)


def test_snap_node_returns_none_when_no_vertex_found():
    cur = MagicMock()
    cur.fetchone.return_value = None
    assert routing._snap_node(cur, 77.6, 12.9) is None


def test_get_node_coords_returns_lat_lon_tuple():
    cur = MagicMock()
    cur.fetchone.return_value = {"lat": 12.9, "lon": 77.6}
    assert routing._get_node_coords(cur, 77) == (12.9, 77.6)


def test_get_node_coords_returns_none_for_unknown_node():
    cur = MagicMock()
    cur.fetchone.return_value = None
    assert routing._get_node_coords(cur, 77) is None


def test_edge_count_returns_count():
    cur = MagicMock()
    cur.fetchone.return_value = {"n": 321}
    assert routing._check_edge_count(cur, MagicMock(), "SELECT 1") == 321


def test_edge_count_rolls_back_and_returns_negative_one_on_error():
    cur = MagicMock()
    cur.execute.side_effect = RuntimeError("bad SQL")
    conn = MagicMock()
    assert routing._check_edge_count(cur, conn, "SELECT broken") == -1
    conn.rollback.assert_called_once()


def test_astar_returns_edges_and_passes_directed_flag():
    cur = MagicMock()
    cur.fetchall.return_value = [{"edge": 9}]
    result = routing._astar_edges(cur, "SELECT 1", 10, 20, 1.2, True)
    assert result == [{"edge": 9}]
    sql = cur.execute.call_args.args[0]
    assert "directed := true" in sql
    assert cur.execute.call_args.args[1] == (10, 20, 1.2)


def test_astar_failure_rolls_back_and_returns_empty_list():
    cur = MagicMock()
    cur.execute.side_effect = RuntimeError("A* unavailable")
    assert routing._astar_edges(cur, "SELECT 1", 10, 20, 1.0, False) == []
    cur.connection.rollback.assert_called_once()


def test_dijkstra_returns_edges():
    cur = MagicMock()
    cur.fetchall.return_value = [{"edge": 5}, {"edge": 6}]
    assert routing._dijkstra_edges(cur, 10, 20) == [{"edge": 5}, {"edge": 6}]
    assert "pgr_dijkstra" in cur.execute.call_args.args[0]


def test_dijkstra_failure_rolls_back_and_returns_empty_list():
    cur = MagicMock()
    cur.execute.side_effect = RuntimeError("Dijkstra unavailable")
    assert routing._dijkstra_edges(cur, 10, 20) == []
    cur.connection.rollback.assert_called_once()


def test_geometry_returns_row_for_selected_edges():
    cur = MagicMock()
    expected = {"geometry": '{"type":"LineString","coordinates":[[77.6,12.9]]}',
                "total_length": 1000, "avg_safety": 0.25}
    cur.fetchone.return_value = expected
    assert routing._geometry_for_edges(cur, [1, 2]) == expected
    assert cur.execute.call_args.args[1] == ([1, 2], [1, 2])


def test_geometry_short_circuits_empty_edge_list():
    cur = MagicMock()
    assert routing._geometry_for_edges(cur, []) is None
    cur.execute.assert_not_called()


def test_geometry_error_rolls_back_and_returns_none():
    cur = MagicMock()
    cur.execute.side_effect = RuntimeError("geometry query failed")
    assert routing._geometry_for_edges(cur, [1]) is None
    cur.connection.rollback.assert_called_once()


def test_compute_route_returns_geojson_and_calculated_metrics(monkeypatch):
    conn, cur = _fake_db()
    _patch_route_setup(monkeypatch, conn, cur)
    monkeypatch.setattr(routing, "_astar_edges", lambda *args: [{"edge": 11}, {"edge": 12}])
    monkeypatch.setattr(routing, "_geometry_for_edges", lambda *args: {
        "geometry": '{"type":"LineString","coordinates":[[77.6,12.9],[77.7,13.0]]}',
        "total_length": 1500.0,
        "avg_safety": 0.2,
    })

    result = routing.compute_route(77.6, 12.9, 77.7, 13.0, mode="safe")

    props = result["features"][0]["properties"]
    assert result["type"] == "FeatureCollection"
    assert result["features"][0]["geometry"]["type"] == "LineString"
    assert props["distance_km"] == 1.5
    assert props["eta_min"] == 3.0
    assert props["safety_pct"] == 80.0
    assert props["mode"] == "safe"
    assert props["factor"] == 1.25
    cur.close.assert_called_once()


def test_compute_route_clamps_heuristic_factor(monkeypatch):
    conn, cur = _fake_db()
    _patch_route_setup(monkeypatch, conn, cur)
    monkeypatch.setattr(routing, "heuristic", lambda **kwargs: 99)
    monkeypatch.setattr(routing, "_astar_edges", lambda *args: [{"edge": 1}])
    monkeypatch.setattr(routing, "_geometry_for_edges", lambda *args: {
        "geometry": '{"type":"LineString","coordinates":[]}',
        "total_length": 0, "avg_safety": 0,
    })
    result = routing.compute_route(77.6, 12.9, 77.7, 13.0)
    assert result["features"][0]["properties"]["factor"] == 2.0


def test_compute_route_stops_when_either_endpoint_cannot_snap(monkeypatch):
    conn, cur = _fake_db()
    _patch_route_setup(monkeypatch, conn, cur)
    routing._snap_node.side_effect = [None, 202]
    with patch.object(routing, "_astar_edges") as astar:
        result = routing.compute_route(77.6, 12.9, 77.7, 13.0)
    assert result is None
    astar.assert_not_called()
    cur.close.assert_called_once()


def test_compute_route_uses_coordinate_fallback_when_node_geometry_missing(monkeypatch):
    conn, cur = _fake_db()
    _patch_route_setup(monkeypatch, conn, cur)
    routing._get_node_coords.side_effect = [None, None]
    captured = {}
    def capture_heuristic(**kwargs):
        captured.update(kwargs)
        return 1.0
    monkeypatch.setattr(routing, "heuristic", capture_heuristic)
    monkeypatch.setattr(routing, "_astar_edges", lambda *args: [{"edge": 1}])
    monkeypatch.setattr(routing, "_geometry_for_edges", lambda *args: {
        "geometry": '{"type":"LineString","coordinates":[]}',
        "total_length": 500, "avg_safety": None,
    })
    result = routing.compute_route(77.6, 12.9, 77.7, 13.0)
    assert result is not None
    assert captured["node_lat"] == 12.9
    assert captured["node_lon"] == 77.6
    assert captured["goal_lat"] == 13.0
    assert captured["goal_lon"] == 77.7
    assert result["features"][0]["properties"]["safety_pct"] == 100.0


def test_compute_route_falls_back_from_directed_astar_to_undirected(monkeypatch):
    conn, cur = _fake_db()
    _patch_route_setup(monkeypatch, conn, cur)
    calls = []
    def astar(*args):
        calls.append(args[-1])
        return [] if len(calls) == 1 else [{"edge": 3}]
    monkeypatch.setattr(routing, "_astar_edges", astar)
    monkeypatch.setattr(routing, "_geometry_for_edges", lambda *args: {
        "geometry": '{"type":"LineString","coordinates":[]}',
        "total_length": 100, "avg_safety": 0.5,
    })
    assert routing.compute_route(77.6, 12.9, 77.7, 13.0) is not None
    assert calls == [True, False]


def test_compute_route_falls_back_to_dijkstra_after_both_astar_attempts(monkeypatch):
    conn, cur = _fake_db()
    _patch_route_setup(monkeypatch, conn, cur)
    monkeypatch.setattr(routing, "_astar_edges", lambda *args: [])
    with patch.object(routing, "_dijkstra_edges", return_value=[{"edge": 8}]) as dijkstra:
        monkeypatch.setattr(routing, "_geometry_for_edges", lambda *args: {
            "geometry": '{"type":"LineString","coordinates":[]}',
            "total_length": 200, "avg_safety": 0.5,
        })
        result = routing.compute_route(77.6, 12.9, 77.7, 13.0)
    assert result is not None
    dijkstra.assert_called_once_with(cur, 101, 202)


def test_compute_route_returns_none_when_all_routing_algorithms_fail(monkeypatch):
    conn, cur = _fake_db()
    _patch_route_setup(monkeypatch, conn, cur)
    monkeypatch.setattr(routing, "_astar_edges", lambda *args: [])
    monkeypatch.setattr(routing, "_dijkstra_edges", lambda *args: [])
    with patch.object(routing, "_geometry_for_edges") as geometry:
        assert routing.compute_route(77.6, 12.9, 77.7, 13.0) is None
    geometry.assert_not_called()


def test_compute_route_returns_none_when_edges_have_no_valid_ids(monkeypatch):
    conn, cur = _fake_db()
    _patch_route_setup(monkeypatch, conn, cur)
    monkeypatch.setattr(routing, "_astar_edges", lambda *args: [{"edge": None}])
    with patch.object(routing, "_geometry_for_edges") as geometry:
        assert routing.compute_route(77.6, 12.9, 77.7, 13.0) is None
    geometry.assert_not_called()


def test_compute_route_returns_none_when_geometry_is_missing(monkeypatch):
    conn, cur = _fake_db()
    _patch_route_setup(monkeypatch, conn, cur)
    monkeypatch.setattr(routing, "_astar_edges", lambda *args: [{"edge": 1}])
    monkeypatch.setattr(routing, "_geometry_for_edges", lambda *args: None)
    assert routing.compute_route(77.6, 12.9, 77.7, 13.0) is None


def test_compute_route_rolls_back_on_unexpected_exception(monkeypatch):
    conn, cur = _fake_db()
    _patch_route_setup(monkeypatch, conn, cur)
    monkeypatch.setattr(routing, "build_cost_sql",
                        lambda *args: (_ for _ in ()).throw(RuntimeError("cost builder failed")))
    assert routing.compute_route(77.6, 12.9, 77.7, 13.0) is None
    conn.rollback.assert_called_once()
    cur.close.assert_called_once()
