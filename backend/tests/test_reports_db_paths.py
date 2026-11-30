"""Database collaborator tests for community report query behavior."""
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
import reports


def test_create_report_inserts_snapped_report_and_refreshes_cache():
    conn, cur = MagicMock(), MagicMock()
    conn.cursor.return_value = cur
    cur.fetchone.return_value = {"id": 17, "reported_at": datetime(2026, 11, 3, tzinfo=timezone.utc)}
    with patch.object(reports, "get_conn", return_value=conn), \
         patch.object(reports, "dict_cur", return_value=cur), \
         patch.object(reports, "_snap_nearest_road", return_value=(88, 8.2)), \
         patch.object(reports, "refresh_dynamic_views") as refresh, \
         patch.object(reports, "release_conn"):
        result = reports.create_report(latitude="12.9", longitude="77.6",
            issue_type=" POTHOLE ", severity="HIGH", description="  bad road  ",
            session_id="s1", device_type="mobile")
    assert result["id"] == 17
    assert result["road_id"] == 88
    assert result["snapped_to_road"] is True
    assert result["distance_to_road_m"] == 8.2
    conn.commit.assert_called_once()
    refresh.assert_called_once()
    params = cur.execute.call_args.args[1]
    assert params[4:6] == ("pothole", "high")
    assert params[6] == "bad road"


def test_create_report_far_from_road_does_not_refresh_cache():
    conn, cur = MagicMock(), MagicMock()
    conn.cursor.return_value = cur
    cur.fetchone.return_value = {"id": 18, "reported_at": datetime(2026, 11, 3, tzinfo=timezone.utc)}
    with patch.object(reports, "get_conn", return_value=conn), \
         patch.object(reports, "dict_cur", return_value=cur), \
         patch.object(reports, "_snap_nearest_road",
                      return_value=(None, reports.SNAP_MAX_DISTANCE_M + 5)), \
         patch.object(reports, "refresh_dynamic_views") as refresh, \
         patch.object(reports, "release_conn"):
        result = reports.create_report(latitude=12.9, longitude=77.6, issue_type="pothole")
    assert result["snapped_to_road"] is False
    assert result["road_id"] is None
    refresh.assert_not_called()


def test_create_report_rolls_back_on_insert_failure():
    conn, cur = MagicMock(), MagicMock()
    conn.cursor.return_value = cur
    # _snap_nearest_road is mocked, so create_report executes only the INSERT.
    cur.execute.side_effect = RuntimeError("insert failed")
    with patch.object(reports, "get_conn", return_value=conn), \
         patch.object(reports, "dict_cur", return_value=cur), \
         patch.object(reports, "_snap_nearest_road", return_value=(2, 3.0)), \
         patch.object(reports, "refresh_dynamic_views"), \
         patch.object(reports, "release_conn"):
        try:
            reports.create_report(latitude=12.9, longitude=77.6, issue_type="pothole")
            assert False, "expected database exception"
        except RuntimeError as exc:
            assert "insert failed" in str(exc)
    conn.rollback.assert_called_once()


def test_reports_near_coords_builds_linestring_and_filters_valid_types():
    conn, cur = MagicMock(), MagicMock()
    cur.fetchall.return_value = []
    with patch.object(reports, "get_conn", return_value=conn), \
         patch.object(reports, "dict_cur", return_value=cur), \
         patch.object(reports, "release_conn"):
        assert reports.reports_near_coords([[12.9, 77.6], [13.0, 77.7]],
            radius_m=90, issue_types=["pothole", "unknown"], limit=20) == []
    params = cur.execute.call_args.args[1]
    assert params == ["LINESTRING(77.6 12.9,77.7 13.0)", 90, ["pothole"], 20]
    assert "ur.issue_type = ANY(%s)" in cur.execute.call_args.args[0]


def test_reports_near_coords_ignores_filter_if_no_valid_types():
    conn, cur = MagicMock(), MagicMock()
    cur.fetchall.return_value = []
    with patch.object(reports, "get_conn", return_value=conn), \
         patch.object(reports, "dict_cur", return_value=cur), \
         patch.object(reports, "release_conn"):
        reports.reports_near_coords([[12.9, 77.6]], issue_types=["invalid"])
    assert "ur.issue_type = ANY(%s)" not in cur.execute.call_args.args[0]


def test_reports_nearby_builds_point_query_and_filter():
    conn, cur = MagicMock(), MagicMock()
    cur.fetchall.return_value = []
    with patch.object(reports, "get_conn", return_value=conn), \
         patch.object(reports, "dict_cur", return_value=cur), \
         patch.object(reports, "release_conn"):
        assert reports.reports_nearby(12.9, 77.6, radius_m=250,
                                      issue_types=["lighting"], limit=10) == []
    params = cur.execute.call_args.args[1]
    assert params == [77.6, 12.9, 250, ["lighting"], 10]
    assert "issue_type = ANY(%s)" in cur.execute.call_args.args[0]


def test_reports_nearby_releases_connection_when_query_fails():
    conn, cur = MagicMock(), MagicMock()
    cur.execute.side_effect = RuntimeError("query failed")
    with patch.object(reports, "get_conn", return_value=conn), \
         patch.object(reports, "dict_cur", return_value=cur), \
         patch.object(reports, "release_conn") as release:
        try:
            reports.reports_nearby(12.9, 77.6)
            assert False, "expected database exception"
        except RuntimeError:
            pass
    release.assert_called_once_with(conn)
