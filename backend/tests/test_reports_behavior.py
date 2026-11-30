"""Validation, snapping boundary and serialization tests for community reports."""
from datetime import datetime, timezone
import pytest
import reports


class FakeCursor:
    def __init__(self, row):
        self.row = row
        self.last_sql = None
        self.last_params = None
    def execute(self, sql, params):
        self.last_sql, self.last_params = sql, params
    def fetchone(self):
        return self.row


@pytest.mark.parametrize("issue_type", ["", "not-a-real-issue", None])
def test_create_report_rejects_unknown_issue_type_without_db(issue_type):
    with pytest.raises(ValueError, match="issue_type"):
        reports.create_report(latitude=12.9, longitude=77.6, issue_type=issue_type)


def test_create_report_rejects_invalid_severity_without_db():
    with pytest.raises(ValueError, match="severity"):
        reports.create_report(latitude=12.9, longitude=77.6,
                              issue_type="pothole", severity="urgent")


@pytest.mark.parametrize("lat,lon", [(91, 77), (-91, 77), (12, 181), (12, -181)])
def test_create_report_rejects_out_of_range_coordinates(lat, lon):
    with pytest.raises(ValueError, match="out of range"):
        reports.create_report(latitude=lat, longitude=lon, issue_type="pothole")


def test_create_report_rejects_non_numeric_coordinates():
    with pytest.raises(ValueError, match="numeric"):
        reports.create_report(latitude="north", longitude=77.6, issue_type="pothole")


def test_snap_nearest_road_returns_road_inside_threshold():
    cur = FakeCursor({"road_id": 42, "distance_m": 12.4})
    assert reports._snap_nearest_road(cur, 77.6, 12.9) == (42, 12.4)
    assert cur.last_params == (77.6, 12.9, 77.6, 12.9)


def test_snap_nearest_road_keeps_far_report_but_does_not_snap():
    cur = FakeCursor({"road_id": 42, "distance_m": reports.SNAP_MAX_DISTANCE_M + 1})
    road_id, distance = reports._snap_nearest_road(cur, 77.6, 12.9)
    assert road_id is None
    assert distance == reports.SNAP_MAX_DISTANCE_M + 1


def test_snap_nearest_road_handles_empty_network():
    assert reports._snap_nearest_road(FakeCursor(None), 77.6, 12.9) == (None, None)


def test_serialize_converts_timestamp_and_preserves_report_fields():
    timestamp = datetime(2026, 11, 3, 8, 0, tzinfo=timezone.utc)
    result = reports._serialize({
        "id": 7, "latitude": 12.9, "longitude": 77.6,
        "issue_type": "lighting", "severity": "high",
        "description": "Streetlight out", "status": "verified",
        "reported_at": timestamp,
    })
    assert result["id"] == 7
    assert result["lat"] == 12.9 and result["lon"] == 77.6
    assert result["reported_at"] == timestamp.isoformat()


def test_reports_near_coords_short_circuits_empty_coordinates():
    assert reports.reports_near_coords([]) == []
