"""
Functional/integration tests for reports.py.

Run only against the isolated saferoute_test database:
    export SAFEROUTE_TEST_DB=saferoute_test
    export SAFEROUTE_DB_HOST=localhost
    export SAFEROUTE_DB_PORT=5432
    export SAFEROUTE_DB_USER=chandu
    export SAFEROUTE_DB_PASSWORD='...'
    export SAFEROUTE_REPORTS_FUNCTIONAL=1
    pytest -v -s test_reports_functional.py

The tests perform real INSERT/SELECT/UPDATE/DELETE operations in user_reports.
Every inserted report is tracked and deleted during fixture teardown.
The dynamic-view refresh is monkeypatched so tests do not rebuild production-sized
materialized views; the test verifies that the refresh hook is requested.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import pytest
from dotenv import load_dotenv

load_dotenv()

# Configure db.py BEFORE importing reports.py, because db.py reads DB_* at import.
TEST_DB = os.getenv("SAFEROUTE_TEST_DB", "saferoute_test")
DB_HOST = os.getenv("SAFEROUTE_DB_HOST", "127.0.0.1")
DB_PORT = os.getenv("SAFEROUTE_DB_PORT", "5432")
DB_USER = os.getenv("SAFEROUTE_DB_USER", "chandu")
DB_PASSWORD = os.getenv("SAFEROUTE_DB_PASSWORD")

if os.getenv("SAFEROUTE_REPORTS_FUNCTIONAL") != "1":
    pytest.skip(
        "Set SAFEROUTE_REPORTS_FUNCTIONAL=1 to run real database write tests",
        allow_module_level=True,
    )

if not DB_PASSWORD:
    pytest.skip(
        "Set SAFEROUTE_DB_PASSWORD to the isolated test database password",
        allow_module_level=True,
    )

os.environ["DB_NAME"] = TEST_DB
os.environ["DB_HOST"] = DB_HOST
os.environ["DB_PORT"] = DB_PORT
os.environ["DB_USER"] = DB_USER
os.environ["DB_PASSWORD"] = DB_PASSWORD

import psycopg2  # noqa: E402
from db import get_conn, release_conn  # noqa: E402
import reports  # noqa: E402


def _execute(sql: str, params: tuple[Any, ...] = (), fetch: bool = False):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            result = cur.fetchall() if fetch else None
        conn.commit()
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        release_conn(conn)


def _road_sample() -> tuple[float, float, int]:
    """Return a real point on a routable road as (latitude, longitude, road_id)."""
    rows = _execute(
        """
        SELECT ST_Y(ST_PointOnSurface(geom)) AS lat,
               ST_X(ST_PointOnSurface(geom)) AS lon,
               id
        FROM osm_roads
        WHERE geom IS NOT NULL
          AND NOT ST_IsEmpty(geom)
        ORDER BY id
        LIMIT 1
        """,
        fetch=True,
    )
    assert rows, "osm_roads has no usable geometries in the test database"
    return float(rows[0][0]), float(rows[0][1]), int(rows[0][2])


@pytest.fixture(scope="session", autouse=True)
def verify_isolated_database():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            actual = cur.fetchone()[0]
            assert actual == TEST_DB, (
                f"Refusing to write to database {actual!r}; expected {TEST_DB!r}"
            )
            cur.execute(
                """
                SELECT to_regclass('public.user_reports'),
                       to_regclass('public.osm_roads')
                """
            )
            user_reports_table, roads_table = cur.fetchone()
            assert user_reports_table is not None, "public.user_reports is missing"
            assert roads_table is not None, "public.osm_roads is missing"
        conn.commit()
    finally:
        release_conn(conn)


@pytest.fixture
def report_test_context(monkeypatch):
    """
    Track writes for deterministic cleanup and intercept expensive cache refreshes.
    """
    inserted_ids: list[int] = []
    refresh_calls: list[bool] = []

    monkeypatch.setattr(
        reports,
        "refresh_dynamic_views",
        lambda: refresh_calls.append(True),
    )

    context = {
        "inserted_ids": inserted_ids,
        "refresh_calls": refresh_calls,
    }
    yield context

    if inserted_ids:
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM user_reports WHERE id = ANY(%s)",
                    (inserted_ids,),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            release_conn(conn)


def _create_valid_report(context, **overrides):
    lat, lon, _ = _road_sample()
    args = {
        "latitude": lat,
        "longitude": lon,
        "issue_type": "pothole",
        "severity": "medium",
        "description": "Functional test report",
        "session_id": None,
        "device_type": "web",
    }
    args.update(overrides)
    result = reports.create_report(**args)
    context["inserted_ids"].append(result["id"])
    return result, lat, lon


def _fetch_report(report_id: int):
    rows = _execute(
        """
        SELECT id, latitude, longitude, issue_type, severity, description,
               road_id, distance_m, status, device_type, reported_at
        FROM user_reports
        WHERE id = %s
        """,
        (report_id,),
        fetch=True,
    )
    return rows[0] if rows else None


# ---------------------------------------------------------------------------
# CREATE / INPUT VALIDATION / SNAP-TO-ROAD
# ---------------------------------------------------------------------------

def test_create_report_inserts_and_returns_expected_metadata(report_test_context):
    result, lat, lon = _create_valid_report(report_test_context)

    assert isinstance(result["id"], int)
    assert result["id"] > 0
    assert result["reported_at"]
    assert result["snapped_to_road"] is True
    assert result["road_id"] is not None
    assert result["distance_to_road_m"] is not None
    assert result["distance_to_road_m"] <= reports.SNAP_MAX_DISTANCE_M

    row = _fetch_report(result["id"])
    assert row is not None
    assert float(row[1]) == pytest.approx(lat)
    assert float(row[2]) == pytest.approx(lon)
    assert row[3] == "pothole"
    assert row[4] == "medium"
    assert row[5] == "Functional test report"
    assert row[6] == result["road_id"]
    assert row[8] == "pending"
    assert row[9] == "web"


def test_create_report_empty_severity_uses_medium_default(report_test_context):
    result, _, _ = _create_valid_report(
        report_test_context,
        severity="",
    )

    row = _fetch_report(result["id"])
    assert row[4] == "medium"


def test_create_report_normalizes_issue_severity_and_description(report_test_context):
    result, _, _ = _create_valid_report(
        report_test_context,
        issue_type="  LIGHTING ",
        severity=" HIGH ",
        description="  damaged street light  ",
    )

    row = _fetch_report(result["id"])
    assert row[3] == "lighting"
    assert row[4] == "high"
    assert row[5] == "damaged street light"


def test_create_report_truncates_description_to_maximum_length(report_test_context):
    long_description = "x" * (reports.MAX_DESCRIPTION_LEN + 100)
    result, _, _ = _create_valid_report(
        report_test_context,
        description=long_description,
    )

    row = _fetch_report(result["id"])
    assert row[5] == "x" * reports.MAX_DESCRIPTION_LEN
    assert len(row[5]) == reports.MAX_DESCRIPTION_LEN


def test_create_report_empty_description_is_stored_as_null(report_test_context):
    result, _, _ = _create_valid_report(report_test_context, description="   ")
    row = _fetch_report(result["id"])
    assert row[5] is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("issue_type", "not_a_valid_issue"),
        ("issue_type", None),
        ("severity", "critical"),
    ],
)
def test_create_report_rejects_invalid_categories(field, value):
    lat, lon, _ = _road_sample()
    kwargs = {
        "latitude": lat,
        "longitude": lon,
        "issue_type": "pothole",
        "severity": "medium",
    }
    kwargs[field] = value
    with pytest.raises(ValueError):
        reports.create_report(**kwargs)


@pytest.mark.parametrize(
    ("latitude", "longitude"),
    [
        ("north", 77.5),
        (12.9, "east"),
        (91, 77.5),
        (-91, 77.5),
        (12.9, 181),
        (12.9, -181),
        (None, 77.5),
    ],
)
def test_create_report_rejects_invalid_coordinates(latitude, longitude):
    with pytest.raises(ValueError):
        reports.create_report(
            latitude=latitude,
            longitude=longitude,
            issue_type="pothole",
        )


def test_create_report_outside_snap_threshold_is_saved_without_road(report_test_context):
    result = reports.create_report(
        latitude=0.0,
        longitude=0.0,
        issue_type="other",
        severity="low",
        description="Far from the road network",
    )
    report_test_context["inserted_ids"].append(result["id"])

    assert result["snapped_to_road"] is False
    assert result["road_id"] is None
    assert result["distance_to_road_m"] is None or (
        result["distance_to_road_m"] > reports.SNAP_MAX_DISTANCE_M
    )

    row = _fetch_report(result["id"])
    assert row is not None
    assert row[6] is None


def test_cache_refresh_is_requested_only_for_snapped_reports(report_test_context):
    result, _, _ = _create_valid_report(report_test_context)
    assert result["snapped_to_road"] is True
    assert report_test_context["refresh_calls"] == [True]

    far = reports.create_report(
        latitude=0.0,
        longitude=0.0,
        issue_type="other",
        severity="low",
    )
    report_test_context["inserted_ids"].append(far["id"])
    assert far["snapped_to_road"] is False
    assert report_test_context["refresh_calls"] == [True]


# ---------------------------------------------------------------------------
# READ — NEARBY AND ALONG A ROUTE
# ---------------------------------------------------------------------------

def test_reports_nearby_returns_newly_created_report(report_test_context):
    result, lat, lon = _create_valid_report(report_test_context)

    rows = reports.reports_nearby(lat, lon, radius_m=100)
    matching = [row for row in rows if row["id"] == result["id"]]

    assert len(matching) == 1
    report = matching[0]
    assert report["issue_type"] == "pothole"
    assert report["severity"] == "medium"
    assert report["status"] == "pending"
    assert report["lat"] == pytest.approx(lat)
    assert report["lon"] == pytest.approx(lon)
    assert report["reported_at"]


def test_reports_nearby_filters_issue_types(report_test_context):
    pothole, lat, lon = _create_valid_report(
        report_test_context,
        issue_type="pothole",
    )
    lighting, _, _ = _create_valid_report(
        report_test_context,
        issue_type="lighting",
    )

    rows = reports.reports_nearby(
        lat,
        lon,
        radius_m=100,
        issue_types=["lighting"],
    )
    ids = {row["id"] for row in rows}
    assert lighting["id"] in ids
    assert pothole["id"] not in ids


def test_reports_nearby_hides_resolved_and_rejected_reports(report_test_context):
    pending, lat, lon = _create_valid_report(report_test_context)
    resolved, _, _ = _create_valid_report(report_test_context, issue_type="flooding")
    rejected, _, _ = _create_valid_report(report_test_context, issue_type="crime")

    _execute(
        """
        UPDATE user_reports
        SET status = CASE id
            WHEN %s THEN 'resolved'
            WHEN %s THEN 'rejected'
        END
        WHERE id = ANY(%s)
        """,
        (resolved["id"], rejected["id"], [resolved["id"], rejected["id"]]),
    )

    rows = reports.reports_nearby(lat, lon, radius_m=1000)
    ids = {row["id"] for row in rows}
    assert pending["id"] in ids
    assert resolved["id"] not in ids
    assert rejected["id"] not in ids


def test_reports_near_coords_returns_report_near_route(report_test_context):
    result, lat, lon = _create_valid_report(report_test_context)

    # A short route segment passing through the report coordinate.
    coords = [
        [lat, lon - 0.0003],
        [lat, lon + 0.0003],
    ]
    rows = reports.reports_near_coords(coords, radius_m=100)
    matching = [row for row in rows if row["id"] == result["id"]]

    assert len(matching) == 1
    assert matching[0]["id"] == result["id"]


def test_reports_near_coords_returns_empty_for_empty_route():
    assert reports.reports_near_coords([]) == []
    assert reports.reports_near_coords(None) == []


def test_reports_near_coords_filters_issue_types(report_test_context):
    pothole, lat, lon = _create_valid_report(
        report_test_context,
        issue_type="pothole",
    )
    lighting, _, _ = _create_valid_report(
        report_test_context,
        issue_type="lighting",
    )

    coords = [[lat, lon - 0.0003], [lat, lon + 0.0003]]
    rows = reports.reports_near_coords(
        coords,
        radius_m=100,
        issue_types=["lighting"],
    )
    ids = {row["id"] for row in rows}
    assert lighting["id"] in ids
    assert pothole["id"] not in ids


def test_read_limits_are_respected(report_test_context):
    created = []
    lat = lon = None
    for issue in ("pothole", "lighting", "flooding"):
        result, lat, lon = _create_valid_report(
            report_test_context,
            issue_type=issue,
        )
        created.append(result["id"])

    nearby = reports.reports_nearby(lat, lon, radius_m=100, limit=2)
    assert len(nearby) <= 2

    route_rows = reports.reports_near_coords(
        [[lat, lon - 0.0003], [lat, lon + 0.0003]],
        radius_m=100,
        limit=1,
    )
    assert len(route_rows) <= 1


# ---------------------------------------------------------------------------
# WRITE / STATUS / DELETE / TRANSACTION VISIBILITY
# ---------------------------------------------------------------------------

def test_insert_is_visible_on_a_new_connection(report_test_context):
    result, _, _ = _create_valid_report(report_test_context)

    # _fetch_report acquires a connection independently from create_report.
    row = _fetch_report(result["id"])
    assert row is not None
    assert row[0] == result["id"]


def test_status_update_changes_visibility(report_test_context):
    result, lat, lon = _create_valid_report(report_test_context)

    before = reports.reports_nearby(lat, lon, radius_m=100)
    assert result["id"] in {r["id"] for r in before}

    _execute(
        "UPDATE user_reports SET status = 'resolved' WHERE id = %s",
        (result["id"],),
    )

    after = reports.reports_nearby(lat, lon, radius_m=100)
    assert result["id"] not in {r["id"] for r in after}


def test_delete_removes_report(report_test_context):
    result, _, _ = _create_valid_report(report_test_context)

    _execute("DELETE FROM user_reports WHERE id = %s", (result["id"],))
    report_test_context["inserted_ids"].remove(result["id"])

    assert _fetch_report(result["id"]) is None


def test_report_database_constraints_reject_invalid_status(report_test_context):
    result, _, _ = _create_valid_report(report_test_context)

    with pytest.raises(psycopg2.Error):
        _execute(
            "UPDATE user_reports SET status = 'not_a_status' WHERE id = %s",
            (result["id"],),
        )

    row = _fetch_report(result["id"])
    assert row[8] == "pending"


def test_report_database_constraints_reject_invalid_issue_type(report_test_context):
    result, _, _ = _create_valid_report(report_test_context)

    with pytest.raises(psycopg2.Error):
        _execute(
            "UPDATE user_reports SET issue_type = 'not_a_type' WHERE id = %s",
            (result["id"],),
        )

    row = _fetch_report(result["id"])
    assert row[3] == "pothole"
