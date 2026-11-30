"""Functional tests for news_ingest.py.

Run from the backend directory:
    pytest -v -s test_news_ingest_functional.py

The tests isolate NewsAPI, PostgreSQL, filesystem budget state, and background
threads with monkeypatching. They do not require a real API key or database.
"""

import json
import threading
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock

import pytest

import news_ingest as ni


@pytest.fixture(autouse=True)
def reset_module_state(monkeypatch):
    """Prevent process-global caches/locks/scheduler flags leaking between tests."""
    ni._area_cache.update({"areas": [], "built_at": 0})
    ni._scheduler_started = False
    monkeypatch.setattr(ni, "_budget_lock", threading.Lock())


@pytest.fixture
def areas():
    return [
        {"name": "HSR Layout Sector 2", "lat": 12.91, "lon": 77.64, "n": 10},
        {"name": "HSR Layout", "lat": 12.92, "lon": 77.65, "n": 20},
        {"name": "Indira Nagar", "lat": 12.97, "lon": 77.64, "n": 30},
    ]


class FakeCursor:
    def __init__(self, fetchall_result=None, fetchone_results=None):
        self.fetchall_result = fetchall_result or []
        self.fetchone_results = list(fetchone_results or [])
        self.executed = []
        self.closed = False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        return self.fetchall_result

    def fetchone(self):
        return self.fetchone_results.pop(0) if self.fetchone_results else None

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, cursor=None):
        self._cursor = cursor or FakeCursor()
        self.commits = 0
        self.rollbacks = 0

    def cursor(self):
        return self._cursor

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def article(title="Theft reported in Bengaluru HSR Layout",
            description="Police are investigating the incident.",
            url="https://example.com/story/1", published="2026-11-03T08:00:00Z"):
    return {
        "title": title,
        "description": description,
        "url": url,
        "publishedAt": published,
        "source": {"name": "Example News"},
    }


# ---------------------------------------------------------------------------
# Persistent NewsAPI request budget
# ---------------------------------------------------------------------------

def test_load_budget_returns_today_state(tmp_path, monkeypatch):
    path = tmp_path / "usage.json"
    path.write_text(json.dumps({"date": date.today().isoformat(), "count": 7}))
    monkeypatch.setattr(ni, "_BUDGET_FILE", str(path))
    assert ni._load_budget_state() == {"date": date.today().isoformat(), "count": 7}


@pytest.mark.parametrize("contents", ["{broken", "{}", ""])
def test_load_budget_resets_missing_invalid_or_old_state(tmp_path, monkeypatch, contents):
    path = tmp_path / "usage.json"
    path.write_text(contents)
    monkeypatch.setattr(ni, "_BUDGET_FILE", str(path))
    state = ni._load_budget_state()
    assert state["date"] == date.today().isoformat()
    assert state["count"] == 0


def test_load_budget_resets_previous_day(tmp_path, monkeypatch):
    path = tmp_path / "usage.json"
    path.write_text(json.dumps({"date": (date.today() - timedelta(days=1)).isoformat(), "count": 99}))
    monkeypatch.setattr(ni, "_BUDGET_FILE", str(path))
    assert ni._load_budget_state()["count"] == 0


def test_consume_budget_persists_increment(tmp_path, monkeypatch):
    path = tmp_path / "usage.json"
    monkeypatch.setattr(ni, "_BUDGET_FILE", str(path))
    monkeypatch.setattr(ni, "DAILY_REQUEST_BUDGET", 3)
    assert ni._consume_budget_slot() == 1
    assert ni._consume_budget_slot() == 2
    assert json.loads(path.read_text())["count"] == 2


def test_consume_budget_rejects_when_exhausted(tmp_path, monkeypatch):
    path = tmp_path / "usage.json"
    path.write_text(json.dumps({"date": date.today().isoformat(), "count": 2}))
    monkeypatch.setattr(ni, "_BUDGET_FILE", str(path))
    monkeypatch.setattr(ni, "DAILY_REQUEST_BUDGET", 2)
    with pytest.raises(RuntimeError, match="budget"):
        ni._consume_budget_slot()


def test_remaining_budget_never_goes_negative(tmp_path, monkeypatch):
    path = tmp_path / "usage.json"
    path.write_text(json.dumps({"date": date.today().isoformat(), "count": 8}))
    monkeypatch.setattr(ni, "_BUDGET_FILE", str(path))
    monkeypatch.setattr(ni, "DAILY_REQUEST_BUDGET", 5)
    assert ni.remaining_daily_budget() == 0


def test_save_budget_warns_but_does_not_raise(monkeypatch, capsys):
    monkeypatch.setattr(ni, "_BUDGET_FILE", "/missing-directory/usage.json")
    ni._save_budget_state({"date": date.today().isoformat(), "count": 1})
    assert "warning" in capsys.readouterr().out.lower()


# ---------------------------------------------------------------------------
# Area loading, matching, and crime classification
# ---------------------------------------------------------------------------

def test_load_known_areas_queries_minimum_name_length():
    cur = FakeCursor(fetchall_result=[
        {"area": "HSR Layout", "lat": 12.9, "lon": 77.6, "n": 4},
        {"area": "No Coordinates", "lat": None, "lon": 77.5, "n": 2},
    ])
    result = ni._load_known_areas(cur)
    assert result == [{"name": "HSR Layout", "lat": 12.9, "lon": 77.6, "n": 4}]
    assert cur.executed[0][1] == (ni.MIN_AREA_NAME_LEN,)


def test_get_known_areas_uses_cache_until_ttl_expires(monkeypatch):
    loaded = [{"name": "HSR Layout", "lat": 1, "lon": 2, "n": 3}]
    calls = []
    monkeypatch.setattr(ni, "_load_known_areas", lambda cur: calls.append(1) or loaded)
    monkeypatch.setattr(ni.time, "time", lambda: 1000)
    cur = FakeCursor()
    assert ni._get_known_areas(cur) == loaded
    assert ni._get_known_areas(cur) == loaded
    assert len(calls) == 1


def test_get_known_areas_force_rebuilds_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(ni, "_load_known_areas", lambda cur: calls.append(1) or [])
    ni._area_cache.update({"areas": [{"name": "old"}], "built_at": 10**12})
    ni._get_known_areas(FakeCursor(), force=True)
    assert len(calls) == 1


def test_match_area_prefers_longest_and_requires_word_boundary(areas):
    found = ni._match_area("Incident near HSR Layout Sector 2 yesterday", areas)
    assert found["name"] == "HSR Layout Sector 2"
    assert ni._match_area("Incident near XHSR LayoutX", areas) is None


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Murder reported", ("murder", "high")),
        ("Homicide investigation", ("murder", "high")),
        ("Sexual assault case", ("molestation", "high")),
        ("Knife attack reported", ("assault", "high")),
        ("Kidnapping reported", ("kidnapping", "high")),
        ("Robbery at store", ("robbery", "medium")),
        ("Chain snatching incident", ("chain_snatching", "medium")),
        ("Person attacked", ("assault", "medium")),
        ("House break-in", ("burglary", "medium")),
        ("Phone theft reported", ("theft", "low")),
        ("Stalking complaint", ("harassment", "low")),
        ("Traffic update", ("other", "low")),
    ],
)
def test_classify_maps_keywords_to_type_and_severity(text, expected):
    assert ni._classify(text) == expected


# ---------------------------------------------------------------------------
# NewsAPI request handling
# ---------------------------------------------------------------------------

def test_fetch_articles_requires_api_key():
    with pytest.raises(RuntimeError, match="NEWS_API_KEY"):
        ni._fetch_articles(None)


def test_fetch_articles_sends_expected_request(monkeypatch):
    response = MagicMock()
    response.json.return_value = {"status": "ok", "articles": [{"title": "x"}]}
    get = MagicMock(return_value=response)
    monkeypatch.setattr(ni.requests, "get", get)
    monkeypatch.setattr(ni, "_consume_budget_slot", lambda: 1)

    result = ni._fetch_articles("secret", page_size=25, from_date="2026-11-01", to_date="2026-11-02")

    assert result == [{"title": "x"}]
    args, kwargs = get.call_args
    assert args[0] == ni.NEWSAPI_URL
    assert kwargs["headers"] == {"X-Api-Key": "secret"}
    assert kwargs["timeout"] == 15
    assert kwargs["params"]["pageSize"] == 25
    assert kwargs["params"]["from"] == "2026-11-01"
    assert kwargs["params"]["to"] == "2026-11-02"


def test_fetch_articles_raises_for_http_error(monkeypatch):
    response = MagicMock()
    response.raise_for_status.side_effect = RuntimeError("HTTP 429")
    monkeypatch.setattr(ni.requests, "get", lambda *a, **k: response)
    monkeypatch.setattr(ni, "_consume_budget_slot", lambda: 1)
    with pytest.raises(RuntimeError, match="429"):
        ni._fetch_articles("key")


def test_fetch_articles_rejects_non_ok_api_payload(monkeypatch):
    response = MagicMock()
    response.json.return_value = {"status": "error", "message": "invalid key"}
    monkeypatch.setattr(ni.requests, "get", lambda *a, **k: response)
    monkeypatch.setattr(ni, "_consume_budget_slot", lambda: 1)
    with pytest.raises(RuntimeError, match="invalid key"):
        ni._fetch_articles("key")


def test_fetch_articles_defaults_missing_articles_to_empty_list(monkeypatch):
    response = MagicMock()
    response.json.return_value = {"status": "ok"}
    monkeypatch.setattr(ni.requests, "get", lambda *a, **k: response)
    monkeypatch.setattr(ni, "_consume_budget_slot", lambda: 1)
    assert ni._fetch_articles("key") == []


# ---------------------------------------------------------------------------
# Article filtering, snapping, deduplication, and insertion
# ---------------------------------------------------------------------------

def test_ingest_rejects_non_bengaluru_article_even_if_area_matches(areas, monkeypatch):
    cur = FakeCursor()
    summary = {"rejected": 0, "duplicate": 0, "inserted": 0, "unmatched": 0}
    ni._ingest_articles(cur, areas, [article(title="Theft in HSR Layout, Jalgaon")], summary)
    assert summary["rejected"] == 1
    assert not cur.executed


def test_ingest_rejects_bengaluru_article_without_crime_keyword(areas):
    cur = FakeCursor()
    summary = {"rejected": 0, "duplicate": 0, "inserted": 0, "unmatched": 0}
    ni._ingest_articles(cur, areas, [article(title="Weather update in Bengaluru HSR Layout")], summary)
    assert summary["rejected"] == 1
    assert not cur.executed


@pytest.mark.parametrize("bad_article", [
    {"title": "Theft in Bengaluru", "url": None},
    {"title": "", "url": "https://example.com/no-title"},
    {"url": "https://example.com/no-title"},
])
def test_ingest_skips_articles_without_url_or_title(areas, bad_article):
    cur = FakeCursor()
    summary = {"rejected": 0, "duplicate": 0, "inserted": 0, "unmatched": 0}
    ni._ingest_articles(cur, areas, [bad_article], summary)
    assert summary == {"rejected": 0, "duplicate": 0, "inserted": 0, "unmatched": 0}
    assert not cur.executed


def test_ingest_inserts_matched_article_and_snaps_to_road(areas, monkeypatch):
    cur = FakeCursor(fetchone_results=[{"id": 41}])
    snap = MagicMock(return_value=(9001, 18.5))
    monkeypatch.setattr(ni, "_snap_nearest_road", snap)
    summary = {"rejected": 0, "duplicate": 0, "inserted": 0, "unmatched": 0}

    ni._ingest_articles(cur, areas, [article(title="Theft reported in Bengaluru HSR Layout Sector 2")], summary)

    assert summary["inserted"] == 1
    assert summary["unmatched"] == 0
    snap.assert_called_once_with(cur, 77.64, 12.91)
    sql, params = cur.executed[0]
    assert "ON CONFLICT (article_url) DO NOTHING" in sql
    assert params[0] == "https://example.com/story/1"
    assert params[1] == "Theft reported in Bengaluru HSR Layout Sector 2"
    assert params[4] == "HSR Layout Sector 2"  # longest matching area
    assert params[-2:] == (9001, 18.5)


def test_ingest_counts_duplicate_when_insert_returns_no_row(areas, monkeypatch):
    cur = FakeCursor(fetchone_results=[None])
    monkeypatch.setattr(ni, "_snap_nearest_road", lambda *a: (None, None))
    summary = {"rejected": 0, "duplicate": 0, "inserted": 0, "unmatched": 0}
    ni._ingest_articles(cur, areas, [article()], summary)
    assert summary["duplicate"] == 1
    assert summary["inserted"] == 0


def test_ingest_keeps_unmatched_article_without_coordinates(monkeypatch):
    cur = FakeCursor(fetchone_results=[{"id": 5}])
    monkeypatch.setattr(ni, "_snap_nearest_road", lambda *a: pytest.fail("must not snap without area"))
    summary = {"rejected": 0, "duplicate": 0, "inserted": 0, "unmatched": 0}
    ni._ingest_articles(cur, [], [article()], summary)
    assert summary["inserted"] == 1
    assert summary["unmatched"] == 1
    params = cur.executed[0][1]
    assert params[4:7] == (None, None, None)
    assert params[-2:] == (None, None)


def test_ingest_truncates_headline_to_500_chars(monkeypatch):
    cur = FakeCursor(fetchone_results=[{"id": 1}])
    monkeypatch.setattr(ni, "_snap_nearest_road", lambda *a: (None, None))
    long_article = article(title="Theft in Bengaluru " + "x" * 600)
    summary = {"rejected": 0, "duplicate": 0, "inserted": 0, "unmatched": 0}
    ni._ingest_articles(cur, [], [long_article], summary)
    assert len(cur.executed[0][1][1]) == 500


# ---------------------------------------------------------------------------
# Main ingestion cycle
# ---------------------------------------------------------------------------

def test_run_ingestion_returns_error_without_api_key(monkeypatch):
    monkeypatch.delenv("NEWS_API_KEY", raising=False)
    result = ni.run_news_ingestion()
    assert result["error"] == "NEWS_API_KEY not set"
    assert result["fetched"] == 0


def test_run_ingestion_reports_fetch_error(monkeypatch):
    monkeypatch.setattr(ni, "_fetch_articles", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("API down")))
    result = ni.run_news_ingestion("key")
    assert result["error"] == "API down"
    assert result["fetched"] == 0


def test_run_ingestion_empty_response_does_not_open_database(monkeypatch):
    monkeypatch.setattr(ni, "_fetch_articles", lambda *a, **k: [])
    monkeypatch.setattr(ni, "get_conn", lambda: pytest.fail("DB should not be opened"))
    result = ni.run_news_ingestion("key")
    assert result["fetched"] == 0
    assert result["error"] is None


def test_run_ingestion_commits_and_refreshes_after_insert(monkeypatch):
    cur = FakeCursor()
    conn = FakeConnection(cur)
    monkeypatch.setattr(ni, "_fetch_articles", lambda *a, **k: [article()])
    monkeypatch.setattr(ni, "get_conn", lambda: conn)
    monkeypatch.setattr(ni, "dict_cur", lambda c: cur)
    monkeypatch.setattr(ni, "_get_known_areas", lambda c: [])
    monkeypatch.setattr(ni, "_ingest_articles", lambda c, a, arts, s: s.update(inserted=1))
    refresh = MagicMock(return_value=True)
    release = MagicMock()
    monkeypatch.setattr(ni, "refresh_dynamic_views", refresh)
    monkeypatch.setattr(ni, "release_conn", release)

    result = ni.run_news_ingestion("key")

    assert result["fetched"] == 1
    assert result["inserted"] == 1
    assert conn.commits == 1
    assert conn.rollbacks == 0
    refresh.assert_called_once_with()
    release.assert_called_once_with(conn)


def test_run_ingestion_rolls_back_on_database_error(monkeypatch):
    conn = FakeConnection()
    monkeypatch.setattr(ni, "_fetch_articles", lambda *a, **k: [article()])
    monkeypatch.setattr(ni, "get_conn", lambda: conn)
    monkeypatch.setattr(ni, "dict_cur", lambda c: FakeCursor())
    monkeypatch.setattr(ni, "_get_known_areas", lambda c: [])
    monkeypatch.setattr(ni, "_ingest_articles", lambda *a: (_ for _ in ()).throw(RuntimeError("insert failed")))
    monkeypatch.setattr(ni, "release_conn", lambda c: None)
    refresh = MagicMock()
    monkeypatch.setattr(ni, "refresh_dynamic_views", refresh)

    result = ni.run_news_ingestion("key")

    assert result["error"] == "insert failed"
    assert conn.rollbacks == 1
    refresh.assert_not_called()


def test_run_ingestion_does_not_refresh_when_nothing_inserted(monkeypatch):
    conn = FakeConnection()
    monkeypatch.setattr(ni, "_fetch_articles", lambda *a, **k: [article()])
    monkeypatch.setattr(ni, "get_conn", lambda: conn)
    monkeypatch.setattr(ni, "dict_cur", lambda c: FakeCursor())
    monkeypatch.setattr(ni, "_get_known_areas", lambda c: [])
    monkeypatch.setattr(ni, "_ingest_articles", lambda c, a, arts, s: s.update(duplicate=1))
    monkeypatch.setattr(ni, "release_conn", lambda c: None)
    refresh = MagicMock()
    monkeypatch.setattr(ni, "refresh_dynamic_views", refresh)

    result = ni.run_news_ingestion("key")

    assert result["duplicate"] == 1
    refresh.assert_not_called()


# ---------------------------------------------------------------------------
# Backfill behavior
# ---------------------------------------------------------------------------

def test_backfill_returns_error_without_api_key(monkeypatch):
    monkeypatch.delenv("NEWS_API_KEY", raising=False)
    result = ni.backfill_past_month()
    assert result["error"] == "NEWS_API_KEY not set"
    assert result["days_completed"] == 0


def test_backfill_commits_each_day_and_sleeps_between_days(monkeypatch):
    cur = FakeCursor()
    conn = FakeConnection(cur)
    monkeypatch.setattr(ni, "get_conn", lambda: conn)
    monkeypatch.setattr(ni, "dict_cur", lambda c: cur)
    monkeypatch.setattr(ni, "_get_known_areas", lambda c: [])
    fetch = MagicMock(return_value=[])
    monkeypatch.setattr(ni, "_fetch_articles", fetch)
    sleep = MagicMock()
    monkeypatch.setattr(ni.time, "sleep", sleep)
    monkeypatch.setattr(ni, "release_conn", lambda c: None)

    result = ni.backfill_past_month("key", days=3, pause_s=0)

    assert result["days_completed"] == 3
    assert result["fetched"] == 0
    assert conn.commits == 3
    assert fetch.call_count == 3
    assert sleep.call_count == 3
    first_kwargs = fetch.call_args_list[0].kwargs
    assert first_kwargs["from_date"] == date.today().isoformat()
    assert first_kwargs["to_date"] == (date.today() + timedelta(days=1)).isoformat()


def test_backfill_stops_early_on_budget_error_and_keeps_prior_commit(monkeypatch):
    conn = FakeConnection()
    monkeypatch.setattr(ni, "get_conn", lambda: conn)
    monkeypatch.setattr(ni, "dict_cur", lambda c: FakeCursor())
    monkeypatch.setattr(ni, "_get_known_areas", lambda c: [])
    calls = {"n": 0}

    def fetch(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("daily request budget exhausted")
        return []

    monkeypatch.setattr(ni, "_fetch_articles", fetch)
    monkeypatch.setattr(ni.time, "sleep", lambda *_: None)
    monkeypatch.setattr(ni, "release_conn", lambda c: None)

    result = ni.backfill_past_month("key", days=5, pause_s=0)

    assert result["days_completed"] == 1
    assert result["stopped_early"] is not None
    assert "budget exhausted" in result["stopped_early"]
    assert result["error"] is None
    assert conn.commits == 1


# ---------------------------------------------------------------------------
# Read/status endpoints
# ---------------------------------------------------------------------------

def test_recent_news_filters_by_area_and_serializes_timestamp(monkeypatch):
    stamp = datetime(2026, 11, 3, 8, 30)
    cur = FakeCursor(fetchall_result=[{
        "id": 1, "headline": "Theft", "source_name": "Example",
        "article_url": "https://example.com/1", "published_at": stamp,
        "area_name": "HSR Layout", "latitude": 12.9, "longitude": 77.6,
        "crime_type": "theft", "severity": "low",
    }])
    conn = FakeConnection(cur)
    monkeypatch.setattr(ni, "get_conn", lambda: conn)
    monkeypatch.setattr(ni, "dict_cur", lambda c: cur)
    monkeypatch.setattr(ni, "release_conn", lambda c: None)

    result = ni.recent_news(limit=7, area="HSR Layout")

    assert result[0]["published_at"] == stamp.isoformat()
    assert result[0]["area"] == "HSR Layout"
    assert cur.executed[0][1] == ("HSR Layout", 7)


def test_recent_news_handles_null_timestamp(monkeypatch):
    cur = FakeCursor(fetchall_result=[{
        "id": 1, "headline": "Theft", "source_name": None,
        "article_url": "https://example.com/1", "published_at": None,
        "area_name": None, "latitude": None, "longitude": None,
        "crime_type": "theft", "severity": "low",
    }])
    monkeypatch.setattr(ni, "get_conn", lambda: FakeConnection(cur))
    monkeypatch.setattr(ni, "dict_cur", lambda c: cur)
    monkeypatch.setattr(ni, "release_conn", lambda c: None)
    assert ni.recent_news()[0]["published_at"] is None


def test_news_near_coords_returns_empty_without_database_for_empty_route(monkeypatch):
    monkeypatch.setattr(ni, "get_conn", lambda: pytest.fail("DB should not be opened"))
    assert ni.news_near_coords([]) == []


def test_news_near_coords_builds_linestring_and_passes_radius(monkeypatch):
    cur = FakeCursor(fetchall_result=[])
    monkeypatch.setattr(ni, "get_conn", lambda: FakeConnection(cur))
    monkeypatch.setattr(ni, "dict_cur", lambda c: cur)
    monkeypatch.setattr(ni, "release_conn", lambda c: None)

    assert ni.news_near_coords([(12.9, 77.6), (13.0, 77.7)], radius_m=300, limit=20) == []
    sql, params = cur.executed[0]
    assert "ST_DWithin" in sql
    assert params == ("LINESTRING(77.6 12.9,77.7 13.0)", 300, 20)


def test_ingestion_status_reports_database_and_budget_values(monkeypatch):
    cur = FakeCursor()
    cur.fetchone = lambda: {
        "total": 12,
        "last_fetched": datetime(2026, 11, 3, 9, 0),
        "last_24h": 4,
    }
    monkeypatch.setattr(ni, "get_conn", lambda: FakeConnection(cur))
    monkeypatch.setattr(ni, "dict_cur", lambda c: cur)
    monkeypatch.setattr(ni, "release_conn", lambda c: None)
    monkeypatch.setattr(ni, "remaining_daily_budget", lambda: 73)
    monkeypatch.setenv("NEWS_API_KEY", "configured")

    result = ni.ingestion_status()

    assert result["total_articles"] == 12
    assert result["articles_last_24h"] == 4
    assert result["daily_requests_remaining"] == 73
    assert result["auto_refresh_enabled"] is True


# ---------------------------------------------------------------------------
# Background scheduler
# ---------------------------------------------------------------------------

def test_scheduler_does_not_start_without_api_key(monkeypatch, capsys):
    monkeypatch.delenv("NEWS_API_KEY", raising=False)
    start = MagicMock()
    monkeypatch.setattr(ni.threading, "Thread", start)

    ni.start_news_scheduler()

    start.assert_not_called()
    assert ni._scheduler_started is False
    assert "auto-refresh disabled" in capsys.readouterr().out


def test_scheduler_starts_daemon_with_configured_interval(monkeypatch):
    monkeypatch.setenv("NEWS_API_KEY", "key")
    monkeypatch.setenv("NEWS_REFRESH_INTERVAL_MIN", "7")
    thread = MagicMock()
    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        return thread

    monkeypatch.setattr(ni.threading, "Thread", factory)
    ni.start_news_scheduler()

    thread.start.assert_called_once_with()
    assert captured["daemon"] is True
    assert captured["args"] == (7 * 60,)
    assert ni._scheduler_started is True


def test_scheduler_is_idempotent(monkeypatch):
    monkeypatch.setenv("NEWS_API_KEY", "key")
    thread = MagicMock()
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return thread

    monkeypatch.setattr(ni.threading, "Thread", factory)
    ni.start_news_scheduler()
    ni.start_news_scheduler()

    assert len(calls) == 1
    assert calls[0]["daemon"] is True
    assert calls[0]["args"] == (180 * 60,)


def test_refresh_loop_runs_ingestion_and_sleeps(monkeypatch):
    outcomes = iter([{"inserted": 1}, KeyboardInterrupt()])
    ingestion = MagicMock(side_effect=lambda: next(outcomes))
    sleep = MagicMock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(ni, "run_news_ingestion", ingestion)
    monkeypatch.setattr(ni.time, "sleep", sleep)

    with pytest.raises(KeyboardInterrupt):
        ni._refresh_loop(60)

    ingestion.assert_called_once_with()
    sleep.assert_called_once_with(60)
