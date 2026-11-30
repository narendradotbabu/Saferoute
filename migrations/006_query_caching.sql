-- ═══════════════════════════════════════════════════════════════════════
-- Migration 006 — query caching (materialized views)
--
-- Before this, build_cost_sql() (cost_engine.py) recomputed road length,
-- the historical crime aggregate, and dead-end topology from scratch as
-- CTEs on EVERY single routing request — pure spatial joins over ~35k
-- edges, every time, even though none of that data changes between
-- requests. This migration moves the expensive, mostly-static parts out
-- of the per-request query path:
--
--   osm_roads.len_m      persisted column   — geometry never changes
--   mv_dead_end_nodes     materialized view  — topology, static
--   mv_crime_agg           materialized view  — historical data, static
--   mv_report_agg            materialized view  — LIVE data, refreshed
--   mv_news_agg               materialized view  — LIVE data, refreshed
--
-- The two live views are refreshed via cache_refresh.py: on every new
-- report/news insert, and on a periodic timer (to account for pure
-- recency-decay drift between writes) — see start_cache_refresh_scheduler().
-- Run this after 003_user_reports.sql and 004_news_crime_reports.sql.
-- ═══════════════════════════════════════════════════════════════════════

-- ── 1. Persisted road length ──────────────────────────────────────────
-- A pure function of geometry, which never changes at runtime — no
-- reason to run ST_Length() fresh on every route request.
ALTER TABLE osm_roads ADD COLUMN IF NOT EXISTS len_m DOUBLE PRECISION;
UPDATE osm_roads SET len_m = ST_Length(geom::geography) WHERE len_m IS NULL;
ALTER TABLE osm_roads ALTER COLUMN len_m SET NOT NULL;

-- ── 2. Dead-end topology (static — only OSM graph structure) ──────────
DROP MATERIALIZED VIEW IF EXISTS mv_dead_end_nodes;
CREATE MATERIALIZED VIEW mv_dead_end_nodes AS
SELECT node_id
FROM (
    SELECT source AS node_id FROM osm_roads
    UNION ALL
    SELECT target AS node_id FROM osm_roads
) all_endpoints
GROUP BY node_id
HAVING COUNT(*) = 1;

CREATE UNIQUE INDEX idx_mv_dead_end_nodes ON mv_dead_end_nodes(node_id);

-- ── 3. Historical crime aggregate (static under current design —
--       south_crime_raw / crime_road_link don't change at runtime;
--       refresh manually via cache_refresh.refresh_static_views() if the
--       historical dataset is ever reloaded) ──────────────────────────
DROP MATERIALIZED VIEW IF EXISTS mv_crime_agg;
CREATE MATERIALIZED VIEW mv_crime_agg AS
SELECT
    crl.road_id,
    LN(
        1 + (
            SUM(crl.crime_risk_score)
            / POWER(MAX(r.len_m) + 50, 0.75)
        )
    ) AS raw_crime
FROM crime_road_link crl
JOIN osm_roads r ON r.id = crl.road_id
GROUP BY crl.road_id;

CREATE UNIQUE INDEX idx_mv_crime_agg ON mv_crime_agg(road_id);

-- ── 4. Community-report aggregate (LIVE — recency-decayed) ────────────
-- NOTE: the decay half-life (14 days) and severity weights below must
-- match REPORT_HALF_LIFE_S / REPORT_SEVERITY_WEIGHT / REPORT_CATEGORY in
-- cost_engine.py. If you ever change those constants, either update this
-- view definition to match, or call
-- cache_refresh.rebuild_dynamic_view_definitions() once, which
-- regenerates both live views directly from the current Python constants.
DROP MATERIALIZED VIEW IF EXISTS mv_report_agg;
CREATE MATERIALIZED VIEW mv_report_agg AS
SELECT
    road_id,
    SUM(w) FILTER (WHERE category = 'road')    AS road_w,
    SUM(w) FILTER (WHERE category = 'safety')  AS safety_w,
    SUM(w) FILTER (WHERE category = 'deadend') AS deadend_w
FROM (
    SELECT
        road_id,
        CASE issue_type
            WHEN 'pothole'        THEN 'road'
            WHEN 'road_condition' THEN 'road'
            WHEN 'flooding'       THEN 'road'
            WHEN 'lighting'       THEN 'safety'
            WHEN 'crime'          THEN 'safety'
            WHEN 'dead_end'       THEN 'deadend'
            WHEN 'obstruction'    THEN 'deadend'
            ELSE 'road'
        END AS category,
        (CASE severity
            WHEN 'low' THEN 1.0 WHEN 'medium' THEN 2.0 WHEN 'high' THEN 3.5
            ELSE 1.0
         END)
        * POWER(0.5, EXTRACT(EPOCH FROM (NOW() - reported_at)) / 1209600.0) AS w
    FROM user_reports
    WHERE road_id IS NOT NULL
      AND status IN ('pending', 'verified')
) report_raw
GROUP BY road_id;

CREATE UNIQUE INDEX idx_mv_report_agg ON mv_report_agg(road_id);

-- ── 5. News-sourced crime aggregate (LIVE — recency-decayed) ──────────
-- NOTE: half-life (5 days) / severity weights must match NEWS_HALF_LIFE_S
-- / NEWS_SEVERITY_WEIGHT in cost_engine.py — same caveat as above.
DROP MATERIALIZED VIEW IF EXISTS mv_news_agg;
CREATE MATERIALIZED VIEW mv_news_agg AS
SELECT road_id, SUM(w) AS news_w
FROM (
    SELECT
        road_id,
        (CASE severity
            WHEN 'low' THEN 1.0 WHEN 'medium' THEN 2.5 WHEN 'high' THEN 4.0
            ELSE 1.0
         END)
        * POWER(0.5, EXTRACT(EPOCH FROM (NOW() - COALESCE(published_at, fetched_at))) / 432000.0) AS w
    FROM news_crime_reports
    WHERE road_id IS NOT NULL
      AND status = 'active'
) news_raw
GROUP BY road_id;

CREATE UNIQUE INDEX idx_mv_news_agg ON mv_news_agg(road_id);

-- Sanity checks
-- SELECT COUNT(*) FROM mv_dead_end_nodes;
-- SELECT COUNT(*) FROM mv_crime_agg;
-- SELECT COUNT(*) FROM mv_report_agg;
-- SELECT COUNT(*) FROM mv_news_agg;
