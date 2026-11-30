-- ═══════════════════════════════════════════════════════════════════════
-- Migration 004 — news_crime_reports
--
-- Addresses the panel feedback that historical crime data (south_crime_raw)
-- is static. This table holds crime-related news articles fetched
-- periodically from a News API, matched to a known area from
-- south_crime_raw (so location comes from data you already trust, not a
-- hardcoded locality list), snapped to the nearest road edge, and folded
-- into routing via a short recency-decay window in cost_engine.py — see
-- news_ingest.py.
--
-- Run this after db_setup.sql and 003_user_reports.sql (FKs osm_roads).
-- ═══════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS news_crime_reports (
    id              SERIAL PRIMARY KEY,

    -- Source article
    article_url     TEXT NOT NULL UNIQUE,
    headline        TEXT NOT NULL,
    source_name     TEXT,
    published_at    TIMESTAMPTZ,
    fetched_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Extracted location (matched against south_crime_raw.area)
    area_name       TEXT,
    latitude        DOUBLE PRECISION,
    longitude       DOUBLE PRECISION,
    geom            geography(Point, 4326),

    -- Extracted crime signal
    crime_type      TEXT NOT NULL DEFAULT 'other' CHECK (crime_type IN (
                        'theft', 'robbery', 'chain_snatching', 'burglary',
                        'assault', 'murder', 'molestation', 'kidnapping',
                        'harassment', 'other'
                    )),
    severity        TEXT NOT NULL DEFAULT 'low'
                        CHECK (severity IN ('low', 'medium', 'high')),

    -- Nearest routable road edge (snapped server-side)
    road_id         BIGINT REFERENCES osm_roads(id) ON DELETE SET NULL,
    distance_m      DOUBLE PRECISION,

    -- Lifecycle (lets an admin hide a mis-geocoded/false-positive match)
    status          TEXT NOT NULL DEFAULT 'active'
                        CHECK (status IN ('active', 'dismissed'))
);

CREATE INDEX IF NOT EXISTS idx_news_crime_geom         ON news_crime_reports USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_news_crime_road          ON news_crime_reports (road_id);
CREATE INDEX IF NOT EXISTS idx_news_crime_published_at  ON news_crime_reports (published_at);
CREATE INDEX IF NOT EXISTS idx_news_crime_status        ON news_crime_reports (status);

-- Sanity check
-- SELECT crime_type, severity, COUNT(*) FROM news_crime_reports GROUP BY 1,2 ORDER BY 1,2;
-- SELECT headline, area_name, published_at FROM news_crime_reports ORDER BY published_at DESC LIMIT 10;
