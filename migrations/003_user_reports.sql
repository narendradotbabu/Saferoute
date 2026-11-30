-- ═══════════════════════════════════════════════════════════════════════
-- Migration 003 — user_reports
--
-- Live, user-submitted issue reports (pothole, broken/no lighting, poor
-- road condition, dead end / obstruction, crime / unsafe incident,
-- flooding, other). This is distinct from the CSV-seeded pothole_data /
-- lighting_data tables (those are bulk historical imports); user_reports
-- is written to at runtime by POST /api/report and is what the
-- recency-decayed scoring in cost_engine.py reads from.
--
-- Run this against the same database as db_setup.sql, after osm_roads
-- exists (it FKs to it).
-- ═══════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS user_reports (
    id              SERIAL PRIMARY KEY,

    -- Location
    latitude        DOUBLE PRECISION NOT NULL,
    longitude       DOUBLE PRECISION NOT NULL,
    geom            geography(Point, 4326) NOT NULL,

    -- What was reported
    issue_type      TEXT NOT NULL CHECK (issue_type IN (
                        'pothole', 'lighting', 'road_condition',
                        'dead_end', 'obstruction', 'crime',
                        'flooding', 'other'
                    )),
    severity        TEXT NOT NULL DEFAULT 'medium'
                        CHECK (severity IN ('low', 'medium', 'high')),
    description     TEXT,

    -- Nearest routable road edge (snapped server-side at insert time)
    road_id         BIGINT REFERENCES osm_roads(id) ON DELETE SET NULL,
    distance_m      DOUBLE PRECISION,   -- distance from point to snapped road

    -- Moderation / lifecycle
    status          TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'verified', 'resolved', 'rejected')),

    -- Metadata
    session_id      TEXT,
    device_type     TEXT DEFAULT 'web',
    reported_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_user_reports_geom        ON user_reports USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_user_reports_road         ON user_reports (road_id);
CREATE INDEX IF NOT EXISTS idx_user_reports_type         ON user_reports (issue_type);
CREATE INDEX IF NOT EXISTS idx_user_reports_status       ON user_reports (status);
CREATE INDEX IF NOT EXISTS idx_user_reports_reported_at  ON user_reports (reported_at);

-- Sanity check
-- SELECT issue_type, severity, status, COUNT(*) FROM user_reports GROUP BY 1,2,3 ORDER BY 1,2,3;
