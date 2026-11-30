
HIGHWAY_PENALTY = {
    "motorway": 0.05,
    "trunk": 0.10,
    "primary": 0.15,
    "secondary": 0.20,
    "tertiary": 0.30,
    "unclassified": 0.50,
    "residential": 0.40,
    "service": 0.55,
    "living_street": 0.45,
    "pedestrian": 0.35,
    "road": 0.50,
    "track": 0.65,
    "construction": 0.85,
}

DEFAULT_HIGHWAY_PENALTY = 0.50

DISTANCE_SCALE = 8.0

# ─────────────────────────────────────────────
# COMMUNITY REPORT SCORING
# ─────────────────────────────────────────────

REPORT_HALF_LIFE_S = 14 * 86400

REPORT_SEVERITY_WEIGHT = {
    "low": 1.0,
    "medium": 2.0,
    "high": 3.5,
}

REPORT_CATEGORY = {
    "pothole": "road",
    "road_condition": "road",
    "flooding": "road",
    "lighting": "safety",
    "crime": "safety",
    "dead_end": "deadend",
    "obstruction": "deadend",
    "other": "road",
}

REPORT_BLEND_CAP = 0.70

def _report_category_case() -> str:
    cases = " ".join(
        f"WHEN '{k}' THEN '{v}'"
        for k, v in REPORT_CATEGORY.items()
    )
    return f"CASE issue_type {cases} ELSE 'road' END"


def _report_severity_case() -> str:
    cases = " ".join(
        f"WHEN '{k}' THEN {v}"
        for k, v in REPORT_SEVERITY_WEIGHT.items()
    )
    return f"CASE severity {cases} ELSE 1.0 END"


# ─────────────────────────────────────────────────────────
# NEWS-SOURCED CRIME SCORING
# ─────────────────────────────────────────────────────────

NEWS_HALF_LIFE_S = 5 * 86400

NEWS_SEVERITY_WEIGHT = {
    "low": 1.0,
    "medium": 2.5,
    "high": 4.0,
}

NEWS_BLEND_CAP = 0.60


def _news_severity_case() -> str:
    cases = " ".join(
        f"WHEN '{k}' THEN {v}"
        for k, v in NEWS_SEVERITY_WEIGHT.items()
    )
    return f"CASE severity {cases} ELSE 1.0 END"


# ─────────────────────────────────────────────────────────
# ROAD TYPE PENALTY
# ─────────────────────────────────────────────────────────

def _highway_case() -> str:
    cases = " ".join(
        f"WHEN r.highway = '{k}' THEN {v}"
        for k, v in HIGHWAY_PENALTY.items()
    )
    return f"CASE {cases} ELSE {DEFAULT_HIGHWAY_PENALTY} END"


# ─────────────────────────────────────────────────────────
# MAIN COST SQL BUILDER
# ─────────────────────────────────────────────────────────

def build_cost_sql(
    w_safety: float = 0.35,
    w_road: float = 0.25,
    w_deadend: float = 0.15,
    w_distance: float = 0.25,
    avoid_crime: bool = False,
    crime_threshold: float = 0.45,
) -> str:

    hc = _highway_case()

    # Safety mode: exclude high-risk crime roads from the graph.
    crime_filter = (
        f"(s.crime_blocked OR s.safety_score >= {float(crime_threshold):.3f})"
        if avoid_crime
        else "FALSE"
    )

    # Safety mode uses a nonlinear risk penalty.
    # This increases the cost of medium/high crime areas.
    safety_expr = (
        f"(4000 * {w_safety} * POWER(s.safety_score, 2.2))"
        if avoid_crime
        else f"(4000 * {w_safety} * s.safety_score)"
    )

    cost_expr = f"""
    (
        s.base_cost
        + (s.dist_m * {DISTANCE_SCALE:.1f} * {w_distance})
        + {safety_expr}
        + (1200 * {w_road} * s.road_score)
        + (2500 * {w_deadend} * s.deadend_score)
    )
    """.strip()

    return f"""
    WITH crime_max AS (
        SELECT COALESCE(MAX(raw_crime), 0.00001) AS v
        FROM mv_crime_agg
    ),

    report_max AS (
        SELECT
            COALESCE(MAX(road_w), 0.00001) AS road_max,
            COALESCE(MAX(safety_w), 0.00001) AS safety_max,
            COALESCE(MAX(deadend_w), 0.00001) AS deadend_max
        FROM mv_report_agg
    ),

    news_max AS (
        SELECT COALESCE(MAX(news_w), 0.00001) AS news_max
        FROM mv_news_agg
    ),

    scored AS (
        SELECT
            r.id,
            r.source,
            r.target,
            r.cost AS base_cost,
            r.reverse_cost AS base_rev,
            r.len_m AS dist_m,

            EXISTS (
                SELECT 1
                FROM crime_road_link hard_crime
                WHERE hard_crime.road_id = r.id
            ) AS crime_blocked,

            LEAST(
                1.0,
                GREATEST(
                    0.0,
                    COALESCE(ca.raw_crime, 0)
                    / NULLIF(cm.v, 0.00001)
                )
                + {REPORT_BLEND_CAP} * LEAST(
                    1.0,
                    COALESCE(ra.safety_w, 0) / rm.safety_max
                )
                + {NEWS_BLEND_CAP} * LEAST(
                    1.0,
                    COALESCE(na.news_w, 0) / nm.news_max
                )
            ) AS safety_score,

            LEAST(
                1.0,
                ({hc})
                + {REPORT_BLEND_CAP} * LEAST(
                    1.0,
                    COALESCE(ra.road_w, 0) / rm.road_max
                )
            ) AS road_score,

            GREATEST(
                CASE
                    WHEN de.node_id IS NOT NULL THEN 1.0
                    ELSE 0.0
                END,
                LEAST(
                    1.0,
                    COALESCE(ra.deadend_w, 0) / rm.deadend_max
                )
            ) AS deadend_score

        FROM osm_roads r

        LEFT JOIN mv_crime_agg ca
            ON r.id = ca.road_id

        LEFT JOIN mv_dead_end_nodes de
            ON r.target = de.node_id

        LEFT JOIN mv_report_agg ra
            ON r.id = ra.road_id

        LEFT JOIN mv_news_agg na
            ON r.id = na.road_id

        CROSS JOIN crime_max cm
        CROSS JOIN report_max rm
        CROSS JOIN news_max nm
    )

    SELECT
        s.id,
        s.source,
        s.target,
        s.safety_score,

        ST_X(v1.the_geom) AS x1,
        ST_Y(v1.the_geom) AS y1,
        ST_X(v2.the_geom) AS x2,
        ST_Y(v2.the_geom) AS y2,

        CASE
            WHEN {crime_filter} THEN -1
            ELSE {cost_expr}
        END AS cost,

        CASE
            WHEN s.base_rev < 0 OR {crime_filter} THEN -1
            ELSE {cost_expr}
        END AS reverse_cost

    FROM scored s

    JOIN osm_roads_vertices_pgr v1
        ON s.source = v1.id

    JOIN osm_roads_vertices_pgr v2
        ON s.target = v2.id

    WHERE s.base_cost > 0

    AND s.source IN (
        SELECT node FROM main_component_nodes
    )

    AND s.target IN (
        SELECT node FROM main_component_nodes
    )
    """
