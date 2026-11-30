"""Regression tests for SafeRoute's dynamic routing-cost SQL."""
import cost_engine


def test_cost_sql_uses_all_four_user_weights():
    sql = cost_engine.build_cost_sql(0.11, 0.22, 0.33, 0.44)
    assert "0.11" in sql
    assert "0.22" in sql
    assert "0.33" in sql
    assert "0.44" in sql


def test_cost_sql_uses_cached_aggregates_not_recomputing_raw_tables():
    sql = cost_engine.build_cost_sql()
    assert "mv_crime_agg" in sql
    assert "mv_report_agg" in sql
    assert "mv_news_agg" in sql
    assert "mv_dead_end_nodes" in sql


def test_report_categories_cover_project_issue_types():
    sql = cost_engine._report_category_case()
    for issue_type in cost_engine.REPORT_CATEGORY:
        assert f"WHEN '{issue_type}'" in sql


def test_report_and_news_severity_cases_include_all_levels():
    report_sql = cost_engine._report_severity_case()
    news_sql = cost_engine._news_severity_case()
    for severity in ("low", "medium", "high"):
        assert f"WHEN '{severity}'" in report_sql
        assert f"WHEN '{severity}'" in news_sql


def test_highway_case_has_fallback_for_unknown_road_types():
    sql = cost_engine._highway_case()
    assert "ELSE" in sql
    assert str(cost_engine.DEFAULT_HIGHWAY_PENALTY) in sql


def test_safety_mode_hard_excludes_crime_linked_roads():
    from cost_engine import build_cost_sql
    sql = build_cost_sql(avoid_crime=True)
    assert "crime_blocked" in sql
    assert "crime_road_link hard_crime" in sql
    assert "THEN -1" in sql
