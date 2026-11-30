# SafeRoute backend tests

## Run the fast regression suite

From `build6/backend` with the project's virtual environment activated:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest -v
coverage run --source=app,routing,cost_engine,heuristic,reports,ml_model,cache_refresh -m pytest
coverage report -m
```

The added tests focus on SafeRoute-specific behavior: four route modes and their
weight profiles, dynamic cost SQL, Flask route/report/AI contracts, and cache
refresh commit/rollback behavior. Database collaborators are mocked, so these
tests do not require a running PostGIS instance. Import dependencies from
`requirements.txt` are still required.

## Separate real-database integration tests

The tests above do **not** prove that pgRouting or PostGIS queries work against
your actual Bengaluru road graph. Keep those as a separate integration stage
using a disposable test database with all migrations applied. Never point
integration tests at production.

High-value DB integration scenarios:
- Snap source/destination to graph nodes and verify no-route behavior.
- Compare route geometry, length and ETA for known fixture nodes.
- Submit reports within and beyond `SNAP_MAX_DISTANCE_M`.
- Verify `reports_near_coords` and `reports_nearby` spatial filters.
- Refresh materialized views after report/news inserts and verify updated
  aggregates.
- Verify feedback persistence and learned weights after seeded feedback.

## Important

Coverage is a diagnostic, not a quality score. Prioritize assertions on route
properties, weight profiles, spatial boundaries, fallback behavior and
transaction cleanup. Do not add broad tests that only execute lines without
checking meaningful outcomes.
