# SafeRoute real integration and functional testing

The existing fast suite uses mocks for deterministic unit tests. The tests in
`test_functional_postgis.py` are different: they connect to a real PostgreSQL
database with PostGIS, perform committed INSERT/UPDATE/DELETE operations, call
the Flask API, and read the persisted results back.

## 1. Create a dedicated test database

**Never run write integration tests against production or your normal
development database.** Use a disposable clone of a development/staging
SafeRoute database. It must contain:
- PostGIS and pgRouting extensions
- The base SafeRoute schema (`osm_roads`, `osm_roads_vertices_pgr`,
  `main_component_nodes`, `user_feedback`, crime/lighting tables)
- Migrations 003, 004 and 006
- A loaded OSM road graph for report snapping and routing E2E tests

Example (run as a PostgreSQL administrator; substitute your development DB):

```bash
createdb -T YOUR_DEVELOPMENT_DB saferoute_test
```

If your PostgreSQL setup cannot clone a database with `createdb -T`, create a
new database and restore a development/staging dump into it. Do not use a
production database as the source unless your organization's backup policy
explicitly permits it.

## 2. Configure the test-only connection

From `backend/`, export the dedicated test credentials:

```bash
export SAFEROUTE_TEST_DB_NAME=saferoute_test
export SAFEROUTE_TEST_DB_USER=postgres
export SAFEROUTE_TEST_DB_PASSWORD='YOUR_TEST_PASSWORD'
export SAFEROUTE_TEST_DB_HOST=127.0.0.1
export SAFEROUTE_TEST_DB_PORT=5432
```

The fixture refuses write tests unless the database name ends in `_test` or
starts with `test_`. It overrides the app's shared connection pool only for
the test session and restores the original pool afterward.

## 3. Run fast unit/API tests

```bash
python -m pytest -v -m "not integration"
```

## 4. Run real database integration tests

```bash
python -m pytest -v -m integration
```

The suite tests:
- PostGIS availability and spatial SQL
- Report API: INSERT -> nearby SELECT -> status UPDATE -> visibility check -> DELETE
- Report snapping and materialized-view aggregate refresh
- Feedback API: real INSERT -> committed row read-back
- News-crime report INSERT -> UPDATE -> SELECT -> DELETE
- Database CHECK and UNIQUE constraints
- Invalid report rejection without persistence
- Optional real pgRouting endpoint test

For a real route calculation, configure a known connected pair in your OSM
test graph:

```bash
export SAFEROUTE_TEST_SRC_LAT=12.9
export SAFEROUTE_TEST_SRC_LON=77.6
export SAFEROUTE_TEST_DST_LAT=12.91
export SAFEROUTE_TEST_DST_LON=77.61
```

Replace these example coordinates with two locations known to be connected in
your imported graph. The route test is skipped if they are not configured.

## 5. Coverage

Keep integration and unit coverage separate so it is clear what runs against
mocks and what runs against PostgreSQL:

```bash
coverage erase
coverage run --source=app,routing,cost_engine,heuristic,reports,ml_model,cache_refresh -m pytest -m "not integration"
coverage report -m

coverage erase
coverage run --source=app,routing,cost_engine,heuristic,reports,ml_model,cache_refresh -m pytest -m integration
coverage report -m
```

Do not combine the two percentages without stating which tests ran. Coverage is
not a substitute for correctness or data-integrity assertions.

## 6. Safety and cleanup

- Test rows use a unique `pytest-<uuid>` session ID.
- Report and feedback rows are deleted by that session ID after each test.
- News test articles use a unique synthetic URL and are deleted in `finally`.
- Tests that update materialized views require migration 006 and its unique
  indexes.
- These are committed writes followed by explicit cleanup, not one outer
  transaction: the application commits internally and uses a connection pool.
- Use a disposable database so an interrupted test run cannot leave unwanted
  records in a real environment.
