# SafeRoute — Software Testing Plan

## 1. Purpose and scope
Validate the SafeRoute route recommendation system end-to-end: route computation (safe/fastest/optimal/shortest modes), map display, issue reporting and road snapping, community-report overlays, feedback and learning, AI satisfaction predictions, AI route briefing, caching, and the Flask API / React web client / mobile client. Database-backed tests require a test PostgreSQL instance with PostGIS, pgRouting, and the project migrations/data loaded.

## 2. Testing activities and timeline
Suggested two-week test cycle; durations can be shifted to match the project calendar.

| Phase | Timeline | Activities | Deliverable / exit criterion |
|---|---|---|---|
| Test planning | Day 1 | Review requirements, risks, acceptance criteria; prepare test cases and test data | Approved test plan and traceability list |
| Unit testing | Days 1–3 | Test input validation, coordinate bounds, distance/heuristic calculations, ML feature engineering, sample weights, utility functions | Unit suite passes; defects logged |
| API & integration testing | Days 4–6 | Test Flask endpoints with Postman; integrate API, PostgreSQL/PostGIS/pgRouting, cache views, news/reports, ML and briefing services | API contracts and DB interactions verified |
| System / functional testing | Days 7–8 | Test complete user journeys on web and mobile: enter source/destination, choose mode, compare routes, report issue, view overlay, submit feedback | All critical user flows pass |
| Non-functional testing | Days 9–10 | Performance/load, security, usability, compatibility, reliability and error-handling checks | Results recorded against acceptance thresholds |
| Regression & UAT | Days 11–12 | Re-run automated checks after fixes; team walkthrough and stakeholder acceptance | No open critical/high defects; sign-off |
| Buffer / release | Days 13–14 | Fix, retest, prepare evidence and release notes | Tested build and final test report |

## 3. Test methods and rationale

### Functional testing
- **Unit testing:** isolated functions (validation, heuristic, ML feature mapping). Fast feedback and precise defect localization.
- **Integration testing:** Flask endpoints with PostgreSQL/PostGIS/pgRouting, materialized views, report snapping, cache refresh, ML and briefing dependencies. Detects contract and data-flow defects.
- **System / end-to-end testing:** complete web/mobile journeys and map behavior. Verifies the application as users experience it.
- **Regression testing:** rerun previously passed automated cases after code changes. Prevents fixes from breaking route/report/feedback features.
- **Acceptance testing (UAT):** demonstrate project requirements to the guide/team; confirm outputs and usability meet agreed expectations.
- **Exploratory testing:** manually probe edge cases (same source/destination, unreachable nodes, missing GPS permission, empty reports, API outage).

### Non-functional testing
- **Performance/load:** measure API response time and throughput under concurrent route requests; inspect query plans and cache behavior. Use Locust or JMeter.
- **Security:** validate request data, admin-token protection, secrets excluded from source, CORS allowlist, error responses and dependency vulnerabilities. Use OWASP ZAP and pip/npm audit.
- **Usability/accessibility:** assess clarity of route alternatives, issue-report form, map legend and error feedback; keyboard and screen-reader checks.
- **Compatibility:** test current Chrome/Firefox/Edge, Android device/emulator and responsive viewports.
- **Reliability/recovery:** check graceful behavior when DB, external news API, ML model or LLM key/service is unavailable; confirm routing remains usable when optional AI is down.
- **Data integrity:** verify coordinates, report status, rating bounds, road association and cache refresh results persist correctly.

## 4. Test environment
- **Backend:** Python 3.x, Flask test server, isolated test configuration and environment variables.
- **Database:** dedicated PostgreSQL test database with PostGIS and pgRouting; apply migrations in order and load a representative Bengaluru South road graph/crime/lighting/report fixture. Never run destructive tests against production.
- **Web:** Node.js 18+, npm, Vite React app; browsers on a separate client machine or test runner.
- **Mobile:** Expo development build and Android emulator/physical device; location permission and GPS test scenarios.
- **Network:** local/staging network with controllable latency or service stubs for external NewsAPI/LLM calls.
- **Test data:** synthetic coordinates/roads, seeded issue reports and feedback; anonymized only if real data is used.
- **Isolation:** test DB reset/fixtures, API secrets from environment, no production keys.

## 5. Team roles and responsibilities
Assign these roles to available project members (roles may be combined for a small team).

| Role | Responsibility |
|---|---|
| Test lead / coordinator | Test plan, schedule, case review, defect triage, coverage and final report |
| Backend/API tester | Flask endpoint, validation, route modes, reports, feedback, ML/AI service integration |
| Database tester | PostgreSQL/PostGIS/pgRouting queries, migrations, spatial snapping, cache consistency and data integrity |
| Web/mobile tester | React UI, map interaction, responsive layout, GPS permissions and device/browser compatibility |
| Automation engineer | Pytest suite, API automation, CI pipeline and regression execution |
| Performance/security tester | Load tests, latency profiling, security scans and risk reporting |
| Developer(s) | Fix defects, code review and unit tests for changed logic |

## 6. Representative test cases

| ID | Scenario / test | Expected result | Type |
|---|---|---|---|
| UT-01 | Report submission with unsupported issue type | Validation error; database is not called | Unit |
| UT-02 | Report with severity outside low/medium/high | Validation error | Unit |
| UT-03 | Latitude/longitude nonnumeric or outside [-90,90]/[-180,180] | Clear validation error; no insert | Unit |
| UT-04 | Haversine same point and symmetric points | Zero for same point; symmetric distance | Unit |
| UT-05 | Heuristic at night, low lighting, high crime | Factor remains within documented cap | Unit |
| UT-06 | ML feature vector with missing values and combined mode string | Correct fixed-length vector and sentinel/one-hot features | Unit |
| API-01 | POST route with valid source/destination | Route response has valid geometry and properties | Integration |
| API-02 | Missing source or destination / malformed JSON | HTTP 400 with meaningful error | Integration |
| API-03 | Unreachable or invalid snapped nodes | No-route response; server remains healthy | Integration |
| API-04 | Submit valid report near road | Report saved and road snapped within 60 m threshold | Integration |
| API-05 | Submit report far from road | Report saved with no road association; no routing influence | Integration |
| API-06 | Fetch nearby/route reports with issue filter | Only pending/verified matching reports in radius returned | Integration |
| API-07 | Submit feedback rating 1 and 5; then 0 and 6 | Valid boundary ratings accepted; invalid ratings rejected | Integration |
| API-08 | Cache status and report-driven refresh | View status available and refreshed values consistent | Integration |
| API-09 | AI model below 15 training rows | No prediction returned; routing still works | Integration |
| API-10 | LLM briefing without API key / upstream failure | Graceful unavailable/error response; route result unaffected | Integration |
| SYS-01 | Select source and destination; request safe/fastest/optimal/shortest | Routes are shown with correctly labeled mode and map geometry | System |
| SYS-02 | Toggle community report layer | Pending/verified issue markers appear/disappear | System |
| SYS-03 | Submit report from web/mobile | Form validates, success shown, report appears in map layer | System |
| SYS-04 | Feedback submission and model retrain | Feedback persists; retraining status and predictions are handled correctly | System |
| SYS-05 | Deny device location permission | User can manually enter endpoints; informative prompt displayed | System |
| NF-01 | 50 concurrent route requests on staging | Record p95 latency/error rate; agree threshold before execution | Performance |
| NF-02 | Invalid payloads and unauthorized admin request | Reject safely; no secret or stack trace leaked | Security |
| NF-03 | DB / NewsAPI / AI service unavailable | Graceful fallback; core route flow does not crash | Reliability |
| NF-04 | Chrome, Firefox, Edge and Android viewport | Core workflows and map controls remain usable | Compatibility |

*Performance thresholds should be agreed and recorded before execution; do not report an unmeasured target as a result.*

## 7. Tools
- **Pytest / Python unittest (open source):** backend unit tests and fixtures.
- **Postman (free tier) / Newman (open source):** API collection and repeatable API regression.
- **Playwright (open source):** browser end-to-end and cross-browser automation.
- **Locust (open source) or Apache JMeter (open source):** load and performance tests.
- **OWASP ZAP (open source):** baseline web security scan.
- **GitHub Actions (free/open-source runner options):** execute unit tests and frontend build on push/PR.
- **Coverage.py (open source):** Python coverage measurement.
- **Manual device testing / Android Emulator / Expo:** GPS permission, map interaction and mobile UI checks.

Automation is most valuable for stable unit/API/regression cases. Exploratory, usability and acceptance checks remain manual.

## 8. Benefits and drawbacks
**Benefits**
- Finds defects earlier and lowers debugging/rework cost.
- Confirms critical route and reporting flows and reduces regression risk.
- Automated tests provide repeatable evidence and speed up team validation.
- Integration and non-functional checks reveal database, performance, security and dependency risks.
- Clear role allocation and test artifacts improve traceability and project demonstration quality.

**Drawbacks / limitations**
- Test setup requires a representative spatial database and fixtures; environment differences can cause false failures.
- End-to-end map/GPS tests can be flaky due to browser/device location and network variability.
- Load/security testing takes time and must be isolated from production.
- External news and LLM services may be rate-limited or unavailable; use mocks for deterministic tests.
- Test maintenance grows as APIs/UI change; passing tests do not prove all real-world roads or safety conditions are accurate.
- Coverage percentage alone does not indicate test quality; include risk-based scenarios and manual review.

## 9. Execution
From the backend directory:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest coverage
python -m pytest -v
coverage run -m pytest
coverage report -m
```

The included unit suite is designed to avoid database writes. Integration/system cases require the isolated PostGIS/pgRouting environment described above. Record each case as Pass/Fail/Blocked, attach evidence, log defects with severity and reproduction steps, and rerun impacted regression cases after fixes.
