import unittest
import os
from unittest.mock import patch

os.environ.setdefault("DB_NAME", "saferoute_test")
os.environ.setdefault("DB_USER", "test_user")
os.environ.setdefault("DB_PASSWORD", "test_password")

import reports
import heuristic
import ml_model


class ReportValidationTests(unittest.TestCase):
    def test_invalid_issue_type_rejected_before_database(self):
        with patch("reports.get_conn", side_effect=AssertionError("DB must not be called")):
            with self.assertRaisesRegex(ValueError, "issue_type"):
                reports.create_report(latitude=12.9, longitude=77.6, issue_type="invalid")

    def test_invalid_severity_rejected_before_database(self):
        with patch("reports.get_conn", side_effect=AssertionError("DB must not be called")):
            with self.assertRaisesRegex(ValueError, "severity"):
                reports.create_report(latitude=12.9, longitude=77.6,
                                     issue_type="pothole", severity="urgent")

    def test_non_numeric_coordinates_rejected(self):
        with patch("reports.get_conn", side_effect=AssertionError("DB must not be called")):
            with self.assertRaisesRegex(ValueError, "numeric"):
                reports.create_report(latitude="north", longitude=77.6, issue_type="pothole")

    def test_latitude_and_longitude_bounds(self):
        for lat, lon in [(91, 0), (-91, 0), (0, 181), (0, -181)]:
            with self.subTest(lat=lat, lon=lon):
                with patch("reports.get_conn", side_effect=AssertionError("DB must not be called")):
                    with self.assertRaisesRegex(ValueError, "out of range"):
                        reports.create_report(latitude=lat, longitude=lon, issue_type="pothole")

    def test_issue_type_and_severity_are_case_normalized(self):
        # Validation succeeds and reaches DB after normalization.
        with patch("reports.get_conn", side_effect=RuntimeError("database reached")):
            with self.assertRaisesRegex(RuntimeError, "database reached"):
                reports.create_report(latitude="12.9", longitude="77.6",
                                     issue_type=" POTHOLE ", severity=" HIGH ")


class HeuristicTests(unittest.TestCase):
    def test_haversine_same_point_is_zero(self):
        self.assertAlmostEqual(heuristic._haversine_m(12.0, 77.0, 12.0, 77.0), 0.0)

    def test_haversine_distance_is_symmetric(self):
        a = heuristic._haversine_m(12.0, 77.0, 13.0, 78.0)
        b = heuristic._haversine_m(13.0, 78.0, 12.0, 77.0)
        self.assertAlmostEqual(a, b, places=6)

    def test_haversine_positive_for_distinct_points(self):
        self.assertGreater(heuristic._haversine_m(12.0, 77.0, 12.1, 77.1), 0)

    def test_heuristic_factor_cap(self):
        with patch("heuristic._lookup_zone", return_value={"crime_idx": 1.0, "lighting_idx": 0.0}):
            factor = heuristic.heuristic(12.0, 77.0, 13.0, 78.0, hour=23, mode="safe")
        self.assertGreaterEqual(factor, 1.0)
        self.assertLessEqual(factor, heuristic.MAX_MULTIPLIER)


class MLFeatureTests(unittest.TestCase):
    def test_feature_vector_length(self):
        row = {"route_length": 4.2, "trip_duration": 15, "hour": 21,
               "day_of_week": 5, "time_of_day": "night", "route_options": "safe"}
        self.assertEqual(len(ml_model._row_to_features(row)), len(ml_model.FEATURE_NAMES))

    def test_missing_numeric_values_use_sentinel(self):
        row = {"route_length": None, "trip_duration": None, "hour": None,
               "day_of_week": None, "time_of_day": None, "route_options": None}
        features = ml_model._row_to_features(row)
        self.assertEqual(features[:4], [-1.0, -1.0, 12.0, 3.0])

    def test_combined_mode_string_matches_modes(self):
        row = {"route_length": 1, "trip_duration": 2, "hour": 12,
               "day_of_week": 3, "time_of_day": "afternoon",
               "route_options": "safe+fastest"}
        features = ml_model._row_to_features(row)
        mode_features = features[8:]
        self.assertEqual(mode_features, [1.0, 1.0, 0.0, 0.0])

    def test_fast_rating_weight(self):
        self.assertEqual(ml_model._sample_weight({"rating_duration_s": 1}),
                         ml_model.FAST_SUBMIT_WEIGHT)

    def test_normal_rating_weight(self):
        self.assertEqual(ml_model._sample_weight({"rating_duration_s": 10}), 1.0)


if __name__ == "__main__":
    unittest.main()
