import unittest

from mobile_api.geofence import (
    GeofenceError,
    GeofencePolicy,
    verify_location,
)


class GeofenceTests(unittest.TestCase):
    def setUp(self):
        # Synthetic coordinates, NOT the WCCR location.
        self.policy = GeofencePolicy(
            latitude=34.0,
            longitude=-118.0,
            radius_m=100,
            max_accuracy_m=35,
        )

    def test_center_allowed(self):
        r = verify_location(self.policy, 34.0, -118.0, 10)
        self.assertTrue(r.allowed)

    def test_outside_denied(self):
        r = verify_location(self.policy, 34.01, -118.0, 10)
        self.assertFalse(r.allowed)

    def test_poor_accuracy_denied(self):
        r = verify_location(self.policy, 34.0, -118.0, 80)
        self.assertEqual(r.reason, "GPS_ACCURACY_INSUFFICIENT")

    def test_uncertainty_crosses_boundary(self):
        r = verify_location(self.policy, 34.0007, -118.0, 30)
        self.assertFalse(r.allowed)

    def test_missing_coordinates(self):
        with self.assertRaises(GeofenceError):
            verify_location(self.policy, None, -118.0, 10)

    def test_nan_denied(self):
        with self.assertRaises(GeofenceError):
            verify_location(self.policy, float("nan"), -118.0, 10)

    def test_boolean_denied(self):
        with self.assertRaises(GeofenceError):
            verify_location(self.policy, True, -118.0, 10)

    def test_invalid_policy(self):
        with self.assertRaises(GeofenceError):
            GeofencePolicy(999, -118.0)

    def test_zero_accuracy_center(self):
        r = verify_location(self.policy, 34.0, -118.0, 0)
        self.assertTrue(r.allowed)


if __name__ == "__main__":
    unittest.main()