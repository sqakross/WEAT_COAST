import unittest
from uuid import uuid4

from mobile_api.contracts import (
    MobileValidationError,
    parse_clock_request,
)


class MobileFoundationTests(unittest.TestCase):
    def valid(self):
        return {
            "event_id": str(uuid4()),
            "action": "clock_in",
            "latitude": 34.0,
            "longitude": -118.0,
            "accuracy_m": 12.0,
        }

    def test_valid_clock_in(self):
        self.assertEqual(
            parse_clock_request(self.valid()).action,
            "clock_in",
        )

    def test_valid_clock_out(self):
        data = self.valid()
        data["action"] = "clock_out"
        self.assertEqual(
            parse_clock_request(data).action,
            "clock_out",
        )

    def test_invalid_action(self):
        data = self.valid()
        data["action"] = "admin_override"
        with self.assertRaises(MobileValidationError):
            parse_clock_request(data)

    def test_unknown_field(self):
        data = self.valid()
        data["user_id"] = 100
        with self.assertRaises(MobileValidationError):
            parse_clock_request(data)

    def test_invalid_coordinates(self):
        data = self.valid()
        data["latitude"] = 999
        with self.assertRaises(MobileValidationError):
            parse_clock_request(data)

    def test_invalid_accuracy(self):
        data = self.valid()
        data["accuracy_m"] = -1
        with self.assertRaises(MobileValidationError):
            parse_clock_request(data)

    def test_boolean_coordinate(self):
        data = self.valid()
        data["latitude"] = True
        with self.assertRaises(MobileValidationError):
            parse_clock_request(data)

    def test_invalid_uuid(self):
        data = self.valid()
        data["event_id"] = "fake"
        with self.assertRaises(MobileValidationError):
            parse_clock_request(data)

    def test_missing_field(self):
        data = self.valid()
        del data["longitude"]
        with self.assertRaises(MobileValidationError):
            parse_clock_request(data)


if __name__ == "__main__":
    unittest.main()