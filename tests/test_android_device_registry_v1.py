import unittest
from uuid import uuid4

from mobile_api.device_registry import (
    DeviceRecord,
    DeviceRegistryError,
    can_register,
    can_use_device,
    replacement_requires_revocation,
    validate_registry,
)


class DeviceRegistryTests(unittest.TestCase):
    def setUp(self):
        self.device_id = str(uuid4())
        self.key = bytes(range(32))
        self.active = DeviceRecord(
            101, self.device_id, self.key, "active"
        )

    def test_first_registration_allowed(self):
        self.assertTrue(can_register([], 101, self.device_id))

    def test_second_active_device_denied(self):
        self.assertFalse(
            can_register([self.active], 101, str(uuid4()))
        )

    def test_active_device_allowed(self):
        self.assertTrue(
            can_use_device(
                [self.active], 101, self.device_id, self.key
            )
        )

    def test_wrong_employee_denied(self):
        self.assertFalse(
            can_use_device(
                [self.active], 102, self.device_id, self.key
            )
        )

    def test_wrong_key_denied(self):
        self.assertFalse(
            can_use_device(
                [self.active], 101, self.device_id, b"x" * 32
            )
        )

    def test_revoked_device_denied(self):
        revoked = DeviceRecord(
            101, self.device_id, self.key, "revoked"
        )
        self.assertFalse(
            can_use_device(
                [revoked], 101, self.device_id, self.key
            )
        )
        self.assertTrue(
            can_register([revoked], 101, str(uuid4()))
        )

    def test_replacement_requires_revocation(self):
        self.assertTrue(
            replacement_requires_revocation([self.active], 101)
        )

    def test_duplicate_active_employee_rejected(self):
        second = DeviceRecord(
            101, str(uuid4()), b"y" * 32, "active"
        )
        with self.assertRaises(DeviceRegistryError):
            validate_registry([self.active, second])

    def test_duplicate_device_id_rejected(self):
        second = DeviceRecord(
            102, self.device_id, b"y" * 32, "active"
        )
        with self.assertRaises(DeviceRegistryError):
            validate_registry([self.active, second])

    def test_invalid_public_key_rejected(self):
        bad = DeviceRecord(
            101, str(uuid4()), b"short", "active"
        )
        with self.assertRaises(DeviceRegistryError):
            validate_registry([bad])


if __name__ == "__main__":
    unittest.main()