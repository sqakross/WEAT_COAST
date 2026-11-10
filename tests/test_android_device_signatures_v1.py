import copy
import unittest
from uuid import uuid4

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
)

from mobile_api.device_signatures import (
    DeviceSignatureError,
    canonical_event_bytes,
    verify_device_signature,
)


class DeviceSignatureTests(unittest.TestCase):
    def setUp(self):
        self.private = Ed25519PrivateKey.generate()
        self.public = self.private.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        self.event = {
            "event_id": str(uuid4()),
            "device_id": str(uuid4()),
            "action": "clock_in",
            "occurred_at": "2026-11-04T16:00:00Z",
            "latitude": 34.0,
            "longitude": -118.0,
            "accuracy_m": 10.0,
        }

    def signed(self, event=None):
        return self.private.sign(
            canonical_event_bytes(event or self.event)
        )

    def test_valid_signature(self):
        self.assertTrue(
            verify_device_signature(
                self.public, self.event, self.signed()
            )
        )

    def test_modified_action_denied(self):
        changed = copy.deepcopy(self.event)
        changed["action"] = "clock_out"
        self.assertFalse(
            verify_device_signature(
                self.public, changed, self.signed()
            )
        )

    def test_modified_location_denied(self):
        changed = copy.deepcopy(self.event)
        changed["latitude"] = 35.0
        self.assertFalse(
            verify_device_signature(
                self.public, changed, self.signed()
            )
        )

    def test_modified_timestamp_denied(self):
        changed = copy.deepcopy(self.event)
        changed["occurred_at"] = "2026-11-04T17:00:00Z"
        self.assertFalse(
            verify_device_signature(
                self.public, changed, self.signed()
            )
        )

    def test_other_device_key_denied(self):
        other = Ed25519PrivateKey.generate()
        signature = other.sign(
            canonical_event_bytes(self.event)
        )
        self.assertFalse(
            verify_device_signature(
                self.public, self.event, signature
            )
        )

    def test_unknown_field_denied(self):
        changed = copy.deepcopy(self.event)
        changed["user_id"] = 1
        with self.assertRaises(DeviceSignatureError):
            canonical_event_bytes(changed)

    def test_invalid_timestamp_denied(self):
        changed = copy.deepcopy(self.event)
        changed["occurred_at"] = "yesterday"
        with self.assertRaises(DeviceSignatureError):
            canonical_event_bytes(changed)

    def test_invalid_public_key(self):
        with self.assertRaises(DeviceSignatureError):
            verify_device_signature(
                b"short", self.event, self.signed()
            )

    def test_invalid_signature_length(self):
        with self.assertRaises(DeviceSignatureError):
            verify_device_signature(
                self.public, self.event, b"short"
            )

    def test_canonical_order(self):
        reversed_event = dict(reversed(list(self.event.items())))
        self.assertEqual(
            canonical_event_bytes(self.event),
            canonical_event_bytes(reversed_event),
        )


if __name__ == "__main__":
    unittest.main()