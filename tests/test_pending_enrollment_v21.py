import sqlite3
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from mobile_api.pending_enrollment_v21 import (
    create_schema, create_request, decide, EnrollmentV21Error
)
from mobile_api.enrollment_policy import EnrollmentAccessDenied


class EnrollmentV21Tests(unittest.TestCase):

    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        create_schema(self.conn)

        key = ec.generate_private_key(ec.SECP256R1())
        self.public_key = key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo
        )

        self.device_id = str(uuid.uuid4())
        self.request_id = create_request(
            self.conn, 12, self.device_id, self.public_key
        )
        self.admin = SimpleNamespace(
            id=1, role="superadmin", is_authenticated=True
        )

    def tearDown(self):
        self.conn.close()

    def test_approve(self):
        self.assertEqual(
            decide(self.conn, self.request_id, self.admin, True),
            "approved"
        )

    def test_reject(self):
        self.assertEqual(
            decide(self.conn, self.request_id, self.admin, False),
            "rejected"
        )

    def test_double_approval_denied(self):
        decide(self.conn, self.request_id, self.admin, True)
        with self.assertRaises(EnrollmentV21Error):
            decide(self.conn, self.request_id, self.admin, True)

    def test_self_approval_denied(self):
        self.admin.id = 12
        with self.assertRaises(EnrollmentAccessDenied):
            decide(self.conn, self.request_id, self.admin, True)

    def test_unauthorized_admin_denied(self):
        self.admin.role = "technician"
        with patch(
            "services.erp_access_service."
            "ErpAccessService.get_override",
            return_value=None
        ):
            with self.assertRaises(EnrollmentAccessDenied):
                decide(self.conn, self.request_id, self.admin, True)

    def test_delegated_admin_allowed(self):
        self.admin.role = "admin"
        with patch(
            "services.erp_access_service."
            "ErpAccessService.get_override",
            return_value="ALLOW"
        ):
            self.assertEqual(
                decide(self.conn, self.request_id, self.admin, True),
                "approved"
            )

    def test_second_open_request_denied(self):
        with self.assertRaises(sqlite3.IntegrityError):
            create_request(
                self.conn, 12, str(uuid.uuid4()), self.public_key
            )

    def test_key_fingerprint_saved(self):
        import hashlib
        row = self.conn.execute("""
            SELECT public_key, key_fingerprint
            FROM mobile_pending_enrollment_v21
            WHERE request_id=?
        """, (self.request_id,)).fetchone()

        self.assertEqual(row[0], self.public_key)
        self.assertEqual(
            row[1], hashlib.sha256(self.public_key).digest()
        )

    def test_invalid_public_key_denied(self):
        with self.assertRaises(ValueError):
            create_request(
                self.conn, 15, str(uuid.uuid4()), b"invalid"
            )

    def test_invalid_decision_denied(self):
        with self.assertRaises(EnrollmentV21Error):
            decide(self.conn, self.request_id, self.admin, 1)


if __name__ == "__main__":
    unittest.main()