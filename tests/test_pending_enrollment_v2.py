import sqlite3
import unittest
import uuid
from mobile_api.pending_enrollment_v2 import (
    create_schema, create_request, decide, EnrollmentError
)

class EnrollmentTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        create_schema(self.conn)
        self.request_id = create_request(
            self.conn, 6, str(uuid.uuid4())
        )

    def tearDown(self):
        self.conn.close()

    def test_approve(self):
        self.assertEqual(
            decide(self.conn, self.request_id, 1, True),
            "approved"
        )

    def test_reject(self):
        self.assertEqual(
            decide(self.conn, self.request_id, 1, False),
            "rejected"
        )

    def test_self_approval_denied(self):
        with self.assertRaises(EnrollmentError):
            decide(self.conn, self.request_id, 6, True)

    def test_double_approval_denied(self):
        decide(self.conn, self.request_id, 1, True)
        with self.assertRaises(EnrollmentError):
            decide(self.conn, self.request_id, 1, True)

if __name__ == "__main__":
    unittest.main()