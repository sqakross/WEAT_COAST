
import unittest
from unittest.mock import patch
from flask import Flask

from mobile_api.enrollment_http_v27 import (
    mobile_enrollment_v27_bp,
    mobile_enrollment_admin_v27_bp,
)


class EnrollmentHTTPV27Tests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.secret_key = "test-only"
        self.app.register_blueprint(mobile_enrollment_v27_bp)
        self.app.register_blueprint(mobile_enrollment_admin_v27_bp)
        self.client = self.app.test_client()

    def test_status_requires_auth(self):
        response = self.client.get(
            "/api/mobile/v2/enrollment/status/"
            "550e8400-e29b-41d4-a716-446655440000"
        )
        self.assertEqual(response.status_code, 401)

    def test_challenge_requires_auth(self):
        response = self.client.post(
            "/api/mobile/v2/enrollment/challenge",
            json={},
        )
        self.assertEqual(response.status_code, 401)

    def test_activation_requires_auth(self):
        response = self.client.post(
            "/api/mobile/v2/enrollment/activate",
            json={},
        )
        self.assertEqual(response.status_code, 401)

    def test_admin_guard_blocks(self):
        with patch(
            "mobile_api.enrollment_http_v27._admin_guard",
            return_value=({"error": "Forbidden"}, 403),
        ):
            response = self.client.post(
                "/api/mobile/admin/v2/enrollment/decision",
                json={},
            )
        self.assertEqual(response.status_code, 403)

    def test_invalid_admin_decision(self):
        with patch(
            "mobile_api.enrollment_http_v27._admin_guard",
            return_value=None,
        ):
            response = self.client.post(
                "/api/mobile/admin/v2/enrollment/decision",
                json={"request_id": "invalid", "approve": True},
            )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
