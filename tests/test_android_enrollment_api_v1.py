import unittest

from flask import Flask

from mobile_api.enrollment_api_v1 import mobile_enrollment_bp


class EnrollmentApiTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.secret_key = "isolated-test-only"
        self.app.register_blueprint(mobile_enrollment_bp)
        self.client = self.app.test_client()

    def test_unauthenticated_csrf_denied(self):
        response = self.client.get("/api/mobile/admin/csrf")
        self.assertEqual(response.status_code, 403)

    def test_unauthenticated_begin_denied(self):
        response = self.client.post(
            "/api/mobile/admin/enrollment/begin",
            json={},
        )
        self.assertEqual(response.status_code, 403)

    def test_unauthenticated_confirm_denied(self):
        response = self.client.post(
            "/api/mobile/admin/enrollment/confirm",
            json={},
        )
        self.assertEqual(response.status_code, 403)

    def test_unauthenticated_revoke_denied(self):
        response = self.client.post(
            "/api/mobile/admin/device/revoke",
            json={},
        )
        self.assertEqual(response.status_code, 403)

    def test_unauthenticated_devices_denied(self):
        response = self.client.get(
            "/api/mobile/admin/devices/101"
        )
        self.assertEqual(response.status_code, 403)

    def test_no_html_redirect(self):
        response = self.client.get("/api/mobile/admin/csrf")
        self.assertTrue(response.is_json)
        self.assertFalse(response.status_code in (301, 302))


if __name__ == "__main__":
    unittest.main()
