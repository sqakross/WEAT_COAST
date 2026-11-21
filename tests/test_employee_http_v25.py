import unittest
from unittest.mock import patch
from types import SimpleNamespace
from flask import Flask

from mobile_api.employee_http_v25 import (
    mobile_employee_v25_bp,
)


class MobileHTTPTests(unittest.TestCase):

    def setUp(self):
        self.app = Flask(__name__)
        self.app.secret_key = "test-secret-only"
        self.app.register_blueprint(mobile_employee_v25_bp)
        self.client = self.app.test_client()
        self.limiter = patch(
            "mobile_api.employee_http_v25._throttled",
            return_value=False,
        )
        self.limiter_mock = self.limiter.start()

        self.token_issuer = patch(
            "mobile_api.employee_http_v25.issue_token"
        )
        self.token_issuer.start()
        self.addCleanup(self.token_issuer.stop)
        self.token_db_path = patch(
            "mobile_api.employee_http_v25._rate_limit_db_path",
            return_value="isolated-test.db"
        )
        self.token_db_path.start()
        self.addCleanup(self.token_db_path.stop)
        self.addCleanup(self.limiter.stop)

    def test_login_requires_json(self):
        response = self.client.post(
            "/api/mobile/v2/login", data="bad"
        )
        self.assertEqual(response.status_code, 415)

    def test_login_rejects_invalid_credentials(self):
        from mobile_api.employee_auth_v2 import (
            MobileAuthenticationError,
        )

        with patch(
            "mobile_api.employee_http_v25.authenticate_employee",
            side_effect=MobileAuthenticationError("Invalid credentials"),
        ):
            response = self.client.post(
                "/api/mobile/v2/login",
                json={
                    "username": "employee",
                    "password": "wrong",
                },
            )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(
            response.json["error"], "Invalid credentials"
        )
        self.assertNotIn("access_token", response.json)

    def test_unexpected_auth_error_fails_closed(self):
        with patch(
            "mobile_api.employee_http_v25.authenticate_employee",
            side_effect=RuntimeError("Unexpected internal failure"),
        ):
            response = self.client.post(
                "/api/mobile/v2/login",
                json={
                    "username": "employee",
                    "password": "correct",
                },
            )

        self.assertEqual(response.status_code, 500)
        self.assertNotIn(
            "access_token",
            response.get_json(silent=True) or {}
        )

    def test_login_success(self):
        user = SimpleNamespace(id=12)
        with patch(
            "mobile_api.employee_http_v25.authenticate_employee",
            return_value=user,
        ):
            response = self.client.post(
                "/api/mobile/v2/login",
                json={
                    "username": "employee",
                    "password": "correct",
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["token_type"], "Bearer"
        )
        self.assertTrue(response.json["access_token"])

    def test_enrollment_requires_token(self):
        response = self.client.post(
            "/api/mobile/v2/enrollment/request",
            json={},
        )
        self.assertEqual(response.status_code, 401)

    def test_login_rate_limit(self):
        self.limiter_mock.return_value = True
        response = self.client.post(
            "/api/mobile/v2/login",
            json={"username": "employee", "password": "wrong"},
        )
        self.assertEqual(response.status_code, 429)

    def test_limiter_failure_fails_closed(self):
        self.limiter_mock.side_effect = RuntimeError("DB unavailable")
        response = self.client.post(
            "/api/mobile/v2/login",
            json={"username": "employee", "password": "wrong"},
        )
        self.assertEqual(response.status_code, 503)

    def test_real_limiter_checks_ip_and_user(self):
        # Stop mock BEFORE importing the actual function.
        self.limiter.stop()
        try:
            from mobile_api.employee_http_v25 import _throttled
            with patch(
                "mobile_api.employee_http_v25._rate_limit_db_path",
                return_value="test.sqlite3",
            ), patch(
                "mobile_api.employee_http_v25.check_and_record",
                side_effect=[False, True],
            ) as check:
                self.assertTrue(_throttled("192.0.2.10", "employee"))
                self.assertEqual(check.call_count, 2)
                self.assertEqual(
                    check.call_args_list[0].args[1], "192.0.2.10"
                )
                self.assertEqual(
                    check.call_args_list[1].args[2], "user:employee"
                )
        finally:
            self.limiter.start()


if __name__ == "__main__":
    unittest.main()