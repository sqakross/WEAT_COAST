
import base64
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flask import Flask
from flask_login import LoginManager, UserMixin, login_user

import mobile_api.enrollment_api_v1 as api


class TestUser(UserMixin):
    def __init__(self, uid, role):
        self.id = uid
        self.role = role


class EnrollmentSecurityV295(unittest.TestCase):

    def setUp(self):
        # Isolate the process-local rate limiter between test cases.
        with api._lock:
            api._attempts.clear()

        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "security_test.db"

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.executescript("""
            CREATE TABLE mobile_registered_devices (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                device_id TEXT NOT NULL UNIQUE,
                public_key BLOB NOT NULL,
                key_algorithm TEXT NOT NULL,
                status TEXT NOT NULL,
                registered_at TEXT NOT NULL,
                registered_by INTEGER NOT NULL,
                revoked_at TEXT,
                revoked_by INTEGER,
                revocation_reason TEXT
            );

            CREATE UNIQUE INDEX one_active_test
            ON mobile_registered_devices(user_id)
            WHERE status='active';

            CREATE TABLE mobile_device_audit (
                id INTEGER PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                actor_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                device_id TEXT NOT NULL,
                action TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                challenge_id TEXT,
                reason TEXT
            );
        """)
        self.conn.commit()
        self.conn.close()

        self.app = Flask(__name__)
        self.app.secret_key = "isolated-security-test-secret"
        self.app.config["TESTING"] = True

        self.login_manager = LoginManager()
        self.login_manager.init_app(self.app)

        self.users = {
            1: TestUser(1, "superadmin"),
            2: TestUser(2, "admin"),
            3: TestUser(3, "technician"),
            4: TestUser(4, "viewer"),
        }

        @self.login_manager.user_loader
        def load_user(uid):
            try:
                return self.users.get(int(uid))
            except (TypeError, ValueError):
                return None

        self.app.register_blueprint(api.mobile_enrollment_bp)

        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def login(self, uid):
        with self.client:
            with self.app.test_request_context():
                pass

        with self.client.session_transaction() as sess:
            sess["_user_id"] = str(uid)
            sess["_fresh"] = True
            sess["_id"] = "isolated-session-" + str(uid)

    def csrf(self):
        response = self.client.get("/api/mobile/admin/csrf")
        self.assertEqual(response.status_code, 200)
        return response.get_json()["csrf_token"]

    def test_anonymous_access_denied(self):
        response = self.client.get("/api/mobile/admin/csrf")
        self.assertEqual(response.status_code, 403)
        self.assertTrue(response.is_json)

    def test_admin_denied(self):
        self.login(2)
        response = self.client.get("/api/mobile/admin/csrf")
        self.assertEqual(response.status_code, 403)

    def test_technician_denied(self):
        self.login(3)
        response = self.client.get("/api/mobile/admin/csrf")
        self.assertEqual(response.status_code, 403)

    def test_viewer_denied(self):
        self.login(4)
        response = self.client.get("/api/mobile/admin/csrf")
        self.assertEqual(response.status_code, 403)

    def test_superadmin_can_request_csrf(self):
        self.login(1)
        response = self.client.get("/api/mobile/admin/csrf")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["csrf_token"])

    def test_missing_csrf_rejected(self):
        self.login(1)
        response = self.client.post(
            "/api/mobile/admin/enrollment/begin",
            json={},
        )
        self.assertEqual(response.status_code, 403)

    def test_fake_csrf_rejected(self):
        self.login(1)
        response = self.client.post(
            "/api/mobile/admin/enrollment/begin",
            json={},
            headers={"X-WCCR-CSRF": "fake-token"},
        )
        self.assertEqual(response.status_code, 403)

    def test_valid_csrf_reaches_input_validation(self):
        self.login(1)
        token = self.csrf()

        response = self.client.post(
            "/api/mobile/admin/enrollment/begin",
            json={},
            headers={"X-WCCR-CSRF": token},
        )
        self.assertEqual(response.status_code, 400)

    def test_token_rejected_after_session_change(self):
        self.login(1)
        token = self.csrf()

        with self.client.session_transaction() as sess:
            sess["_id"] = "changed-session-id"

        response = self.client.post(
            "/api/mobile/admin/enrollment/begin",
            json={},
            headers={"X-WCCR-CSRF": token},
        )
        self.assertEqual(response.status_code, 403)

    def test_wrong_user_token_rejected(self):
        self.login(1)
        token = self.csrf()

        self.login(2)

        response = self.client.post(
            "/api/mobile/admin/enrollment/begin",
            json={},
            headers={"X-WCCR-CSRF": token},
        )
        self.assertEqual(response.status_code, 403)

    def test_non_json_rejected(self):
        self.login(1)
        token = self.csrf()

        response = self.client.post(
            "/api/mobile/admin/enrollment/begin",
            data="not json",
            content_type="text/plain",
            headers={"X-WCCR-CSRF": token},
        )
        self.assertEqual(response.status_code, 400)

    def test_unknown_fields_rejected(self):
        self.login(1)
        token = self.csrf()

        response = self.client.post(
            "/api/mobile/admin/enrollment/begin",
            json={"unexpected": True},
            headers={"X-WCCR-CSRF": token},
        )
        self.assertEqual(response.status_code, 400)

    def test_oversized_json_rejected(self):
        self.login(1)
        token = self.csrf()

        response = self.client.post(
            "/api/mobile/admin/enrollment/begin",
            data="x" * 9000,
            content_type="application/json",
            headers={"X-WCCR-CSRF": token},
        )
        self.assertEqual(response.status_code, 400)

    def test_revocation_allowed_when_my_time_disabled(self):
        from unittest.mock import MagicMock

        self.login(1)
        token = self.csrf()

        fake_model = MagicMock()
        fake_model.query.filter_by.return_value.first.return_value = (
            SimpleNamespace(
                id=100,
                employee_time_tracking_enabled=False,
            )
        )

        with patch("models.User", fake_model), patch.object(
            api,
            "_employee",
            side_effect=AssertionError(
                "Revocation must not check My Time eligibility"
            ),
        ), patch.object(
            api,
            "_connection",
            return_value=sqlite3.connect(str(self.db_path)),
        ), patch.object(
            api,
            "revoke_device",
        ) as revoke_mock:

            response = self.client.post(
                "/api/mobile/admin/device/revoke",
                json={
                    "user_id": 100,
                    "device_id":
                        "00000000-0000-4000-8000-000000000001",
                    "reason": "Security revocation",
                },
                headers={"X-WCCR-CSRF": token},
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["revoked"])
        revoke_mock.assert_called_once()

    def test_sqlite_failure_returns_safe_json(self):
        from unittest.mock import MagicMock

        self.login(1)
        token = self.csrf()

        fake_model = MagicMock()
        fake_model.query.filter_by.return_value.first.return_value = (
            SimpleNamespace(id=100)
        )

        with patch("models.User", fake_model), patch.object(
            api,
            "_connection",
            side_effect=sqlite3.OperationalError(
                "database locked: PRIVATE_INTERNAL_PATH"
            ),
        ):
            response = self.client.post(
                "/api/mobile/admin/device/revoke",
                json={
                    "user_id": 100,
                    "device_id":
                        "00000000-0000-4000-8000-000000000001",
                    "reason": "Security revocation",
                },
                headers={"X-WCCR-CSRF": token},
            )

        self.assertEqual(response.status_code, 503)
        self.assertTrue(response.is_json)
        self.assertFalse(response.get_json()["ok"])
        self.assertNotIn(
            "PRIVATE_INTERNAL_PATH",
            response.get_data(as_text=True),
        )
        self.assertEqual(
            response.headers.get("Cache-Control"),
            "no-store",
        )


if __name__ == "__main__":
    unittest.main()
