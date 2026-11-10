
import base64
import sqlite3
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from flask import Flask
from flask_login import LoginManager, UserMixin
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

import mobile_api.enrollment_api_v1 as api
from mobile_api.atomic_enrollment_v1 import signing_bytes


class TestUser(UserMixin):
    def __init__(self, uid, role):
        self.id = uid
        self.role = role


class AndroidHTTPEnrollmentV298(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "http_test.db"

        conn = sqlite3.connect(str(self.path))
        conn.executescript("""
            CREATE TABLE mobile_registered_devices (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                device_id VARCHAR(36) NOT NULL UNIQUE,
                public_key BLOB NOT NULL,
                key_algorithm VARCHAR(32) NOT NULL,
                status VARCHAR(16) NOT NULL,
                registered_at DATETIME NOT NULL,
                registered_by INTEGER NOT NULL,
                revoked_at DATETIME,
                revoked_by INTEGER,
                revocation_reason TEXT
            );

            CREATE UNIQUE INDEX uq_mobile_one_active_device_per_user
            ON mobile_registered_devices(user_id)
            WHERE status='active';

            CREATE TABLE mobile_enrollment_challenges (
                id VARCHAR(36) PRIMARY KEY,
                actor_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                device_id VARCHAR(36) NOT NULL,
                key_algorithm VARCHAR(32) NOT NULL,
                key_fingerprint BLOB NOT NULL,
                nonce BLOB NOT NULL,
                created_at DATETIME NOT NULL,
                expires_at DATETIME NOT NULL,
                consumed_at DATETIME,
                status VARCHAR(16) NOT NULL
            );

            CREATE TABLE mobile_device_audit (
                id INTEGER PRIMARY KEY,
                event_id VARCHAR(36) NOT NULL UNIQUE,
                actor_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                device_id VARCHAR(36) NOT NULL,
                action VARCHAR(24) NOT NULL,
                occurred_at DATETIME NOT NULL,
                challenge_id VARCHAR(36),
                reason TEXT
            );
        """)
        conn.commit()
        conn.close()

        self.app = Flask(__name__)
        self.app.secret_key = "isolated-http-test-secret"
        self.app.config["TESTING"] = True

        manager = LoginManager()
        manager.init_app(self.app)

        self.users = {
            1: TestUser(1, "superadmin"),
            2: TestUser(2, "admin"),
        }

        @manager.user_loader
        def load_user(uid):
            return self.users.get(int(uid))

        self.app.register_blueprint(api.mobile_enrollment_bp)
        self.client = self.app.test_client()

        self.user_id = 100
        # Isolate the real Flask-SQLAlchemy User model.
        # The HTTP test app intentionally has no production DB binding.
        fake_user_model = MagicMock()
        fake_user_model.query.filter_by.return_value.first.return_value = (
            SimpleNamespace(
                id=100,
                employee_time_tracking_enabled=True,
            )
        )

        self.patches = [
            patch("models.User", fake_user_model),
            patch.object(
                api,
                "_employee",
                return_value=SimpleNamespace(id=100),
            ),
            patch.object(
                api,
                "_connection",
                side_effect=lambda: sqlite3.connect(str(self.path)),
            ),
        ]
        for p in self.patches:
            p.start()

        with api._lock:
            api._attempts.clear()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.temp.cleanup()

    def login(self, uid=1):
        with self.client.session_transaction() as sess:
            sess["_user_id"] = str(uid)
            sess["_fresh"] = True
            sess["_id"] = "http-session-" + str(uid)

    def csrf(self):
        response = self.client.get("/api/mobile/admin/csrf")
        self.assertEqual(response.status_code, 200)
        return response.get_json()["csrf_token"]

    def post(self, endpoint, payload, token):
        return self.client.post(
            "/api/mobile/admin/" + endpoint,
            json=payload,
            headers={"X-WCCR-CSRF": token},
        )

    def new_key(self):
        private = ec.generate_private_key(ec.SECP256R1())
        public = private.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return private, public

    def begin(self, token):
        private, public = self.new_key()
        device_id = str(uuid.uuid4())

        response = self.post(
            "enrollment/begin",
            {
                "user_id": self.user_id,
                "device_id": device_id,
                "public_key_der": base64.b64encode(public).decode(),
            },
            token,
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return private, public, device_id, response.get_json()

    def confirm(self, token, private, public, device_id, challenge):
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM mobile_enrollment_challenges WHERE id=?",
            (challenge["challenge_id"],),
        ).fetchone()
        conn.close()

        signature = private.sign(
            signing_bytes(row),
            ec.ECDSA(hashes.SHA256()),
        )

        response = self.post(
            "enrollment/confirm",
            {
                "user_id": self.user_id,
                "device_id": device_id,
                "challenge_id": challenge["challenge_id"],
                "public_key_der": base64.b64encode(public).decode(),
                "signature_der": base64.b64encode(signature).decode(),
            },
            token,
        )
        return response

    def test_01_superadmin_csrf(self):
        self.login()
        self.assertTrue(self.csrf())

    def test_02_admin_forbidden(self):
        self.login(2)
        response = self.client.get("/api/mobile/admin/csrf")
        self.assertEqual(response.status_code, 403)

    def test_03_begin_persists_challenge(self):
        self.login()
        token = self.csrf()
        _, _, _, challenge = self.begin(token)
        self.assertTrue(challenge["challenge_id"])

    def test_04_full_registration(self):
        self.login()
        token = self.csrf()
        private, public, device_id, challenge = self.begin(token)
        response = self.confirm(
            token, private, public, device_id, challenge,
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertTrue(response.get_json()["registered"])

    def test_05_replay_rejected(self):
        self.login()
        token = self.csrf()
        private, public, device_id, challenge = self.begin(token)
        first = self.confirm(token, private, public, device_id, challenge)
        self.assertEqual(first.status_code, 200)
        second = self.confirm(token, private, public, device_id, challenge)
        self.assertNotEqual(second.status_code, 200)

    def test_06_second_active_device_rejected(self):
        self.login()
        token = self.csrf()
        private, public, device_id, challenge = self.begin(token)
        self.assertEqual(
            self.confirm(token, private, public, device_id, challenge).status_code,
            200,
        )
        _, _, _, response = self.begin_rejection(token)
        self.assertNotEqual(response.status_code, 200)

    def begin_rejection(self, token):
        private, public = self.new_key()
        device_id = str(uuid.uuid4())
        response = self.post(
            "enrollment/begin",
            {
                "user_id": self.user_id,
                "device_id": device_id,
                "public_key_der": base64.b64encode(public).decode(),
            },
            token,
        )
        return private, public, device_id, response

    def test_07_revoke_and_replace(self):
        self.login()
        token = self.csrf()
        private, public, device_id, challenge = self.begin(token)
        self.assertEqual(
            self.confirm(token, private, public, device_id, challenge).status_code,
            200,
        )

        revoke = self.post(
            "device/revoke",
            {
                "user_id": self.user_id,
                "device_id": device_id,
                "reason": "Phone replacement",
            },
            token,
        )
        self.assertEqual(revoke.status_code, 200, revoke.get_json())

        new_private, new_public, new_id, new_challenge = self.begin(token)
        response = self.confirm(
            token, new_private, new_public, new_id, new_challenge,
        )
        self.assertEqual(response.status_code, 200, response.get_json())

    def test_08_audit_trail(self):
        self.login()
        token = self.csrf()
        private, public, device_id, challenge = self.begin(token)
        self.assertEqual(
            self.confirm(token, private, public, device_id, challenge).status_code,
            200,
        )

        conn = sqlite3.connect(str(self.path))
        rows = conn.execute(
            "SELECT action FROM mobile_device_audit ORDER BY id"
        ).fetchall()
        conn.close()

        self.assertEqual(rows, [("register",)])


if __name__ == "__main__":
    unittest.main()
