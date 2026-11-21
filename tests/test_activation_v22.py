import sqlite3
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from mobile_api.pending_enrollment_v21 import (
    create_schema as create_pending_schema,
    create_request, decide,
)
from mobile_api.activation_v22 import (
    create_schema, issue_challenge, activate,
    signing_bytes, ActivationError,
)


class ActivationTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        create_pending_schema(self.conn)
        self.conn.executescript("""
            CREATE TABLE mobile_registered_devices (
                user_id INTEGER NOT NULL,
                device_id TEXT NOT NULL,
                public_key BLOB NOT NULL,
                key_algorithm TEXT NOT NULL,
                status TEXT NOT NULL,
                registered_at TEXT NOT NULL,
                registered_by INTEGER,
                PRIMARY KEY (user_id, device_id)
            );
            CREATE UNIQUE INDEX one_active_device
            ON mobile_registered_devices(user_id)
            WHERE status='active';

            CREATE TABLE mobile_device_audit (
                event_id TEXT PRIMARY KEY,
                actor_id INTEGER,
                user_id INTEGER,
                device_id TEXT,
                action TEXT,
                occurred_at TEXT,
                challenge_id TEXT,
                reason TEXT
            );
        """)
        create_schema(self.conn)

        self.key = ec.generate_private_key(ec.SECP256R1())
        self.public = self.key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo
        )
        self.device_id = str(uuid.uuid4())
        self.request_id = create_request(
            self.conn, 12, self.device_id, self.public
        )
        self.admin = SimpleNamespace(
            id=1, role="superadmin", is_authenticated=True
        )
        decide(self.conn, self.request_id, self.admin, True)

    def tearDown(self):
        self.conn.close()

    def prepare(self):
        challenge = issue_challenge(self.conn, self.request_id)
        row = self.conn.execute("""
            SELECT user_id, device_id, key_fingerprint
            FROM mobile_pending_enrollment_v21
            WHERE request_id=?
        """, (self.request_id,)).fetchone()

        message = signing_bytes(
            challenge["challenge_id"], self.request_id,
            row[0], row[1], row[2], challenge["nonce"]
        )
        signature = self.key.sign(message, ec.ECDSA(hashes.SHA256()))
        return challenge, signature

    def test_valid_activation(self):
        challenge, signature = self.prepare()
        result = activate(
            self.conn, self.request_id,
            challenge["challenge_id"], signature
        )
        self.assertEqual(result["status"], "active")
        count = self.conn.execute(
            "SELECT COUNT(*) FROM mobile_device_audit"
        ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_replay_denied(self):
        challenge, signature = self.prepare()
        activate(self.conn, self.request_id,
                 challenge["challenge_id"], signature)
        with self.assertRaises(ActivationError):
            activate(self.conn, self.request_id,
                     challenge["challenge_id"], signature)

    def test_wrong_key_denied(self):
        challenge, _ = self.prepare()
        wrong = ec.generate_private_key(ec.SECP256R1())
        signature = wrong.sign(
            b"wrong", ec.ECDSA(hashes.SHA256())
        )
        with self.assertRaises(ActivationError):
            activate(self.conn, self.request_id,
                     challenge["challenge_id"], signature)

    def test_expired_challenge_denied(self):
        challenge, signature = self.prepare()
        expired = (
            datetime.now(timezone.utc) - timedelta(minutes=1)
        ).isoformat()
        self.conn.execute("""
            UPDATE mobile_activation_challenges_v22
            SET expires_at=? WHERE challenge_id=?
        """, (expired, challenge["challenge_id"]))
        self.conn.commit()

        with self.assertRaises(ActivationError):
            activate(self.conn, self.request_id,
                     challenge["challenge_id"], signature)

    def test_duplicate_challenge_denied(self):
        self.prepare()
        with self.assertRaises(ActivationError):
            issue_challenge(self.conn, self.request_id)

    def test_second_device_denied(self):
        self.conn.execute("""
            INSERT INTO mobile_registered_devices
            (user_id, device_id, public_key, key_algorithm,
             status, registered_at, registered_by)
            VALUES (12, ?, ?, 'ECDSA_P256_SHA256',
                    'active', '2026-01-01', 1)
        """, (str(uuid.uuid4()), self.public))
        self.conn.commit()

        with self.assertRaises(ActivationError):
            issue_challenge(self.conn, self.request_id)

    def test_rejected_request_denied(self):
        self.conn.execute("""
            UPDATE mobile_pending_enrollment_v21
            SET status='rejected' WHERE request_id=?
        """, (self.request_id,))
        self.conn.commit()

        with self.assertRaises(ActivationError):
            issue_challenge(self.conn, self.request_id)

    def test_completed_request_cannot_reactivate(self):
        challenge, signature = self.prepare()
        activate(self.conn, self.request_id,
                 challenge["challenge_id"], signature)
        self.conn.execute("""
            UPDATE mobile_registered_devices
            SET status='revoked' WHERE user_id=12
        """)
        self.conn.commit()

        with self.assertRaises(ActivationError):
            issue_challenge(self.conn, self.request_id)

    def test_invalid_signature_no_registration(self):
        challenge, _ = self.prepare()
        with self.assertRaises(ActivationError):
            activate(self.conn, self.request_id,
                     challenge["challenge_id"], b"bad")

        count = self.conn.execute(
            "SELECT COUNT(*) FROM mobile_registered_devices"
        ).fetchone()[0]
        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()