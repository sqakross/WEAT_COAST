import sqlite3
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from mobile_api.atomic_enrollment_v1 import (
    AtomicEnrollmentError,
    begin_enrollment,
    confirm_enrollment,
    revoke_device,
    signing_bytes,
)


class AtomicEnrollmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "test.db"
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row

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
            CREATE UNIQUE INDEX one_active_device
            ON mobile_registered_devices(user_id)
            WHERE status='active';

            CREATE TABLE mobile_enrollment_challenges (
                id TEXT PRIMARY KEY,
                actor_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                device_id TEXT NOT NULL,
                key_algorithm TEXT NOT NULL,
                key_fingerprint BLOB NOT NULL,
                nonce BLOB NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                consumed_at TEXT,
                status TEXT NOT NULL
            );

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

        self.actor = SimpleNamespace(
            id=1, role="superadmin", is_authenticated=True
        )
        self.user_id = 101
        self.device_id = str(uuid.uuid4())
        self.private = ec.generate_private_key(ec.SECP256R1())
        self.public = self.private.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    def tearDown(self):
        self.conn.close()
        self.temp.cleanup()

    def begin(self):
        return begin_enrollment(
            self.conn, self.actor, self.user_id,
            self.device_id, self.public,
        )

    def confirm(self, challenge, signature=None):
        row = self.conn.execute(
            "SELECT * FROM mobile_enrollment_challenges WHERE id=?",
            (challenge["challenge_id"],),
        ).fetchone()
        if signature is None:
            signature = self.private.sign(
                signing_bytes(row),
                ec.ECDSA(hashes.SHA256()),
            )
        return confirm_enrollment(
            self.conn, self.actor,
            challenge["challenge_id"],
            self.user_id, self.device_id,
            self.public, signature,
        )

    def test_registration(self):
        result = self.confirm(self.begin())
        self.assertTrue(result["registered"])

    def test_challenge_consumed(self):
        challenge = self.begin()
        self.confirm(challenge)
        row = self.conn.execute(
            "SELECT status FROM mobile_enrollment_challenges"
        ).fetchone()
        self.assertEqual(row["status"], "consumed")

    def test_audit_written(self):
        self.confirm(self.begin())
        count = self.conn.execute(
            "SELECT COUNT(*) FROM mobile_device_audit"
        ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_replay_rejected(self):
        challenge = self.begin()
        self.confirm(challenge)
        with self.assertRaises(AtomicEnrollmentError):
            self.confirm(challenge)

    def test_duplicate_device_rejected(self):
        self.confirm(self.begin())
        with self.assertRaises(AtomicEnrollmentError):
            self.begin()

    def test_wrong_signature(self):
        challenge = self.begin()
        wrong = self.private.sign(
            b"wrong", ec.ECDSA(hashes.SHA256())
        )
        with self.assertRaises(AtomicEnrollmentError):
            self.confirm(challenge, wrong)
        count = self.conn.execute(
            "SELECT COUNT(*) FROM mobile_registered_devices"
        ).fetchone()[0]
        self.assertEqual(count, 0)

    def test_revoke(self):
        self.confirm(self.begin())
        self.assertTrue(revoke_device(
            self.conn, self.actor, self.user_id,
            self.device_id, "Lost phone"
        ))
        row = self.conn.execute(
            "SELECT status FROM mobile_registered_devices"
        ).fetchone()
        self.assertEqual(row["status"], "revoked")

    def test_revoke_audit(self):
        self.confirm(self.begin())
        revoke_device(
            self.conn, self.actor, self.user_id,
            self.device_id, "Replacement"
        )
        count = self.conn.execute(
            "SELECT COUNT(*) FROM mobile_device_audit"
        ).fetchone()[0]
        self.assertEqual(count, 2)

    def test_revoke_twice_rejected(self):
        self.confirm(self.begin())
        revoke_device(
            self.conn, self.actor, self.user_id,
            self.device_id, "Lost"
        )
        with self.assertRaises(AtomicEnrollmentError):
            revoke_device(
                self.conn, self.actor, self.user_id,
                self.device_id, "Again"
            )

    def test_admin_denied(self):
        self.actor.role = "admin"
        with self.assertRaises(PermissionError):
            self.begin()

    def test_replace_after_revoke(self):
        self.confirm(self.begin())
        revoke_device(
            self.conn, self.actor, self.user_id,
            self.device_id, "Replacement"
        )
        self.device_id = str(uuid.uuid4())
        self.private = ec.generate_private_key(ec.SECP256R1())
        self.public = self.private.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        self.confirm(self.begin())
        active = self.conn.execute(
            "SELECT COUNT(*) FROM mobile_registered_devices "
            "WHERE status='active'"
        ).fetchone()[0]
        self.assertEqual(active, 1)

    def test_no_audit_on_bad_signature(self):
        challenge = self.begin()
        wrong = self.private.sign(
            b"invalid", ec.ECDSA(hashes.SHA256())
        )
        with self.assertRaises(AtomicEnrollmentError):
            self.confirm(challenge, wrong)
        count = self.conn.execute(
            "SELECT COUNT(*) FROM mobile_device_audit"
        ).fetchone()[0]
        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
