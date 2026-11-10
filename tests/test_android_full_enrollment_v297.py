
import hashlib
import sqlite3
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from mobile_api.atomic_enrollment_v1 import (
    begin_enrollment,
    confirm_enrollment,
    revoke_device,
    signing_bytes,
)


class FullEnrollmentIntegrationV297(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "enrollment.db"
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row

        self.conn.executescript("""
            CREATE TABLE mobile_registered_devices (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                device_id VARCHAR(36) NOT NULL,
                public_key BLOB NOT NULL,
                key_algorithm VARCHAR(32) NOT NULL,
                status VARCHAR(16) NOT NULL,
                registered_at DATETIME NOT NULL,
                registered_by INTEGER NOT NULL,
                revoked_at DATETIME,
                revoked_by INTEGER,
                revocation_reason TEXT,
                CONSTRAINT ck_device_status
                    CHECK(status IN ('active','revoked')),
                CONSTRAINT ck_device_key
                    CHECK(
                        (key_algorithm='ED25519'
                         AND length(public_key)=32)
                        OR
                        (key_algorithm='ECDSA_P256_SHA256'
                         AND length(public_key)=91)
                    )
            );

            CREATE UNIQUE INDEX uq_mobile_device_id
            ON mobile_registered_devices(device_id);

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
                status VARCHAR(16) NOT NULL,
                CHECK(status IN ('pending','consumed','expired')),
                CHECK(length(key_fingerprint)=32),
                CHECK(length(nonce)=32),
                CHECK(expires_at > created_at)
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
                reason TEXT,
                CHECK(action IN ('register','revoke','replace'))
            );
        """)
        self.conn.commit()

        self.actor = SimpleNamespace(
            id=1,
            role="superadmin",
            is_authenticated=True,
        )
        self.user_id = 100

    def tearDown(self):
        self.conn.close()
        self.temp.cleanup()

    def keypair(self):
        private = ec.generate_private_key(ec.SECP256R1())
        public_der = private.public_key().public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return private, public_der

    def start(self, device_id=None):
        private, public_der = self.keypair()
        device_id = device_id or str(uuid.uuid4())

        challenge = begin_enrollment(
            self.conn,
            self.actor,
            self.user_id,
            device_id,
            public_der,
        )

        row = self.conn.execute(
            "SELECT * FROM mobile_enrollment_challenges WHERE id=?",
            (challenge["challenge_id"],),
        ).fetchone()

        self.assertIsNotNone(row)
        self.assertEqual(row["status"], "pending")

        signature = private.sign(
            signing_bytes(row),
            ec.ECDSA(hashes.SHA256()),
        )

        return device_id, public_der, challenge, signature

    def register(self):
        device_id, public_der, challenge, signature = self.start()

        result = confirm_enrollment(
            self.conn,
            self.actor,
            challenge["challenge_id"],
            self.user_id,
            device_id,
            public_der,
            signature,
        )

        self.assertTrue(result["registered"])
        return device_id, public_der, challenge, signature

    def test_01_challenge_is_persisted(self):
        _, _, challenge, _ = self.start()
        row = self.conn.execute(
            "SELECT nonce FROM mobile_enrollment_challenges WHERE id=?",
            (challenge["challenge_id"],),
        ).fetchone()
        self.assertEqual(row["nonce"], challenge["nonce"])

    def test_02_registration_creates_active_device(self):
        device_id, _, _, _ = self.register()
        row = self.conn.execute(
            "SELECT status FROM mobile_registered_devices WHERE device_id=?",
            (device_id,),
        ).fetchone()
        self.assertEqual(row["status"], "active")

    def test_03_challenge_consumed(self):
        _, _, challenge, _ = self.register()
        row = self.conn.execute(
            "SELECT status,consumed_at FROM mobile_enrollment_challenges WHERE id=?",
            (challenge["challenge_id"],),
        ).fetchone()
        self.assertEqual(row["status"], "consumed")
        self.assertIsNotNone(row["consumed_at"])

    def test_04_registration_audited(self):
        self.register()
        row = self.conn.execute(
            "SELECT action FROM mobile_device_audit"
        ).fetchone()
        self.assertEqual(row["action"], "register")

    def test_05_replay_rejected(self):
        device_id, key, challenge, signature = self.register()
        with self.assertRaises(Exception):
            confirm_enrollment(
                self.conn, self.actor,
                challenge["challenge_id"],
                self.user_id, device_id, key, signature,
            )
        count = self.conn.execute(
            "SELECT COUNT(*) FROM mobile_registered_devices"
        ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_06_second_active_device_rejected(self):
        self.register()
        with self.assertRaises(Exception):
            self.start()
        count = self.conn.execute(
            "SELECT COUNT(*) FROM mobile_registered_devices WHERE status='active'"
        ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_07_invalid_signature_rolls_back(self):
        device_id, key, challenge, _ = self.start()
        wrong_private, _ = self.keypair()
        wrong_signature = wrong_private.sign(
            b"incorrect-message",
            ec.ECDSA(hashes.SHA256()),
        )
        with self.assertRaises(Exception):
            confirm_enrollment(
                self.conn, self.actor,
                challenge["challenge_id"],
                self.user_id, device_id, key, wrong_signature,
            )
        count = self.conn.execute(
            "SELECT COUNT(*) FROM mobile_registered_devices"
        ).fetchone()[0]
        self.assertEqual(count, 0)

    def test_08_revocation_updates_device(self):
        device_id, _, _, _ = self.register()
        revoke_device(
            self.conn, self.actor,
            self.user_id, device_id, "Lost phone",
        )
        row = self.conn.execute(
            "SELECT status FROM mobile_registered_devices WHERE device_id=?",
            (device_id,),
        ).fetchone()
        self.assertEqual(row["status"], "revoked")

    def test_09_revocation_audited(self):
        device_id, _, _, _ = self.register()
        revoke_device(
            self.conn, self.actor,
            self.user_id, device_id, "Replaced",
        )
        actions = [
            row[0] for row in self.conn.execute(
                "SELECT action FROM mobile_device_audit ORDER BY id"
            )
        ]
        self.assertEqual(actions, ["register", "revoke"])

    def test_10_replacement_after_revocation(self):
        old_device, _, _, _ = self.register()
        revoke_device(
            self.conn, self.actor,
            self.user_id, old_device, "Replacement",
        )
        new_device, key, challenge, signature = self.start()
        confirm_enrollment(
            self.conn, self.actor,
            challenge["challenge_id"],
            self.user_id, new_device, key, signature,
        )
        active = self.conn.execute(
            "SELECT device_id FROM mobile_registered_devices WHERE status='active'"
        ).fetchall()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["device_id"], new_device)

    def test_11_revoked_history_preserved(self):
        old_device, _, _, _ = self.register()
        revoke_device(
            self.conn, self.actor,
            self.user_id, old_device, "Replacement",
        )
        new_device, key, challenge, signature = self.start()
        confirm_enrollment(
            self.conn, self.actor,
            challenge["challenge_id"],
            self.user_id, new_device, key, signature,
        )
        rows = self.conn.execute(
            "SELECT status FROM mobile_registered_devices ORDER BY id"
        ).fetchall()
        self.assertEqual(
            [row["status"] for row in rows],
            ["revoked", "active"],
        )

    def test_12_database_integrity(self):
        self.register()
        result = self.conn.execute("PRAGMA integrity_check").fetchone()[0]
        self.assertEqual(result, "ok")


if __name__ == "__main__":
    unittest.main()
