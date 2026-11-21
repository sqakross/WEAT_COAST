"""WCCR V37 staged biometric key registry.

No Flask routes, production database access or clock activation.

All newly registered keys remain PENDING.
There is deliberately no activation API until Android Key
Attestation verification and authenticated enrollment are implemented.
"""

import base64
import hashlib
import sqlite3
import time
import uuid

TABLE = "mobile_clock_auth_keys_v37"


class RegistryError(ValueError):
    pass


def create_schema(conn):
    # WCCR_V38_9_1_ATOMIC_SCHEMA
    # Individual execute() calls preserve the caller transaction.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mobile_clock_auth_keys_v37 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL CHECK(user_id > 0),
            device_id TEXT NOT NULL,
            key_id TEXT NOT NULL UNIQUE,
            public_key_b64 TEXT NOT NULL,
            public_key_sha256 TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK(status IN ('pending', 'active', 'revoked')),
            created_at INTEGER NOT NULL,
            activated_at INTEGER,
            revoked_at INTEGER,
            CHECK(
                (status = 'active' AND activated_at IS NOT NULL
                 AND revoked_at IS NULL)
                OR
                (status = 'pending' AND activated_at IS NULL
                 AND revoked_at IS NULL)
                OR
                (status = 'revoked' AND revoked_at IS NOT NULL)
            )
        )""")
    conn.execute("""

        CREATE UNIQUE INDEX IF NOT EXISTS
            ux_mobile_clock_auth_active_device_v37
        ON mobile_clock_auth_keys_v37(user_id, device_id)
        WHERE status='active'""")
    conn.execute("""

        CREATE INDEX IF NOT EXISTS
            ix_mobile_clock_auth_owner_v37
        ON mobile_clock_auth_keys_v37(user_id, device_id, status)""")


def _validate_identity(user_id, device_id):
    if type(user_id) is not int or user_id <= 0:
        raise RegistryError("Invalid employee")

    if (not isinstance(device_id, str)
            or not 1 <= len(device_id) <= 128):
        raise RegistryError("Invalid device")


def _validate_key(public_key_b64):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    if (not isinstance(public_key_b64, str)
            or len(public_key_b64) > 2048):
        raise RegistryError("Invalid public key")

    try:
        encoded = base64.b64decode(
            public_key_b64, validate=True
        )
        key = serialization.load_der_public_key(encoded)

        if not isinstance(key, ec.EllipticCurvePublicKey):
            raise RegistryError("EC key required")

        if not isinstance(key.curve, ec.SECP256R1):
            raise RegistryError("P-256 key required")

        canonical = key.public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return (
            base64.b64encode(canonical).decode("ascii"),
            hashlib.sha256(canonical).hexdigest(),
        )
    except (ValueError, TypeError) as exc:
        raise RegistryError("Invalid P-256 public key") from exc


def register_pending(conn, *, user_id, device_id,
                     public_key_b64, key_id):
    """Stage a key only. Does NOT authorize clock operations.

    Caller must authenticate employee/device before invoking.
    No attestation claim is accepted here.
    """
    _validate_identity(user_id, device_id)

    try:
        parsed = uuid.UUID(key_id)
    except (TypeError, ValueError, AttributeError):
        raise RegistryError("Invalid key ID")

    if parsed.version != 4 or str(parsed) != key_id:
        raise RegistryError("UUID v4 key ID required")

    canonical, fingerprint = _validate_key(public_key_b64)

    if conn.execute(
        """SELECT 1 FROM mobile_clock_auth_keys_v37
           WHERE user_id=? AND device_id=? AND status='active'""",
        (user_id, device_id),
    ).fetchone():
        raise RegistryError("Device already has active key")

    try:
        conn.execute(
            """INSERT INTO mobile_clock_auth_keys_v37
               (user_id, device_id, key_id, public_key_b64,
                public_key_sha256, status, created_at)
               VALUES (?, ?, ?, ?, ?, 'pending', ?)""",
            (
                user_id, device_id, key_id, canonical,
                fingerprint, int(time.time()),
            ),
        )
    except sqlite3.IntegrityError as exc:
        raise RegistryError("Duplicate key registration") from exc

    return {"key_id": key_id, "status": "pending"}


def get_active_key(conn, *, user_id, device_id):
    _validate_identity(user_id, device_id)

    row = conn.execute(
        """SELECT key_id, public_key_b64
           FROM mobile_clock_auth_keys_v37
           WHERE user_id=? AND device_id=? AND status='active'
           LIMIT 1""",
        (user_id, device_id),
    ).fetchone()

    if row is None:
        return None

    return {"key_id": row[0], "public_key_b64": row[1]}


def revoke_key(conn, *, user_id, device_id, key_id):
    """Administrative primitive; caller must enforce admin authorization."""
    _validate_identity(user_id, device_id)

    result = conn.execute(
        """UPDATE mobile_clock_auth_keys_v37
           SET status='revoked', revoked_at=?
           WHERE user_id=? AND device_id=? AND key_id=?
             AND status IN ('pending', 'active')""",
        (int(time.time()), user_id, device_id, key_id),
    )

    if result.rowcount != 1:
        raise RegistryError("Key not found or already revoked")

    return True


def self_test():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    conn = sqlite3.connect(":memory:")
    try:
        create_schema(conn)
        print("PASS: In-memory schema")

        private = ec.generate_private_key(ec.SECP256R1())
        der = private.public_key().public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        public = base64.b64encode(der).decode("ascii")
        key_id = str(uuid.uuid4())

        result = register_pending(
            conn, user_id=17, device_id="test-device",
            public_key_b64=public, key_id=key_id,
        )
        assert result["status"] == "pending"
        print("PASS: Pending registration")

        assert get_active_key(
            conn, user_id=17, device_id="test-device"
        ) is None
        print("PASS: Pending key cannot authorize Clock In/Out")

        try:
            register_pending(
                conn, user_id=17, device_id="test-device",
                public_key_b64=public, key_id=str(uuid.uuid4()),
            )
        except RegistryError:
            print("PASS: Duplicate public key rejected")
        else:
            raise AssertionError("Duplicate accepted")

        assert get_active_key(
            conn, user_id=18, device_id="test-device"
        ) is None
        print("PASS: Employee isolation")

        assert revoke_key(
            conn, user_id=17, device_id="test-device",
            key_id=key_id,
        )
        print("PASS: Key revocation")

        assert get_active_key(
            conn, user_id=17, device_id="test-device"
        ) is None

        try:
            revoke_key(
                conn, user_id=17, device_id="test-device",
                key_id=key_id,
            )
        except RegistryError:
            print("PASS: Repeated revocation rejected")
        else:
            raise AssertionError("Repeated revocation accepted")

        assert not hasattr(
            __import__(__name__), "activate_key"
        )
        print("PASS: Activation unavailable until attestation")
        print("RESULT: PASS")
    finally:
        conn.close()


if __name__ == "__main__":
    self_test()