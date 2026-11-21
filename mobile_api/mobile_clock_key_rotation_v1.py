"""WCCR atomic key rotation. No HTTP route or independent authorization."""

import sqlite3
import time
import uuid

from mobile_api.mobile_clock_auth_registry_v37 import (
    _validate_identity, _validate_key
)


class KeyRotationError(ValueError):
    pass


def rotate_verified_key(
    conn, *, user_id, device_id, old_key_id,
    new_key_id, verified_public_key_b64
):
    if not isinstance(conn, sqlite3.Connection):
        raise KeyRotationError("SQLite connection required")
    if not conn.in_transaction:
        raise KeyRotationError("Active transaction required")

    _validate_identity(user_id, device_id)

    for key_id in (old_key_id, new_key_id):
        try:
            parsed = uuid.UUID(key_id)
        except (ValueError, TypeError, AttributeError) as exc:
            raise KeyRotationError("Invalid key ID") from exc
        if parsed.version != 4 or str(parsed) != key_id:
            raise KeyRotationError("UUID v4 required")

    if old_key_id == new_key_id:
        raise KeyRotationError("Distinct keys required")

    canonical, fingerprint = _validate_key(
        verified_public_key_b64
    )

    old = conn.execute(
        """SELECT id, public_key_sha256
           FROM mobile_clock_auth_keys_v37
           WHERE user_id=? AND device_id=?
             AND key_id=? AND status='active'""",
        (user_id, device_id, old_key_id),
    ).fetchone()

    if old is None:
        raise KeyRotationError("Active old key missing")
    if old[1] == fingerprint:
        raise KeyRotationError("New key must differ")

    now = int(time.time())
    savepoint = "wccr_rotation_v2"
    conn.execute("SAVEPOINT " + savepoint)
    try:
        updated = conn.execute(
            """UPDATE mobile_clock_auth_keys_v37
               SET status='revoked', revoked_at=?
               WHERE id=? AND status='active'""",
            (now, old[0]),
        )
        if updated.rowcount != 1:
            raise KeyRotationError("Concurrent key change")

        conn.execute(
            """INSERT INTO mobile_clock_auth_keys_v37
               (user_id, device_id, key_id, public_key_b64,
                public_key_sha256, status, created_at, activated_at)
               VALUES (?, ?, ?, ?, ?, 'active', ?, ?)""",
            (
                user_id, device_id, new_key_id,
                canonical, fingerprint, now, now,
            ),
        )
        conn.execute("RELEASE SAVEPOINT " + savepoint)
    except BaseException:
        conn.execute("ROLLBACK TO SAVEPOINT " + savepoint)
        conn.execute("RELEASE SAVEPOINT " + savepoint)
        raise

    return {"status": "active", "key_id": new_key_id}


def self_test():
    import base64
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from mobile_api.mobile_clock_auth_registry_v37 import (
        create_schema, register_pending, get_active_key
    )
    from mobile_api.mobile_clock_key_activation_v404 import (
        activate_verified_key
    )

    def new_public():
        key = ec.generate_private_key(ec.SECP256R1())
        raw = key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return base64.b64encode(raw).decode("ascii")

    conn = sqlite3.connect(":memory:", isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        create_schema(conn)

        old_id = str(uuid.uuid4())
        old_public = new_public()

        register_pending(
            conn, user_id=17, device_id="phone",
            public_key_b64=old_public, key_id=old_id
        )
        activate_verified_key(
            conn, user_id=17, device_id="phone",
            key_id=old_id,
            verified_public_key_b64=old_public
        )
        conn.commit()
        print("PASS: Initial key activation")

        new_id = str(uuid.uuid4())
        new_public_key = new_public()

        try:
            rotate_verified_key(
                conn, user_id=17, device_id="phone",
                old_key_id=old_id, new_key_id=new_id,
                verified_public_key_b64=new_public_key
            )
            raise AssertionError("Transaction bypass")
        except KeyRotationError:
            print("PASS: Transaction required")

        conn.execute("BEGIN IMMEDIATE")
        rotate_verified_key(
            conn, user_id=17, device_id="phone",
            old_key_id=old_id, new_key_id=new_id,
            verified_public_key_b64=new_public_key
        )
        assert get_active_key(
            conn, user_id=17, device_id="phone"
        )["key_id"] == new_id

        conn.rollback()
        assert get_active_key(
            conn, user_id=17, device_id="phone"
        )["key_id"] == old_id
        print("PASS: Rollback preserves old key")

        conn.execute("BEGIN IMMEDIATE")
        rotate_verified_key(
            conn, user_id=17, device_id="phone",
            old_key_id=old_id, new_key_id=new_id,
            verified_public_key_b64=new_public_key
        )
        conn.commit()

        assert get_active_key(
            conn, user_id=17, device_id="phone"
        )["key_id"] == new_id

        assert conn.execute(
            """SELECT status FROM mobile_clock_auth_keys_v37
               WHERE key_id=?""", (old_id,)
        ).fetchone()[0] == "revoked"

        print("PASS: Atomic replacement")
        print("PASS: Old key revoked")
        print("PASS: In-memory tests")
        print("RESULT: PASS")
    finally:
        conn.close()


if __name__ == "__main__":
    self_test()