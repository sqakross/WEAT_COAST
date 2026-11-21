"""WCCR Recovery Authorization V1.

Server-side authorization primitive, not an HTTP endpoint.

Only an independently authenticated, authorized administrator may
request a recovery grant. This module does not authenticate admins.

A grant is bound to employee, device and exact old/new key IDs.
It is one-time, time-limited and consumed in the same transaction
as the key rotation.

No production routes are registered here.
"""

import hashlib
import secrets
import sqlite3
import time
import uuid

from mobile_api.mobile_clock_key_rotation_v1 import (
    rotate_verified_key,
)


class RecoveryAuthorizationError(ValueError):
    pass


def create_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mobile_clock_recovery_grants_v1 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            token_sha256 TEXT NOT NULL UNIQUE,
            user_id INTEGER NOT NULL,
            device_id TEXT NOT NULL,
            old_key_id TEXT NOT NULL,
            new_key_id TEXT NOT NULL,
            authorized_by INTEGER NOT NULL,
            created_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL,
            consumed_at INTEGER,
            CHECK(user_id > 0),
            CHECK(authorized_by > 0),
            CHECK(expires_at > created_at)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS
        ix_mobile_recovery_grants_owner_v1
        ON mobile_clock_recovery_grants_v1(
            user_id, device_id, consumed_at
        )
    """)


def _require_transaction(conn):
    if not isinstance(conn, sqlite3.Connection):
        raise RecoveryAuthorizationError("SQLite connection required")
    if not conn.in_transaction:
        raise RecoveryAuthorizationError("Active transaction required")


def _validate_ids(user_id, device_id, old_key_id, new_key_id):
    if type(user_id) is not int or user_id <= 0:
        raise RecoveryAuthorizationError("Invalid employee")
    if not isinstance(device_id, str) or not 1 <= len(device_id) <= 128:
        raise RecoveryAuthorizationError("Invalid device")
    for value in (old_key_id, new_key_id):
        try:
            parsed = uuid.UUID(value)
        except (ValueError, TypeError, AttributeError) as exc:
            raise RecoveryAuthorizationError("Invalid key ID") from exc
        if parsed.version != 4 or str(parsed) != value:
            raise RecoveryAuthorizationError("UUID v4 required")
    if old_key_id == new_key_id:
        raise RecoveryAuthorizationError("Keys must differ")


def issue_recovery_grant(
    conn, *, user_id, device_id, old_key_id, new_key_id,
    authorized_by, ttl_seconds=300
):
    """Caller MUST enforce administrator authorization first."""
    _require_transaction(conn)
    _validate_ids(user_id, device_id, old_key_id, new_key_id)

    if type(authorized_by) is not int or authorized_by <= 0:
        raise RecoveryAuthorizationError("Invalid administrator")
    if type(ttl_seconds) is not int or not 30 <= ttl_seconds <= 600:
        raise RecoveryAuthorizationError("Invalid grant lifetime")

    active = conn.execute(
        """SELECT key_id FROM mobile_clock_auth_keys_v37
           WHERE user_id=? AND device_id=? AND status='active'""",
        (user_id, device_id),
    ).fetchone()
    if active is None or active[0] != old_key_id:
        raise RecoveryAuthorizationError("Active key mismatch")

    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode("ascii")).hexdigest()
    now = int(time.time())

    conn.execute(
        """INSERT INTO mobile_clock_recovery_grants_v1
           (token_sha256, user_id, device_id, old_key_id,
            new_key_id, authorized_by, created_at, expires_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            digest, user_id, device_id, old_key_id,
            new_key_id, authorized_by, now, now + ttl_seconds,
        ),
    )
    return token


def consume_grant_and_rotate(
    conn, *, token, user_id, device_id, old_key_id,
    new_key_id, verified_public_key_b64
):
    """Caller MUST verify fresh attestation and new key proof first.

    Call inside BEGIN IMMEDIATE. Caller commits only after success.
    """
    _require_transaction(conn)
    _validate_ids(user_id, device_id, old_key_id, new_key_id)

    if not isinstance(token, str) or not 20 <= len(token) <= 256:
        raise RecoveryAuthorizationError("Invalid recovery token")

    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = int(time.time())

    # SAVEPOINT ensures a failed rotation cannot consume a grant.
    conn.execute("SAVEPOINT wccr_recovery_auth_v1")
    try:
        changed = conn.execute(
            """UPDATE mobile_clock_recovery_grants_v1
               SET consumed_at=?
               WHERE token_sha256=?
                 AND user_id=? AND device_id=?
                 AND old_key_id=? AND new_key_id=?
                 AND consumed_at IS NULL
                 AND expires_at>?""",
            (
                now, digest, user_id, device_id,
                old_key_id, new_key_id, now,
            ),
        )
        if changed.rowcount != 1:
            raise RecoveryAuthorizationError(
                "Recovery grant missing, expired or already used"
            )

        result = rotate_verified_key(
            conn,
            user_id=user_id,
            device_id=device_id,
            old_key_id=old_key_id,
            new_key_id=new_key_id,
            verified_public_key_b64=verified_public_key_b64,
        )

        conn.execute("RELEASE SAVEPOINT wccr_recovery_auth_v1")
        return result
    except BaseException:
        conn.execute("ROLLBACK TO SAVEPOINT wccr_recovery_auth_v1")
        conn.execute("RELEASE SAVEPOINT wccr_recovery_auth_v1")
        raise


def self_test():
    import base64
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from mobile_api.mobile_clock_auth_registry_v37 import (
        create_schema as create_key_schema,
        register_pending,
        get_active_key,
    )
    from mobile_api.mobile_clock_key_activation_v404 import (
        activate_verified_key,
    )

    def new_public():
        private = ec.generate_private_key(ec.SECP256R1())
        data = private.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return base64.b64encode(data).decode("ascii")

    conn = sqlite3.connect(":memory:", isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        create_key_schema(conn)
        create_schema(conn)

        old_id = str(uuid.uuid4())
        new_id = str(uuid.uuid4())
        old_public = new_public()
        new_public_key = new_public()

        register_pending(
            conn, user_id=17, device_id="phone",
            public_key_b64=old_public, key_id=old_id,
        )
        activate_verified_key(
            conn, user_id=17, device_id="phone",
            key_id=old_id, verified_public_key_b64=old_public,
        )
        conn.commit()
        print("PASS: Existing active key")

        conn.execute("BEGIN IMMEDIATE")
        token = issue_recovery_grant(
            conn, user_id=17, device_id="phone",
            old_key_id=old_id, new_key_id=new_id,
            authorized_by=1,
        )
        conn.commit()
        print("PASS: One-time recovery grant issued")

        conn.execute("BEGIN IMMEDIATE")
        try:
            consume_grant_and_rotate(
                conn, token="incorrect-token",
                user_id=17, device_id="phone",
                old_key_id=old_id, new_key_id=new_id,
                verified_public_key_b64=new_public_key,
            )
            raise AssertionError("Invalid token accepted")
        except RecoveryAuthorizationError:
            pass
        conn.rollback()
        print("PASS: Invalid token rejected")

        conn.execute("BEGIN IMMEDIATE")
        try:
            consume_grant_and_rotate(
                conn, token=token,
                user_id=18, device_id="phone",
                old_key_id=old_id, new_key_id=new_id,
                verified_public_key_b64=new_public_key,
            )
            raise AssertionError("Wrong employee accepted")
        except RecoveryAuthorizationError:
            pass
        conn.rollback()
        print("PASS: Employee isolation")

        conn.execute("BEGIN IMMEDIATE")
        result = consume_grant_and_rotate(
            conn, token=token,
            user_id=17, device_id="phone",
            old_key_id=old_id, new_key_id=new_id,
            verified_public_key_b64=new_public_key,
        )
        assert result["status"] == "active"
        conn.commit()

        assert get_active_key(
            conn, user_id=17, device_id="phone"
        )["key_id"] == new_id
        print("PASS: Authorized atomic rotation")

        conn.execute("BEGIN IMMEDIATE")
        try:
            consume_grant_and_rotate(
                conn, token=token,
                user_id=17, device_id="phone",
                old_key_id=old_id,
                new_key_id=new_id,
                verified_public_key_b64=new_public_key,
            )
            raise AssertionError("Replay accepted")
        except RecoveryAuthorizationError:
            pass
        conn.rollback()
        print("PASS: Token replay rejected")

        old_status = conn.execute(
            """SELECT status FROM mobile_clock_auth_keys_v37
               WHERE key_id=?""",
            (old_id,),
        ).fetchone()[0]
        assert old_status == "revoked"
        print("PASS: Old key revoked")
        print("PASS: In-memory tests")
        print("RESULT: PASS")
    finally:
        conn.close()


if __name__ == "__main__":
    self_test()