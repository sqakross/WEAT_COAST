"""WCCR V40.4 - guarded biometric key activation primitive.

This module does not independently authorize Android attestation.
The caller must verify hardware attestation and employee/device
authorization before calling activate_verified_key().
"""

import sqlite3
import time


class KeyActivationError(ValueError):
    pass


def activate_verified_key(
    conn, *,
    user_id,
    device_id,
    key_id,
    verified_public_key_b64,
):
    if not isinstance(conn, sqlite3.Connection):
        raise KeyActivationError("SQLite connection required")

    if not conn.in_transaction:
        raise KeyActivationError("Active transaction required")

    if type(user_id) is not int or user_id <= 0:
        raise KeyActivationError("Invalid employee")

    if not isinstance(device_id, str) or not device_id:
        raise KeyActivationError("Invalid device")

    if not isinstance(key_id, str) or not key_id:
        raise KeyActivationError("Invalid key ID")

    if not isinstance(verified_public_key_b64, str):
        raise KeyActivationError("Verified public key required")

    row = conn.execute(
        """
        SELECT public_key_b64, status
        FROM mobile_clock_auth_keys_v37
        WHERE user_id=? AND device_id=? AND key_id=?
        """,
        (user_id, device_id, key_id),
    ).fetchone()

    if row is None:
        raise KeyActivationError("Registered key not found")

    if row[1] != "pending":
        raise KeyActivationError("Key is not pending")

    if row[0] != verified_public_key_b64:
        raise KeyActivationError("Public key binding mismatch")

    active = conn.execute(
        """
        SELECT 1
        FROM mobile_clock_auth_keys_v37
        WHERE user_id=? AND device_id=? AND status='active'
        LIMIT 1
        """,
        (user_id, device_id),
    ).fetchone()

    if active:
        raise KeyActivationError("Active biometric key already exists")

    result = conn.execute(
        """
        UPDATE mobile_clock_auth_keys_v37
        SET status='active', activated_at=?
        WHERE user_id=? AND device_id=? AND key_id=?
          AND status='pending'
        """,
        (int(time.time()), user_id, device_id, key_id),
    )

    if result.rowcount != 1:
        raise KeyActivationError("Concurrent key activation")

    return {"key_id": key_id, "status": "active"}


def self_test():
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            """
            CREATE TABLE mobile_clock_auth_keys_v37 (
                user_id INTEGER,
                device_id TEXT,
                key_id TEXT,
                public_key_b64 TEXT,
                status TEXT,
                activated_at INTEGER
            )
            """
        )
        conn.commit()

        conn.execute(
            """
            INSERT INTO mobile_clock_auth_keys_v37
            VALUES (1,'phone','key-1','public-key','pending',NULL)
            """
        )
        conn.commit()

        conn.execute("BEGIN IMMEDIATE")

        try:
            activate_verified_key(
                conn,
                user_id=1,
                device_id="phone",
                key_id="key-1",
                verified_public_key_b64="wrong-key",
            )
        except KeyActivationError:
            pass
        else:
            raise AssertionError("Wrong key accepted")

        result = activate_verified_key(
            conn,
            user_id=1,
            device_id="phone",
            key_id="key-1",
            verified_public_key_b64="public-key",
        )
        assert result["status"] == "active"

        try:
            activate_verified_key(
                conn,
                user_id=1,
                device_id="phone",
                key_id="key-1",
                verified_public_key_b64="public-key",
            )
        except KeyActivationError:
            pass
        else:
            raise AssertionError("Repeated activation accepted")

        conn.rollback()

        print("PASS: Wrong public key rejected")
        print("PASS: Pending key activation")
        print("PASS: Repeated activation rejected")
        print("PASS: Isolated in-memory tests")
        print("PRODUCTION DATABASE MODIFIED: NO")
        print("RESULT: PASS")
    finally:
        conn.close()


if __name__ == "__main__":
    self_test()

# WCCR_BIOMETRIC_KEY_PROOF_V1
def verify_key_possession(public_key_b64, challenge, signature_b64):
    """Verify ECDSA P-256 proof over an exact server challenge."""
    import base64
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.exceptions import InvalidSignature
    try:
        if not isinstance(challenge, bytes) or len(challenge) != 32:
            return False
        if not isinstance(public_key_b64, str) or not isinstance(signature_b64, str):
            return False
        if len(public_key_b64) > 2048 or len(signature_b64) > 1024:
            return False
        raw_key = base64.b64decode(public_key_b64, validate=True)
        signature = base64.b64decode(signature_b64, validate=True)
        key = serialization.load_der_public_key(raw_key)
        if not isinstance(key, ec.EllipticCurvePublicKey):
            return False
        if not isinstance(key.curve, ec.SECP256R1):
            return False
        key.verify(signature, challenge, ec.ECDSA(hashes.SHA256()))
        return True
    except (ValueError, TypeError, InvalidSignature, Exception):
        return False
