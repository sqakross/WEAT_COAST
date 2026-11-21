# WCCR_MOBILE_SESSION_V369
"""Device-bound mobile session primitives.

No routes are registered by this module.
No database is modified during import.
"""

import base64
import hashlib
import hmac
import secrets
import sqlite3
import time
from contextlib import closing

from mobile_api.device_crypto_v2 import (
    verify_versioned_signature,
)

ALGORITHM = "ECDSA_P256_SHA256"
CHALLENGE_TTL = 120
SESSION_TTL = 900

SCHEMA = """
CREATE TABLE IF NOT EXISTS mobile_session_challenges_v369 (
    challenge_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    device_id TEXT NOT NULL,
    challenge_hash TEXT NOT NULL,
    expires_at INTEGER NOT NULL,
    consumed_at INTEGER
);

CREATE TABLE IF NOT EXISTS mobile_sessions_v369 (
    session_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    device_id TEXT NOT NULL,
    expires_at INTEGER NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS mobile_session_nonces_v369 (
    session_hash TEXT NOT NULL,
    nonce TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (session_hash, nonce)
);
"""

def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def create_schema(conn):
    """Explicit migration only; never called on import."""
    conn.executescript(SCHEMA)


def new_challenge(conn, user_id, device_id):
    now = int(time.time())
    challenge_id = secrets.token_urlsafe(24)
    challenge = secrets.token_urlsafe(32)

    conn.execute(
        """
        INSERT INTO mobile_session_challenges_v369
        (challenge_id, user_id, device_id,
         challenge_hash, expires_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            challenge_id,
            user_id,
            device_id,
            _hash(challenge),
            now + CHALLENGE_TTL,
        ),
    )

    return {
        "challenge_id": challenge_id,
        "challenge": challenge,
        "expires_in": CHALLENGE_TTL,
    }


def consume_challenge(
    conn,
    challenge_id,
    challenge,
    user_id,
    device_id,
):
    now = int(time.time())

    row = conn.execute(
        """
        SELECT challenge_hash, expires_at, consumed_at
        FROM mobile_session_challenges_v369
        WHERE challenge_id=?
          AND user_id=?
          AND device_id=?
        """,
        (challenge_id, user_id, device_id),
    ).fetchone()

    if row is None:
        return False

    stored_hash, expires_at, consumed_at = row

    if consumed_at is not None or expires_at <= now:
        return False

    if not hmac.compare_digest(
        stored_hash,
        _hash(challenge),
    ):
        return False

    changed = conn.execute(
        """
        UPDATE mobile_session_challenges_v369
        SET consumed_at=?
        WHERE challenge_id=?
          AND consumed_at IS NULL
          AND expires_at>?
        """,
        (now, challenge_id, now),
    )

    return changed.rowcount == 1


def verify_device_proof(
    public_key_der,
    message,
    signature_der,
):
    try:
        return verify_versioned_signature(
            ALGORITHM,
            public_key_der,
            message,
            signature_der,
        )
    except (ValueError, TypeError):
        return False


def issue_session(conn, user_id, device_id):
    token = secrets.token_urlsafe(48)
    now = int(time.time())

    conn.execute(
        """
        INSERT INTO mobile_sessions_v369
        (session_hash, user_id, device_id, expires_at)
        VALUES (?, ?, ?, ?)
        """,
        (
            _hash(token),
            user_id,
            device_id,
            now + SESSION_TTL,
        ),
    )

    return {
        "access_token": token,
        "token_type": "Bearer",
        "expires_in": SESSION_TTL,
    }


def valid_session(conn, token, user_id, device_id):
    if not isinstance(token, str) or not token:
        return False

    now = int(time.time())

    row = conn.execute(
        """
        SELECT 1
        FROM mobile_sessions_v369
        WHERE session_hash=?
          AND user_id=?
          AND device_id=?
          AND revoked=0
          AND expires_at>?
        """,
        (_hash(token), user_id, device_id, now),
    ).fetchone()

    return row is not None


def consume_nonce(conn, token, nonce):
    if (
        not isinstance(nonce, str)
        or not 16 <= len(nonce) <= 128
    ):
        return False

    try:
        conn.execute(
            """
            INSERT INTO mobile_session_nonces_v369
            (session_hash, nonce, created_at)
            VALUES (?, ?, ?)
            """,
            (_hash(token), nonce, int(time.time())),
        )
        return True
    except sqlite3.IntegrityError:
        return False


# WCCR_MOBILE_SESSION_V369_STEP2

def canonical_session_proof(
    user_id,
    device_id,
    challenge_id,
    challenge,
):
    """Canonical UTF-8 message for Android P-256 signing."""
    import uuid

    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid user")

    parsed = uuid.UUID(device_id)

    if parsed.version != 4 or str(parsed) != device_id:
        raise ValueError("Invalid device ID")

    for value in (challenge_id, challenge):
        if (
            not isinstance(value, str)
            or not 20 <= len(value) <= 128
            or not value.isascii()
            or not all(
                c.isalnum() or c in "-_"
                for c in value
            )
        ):
            raise ValueError("Invalid challenge")

    return (
        "WCCR-MOBILE-SESSION-V1\n"
        + str(user_id) + "\n"
        + device_id + "\n"
        + challenge_id + "\n"
        + challenge
    ).encode("utf-8")


def activate_signed_session(
    conn,
    user_id,
    device_id,
    challenge_id,
    challenge,
    signature_der,
):
    """Verify device ownership and consume challenge atomically.

    Caller must supply a connection with no active transaction.
    This function commits only its own transaction.
    """
    import sqlite3

    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid user")

    if not isinstance(signature_der, bytes):
        raise ValueError("Invalid signature")

    message = canonical_session_proof(
        user_id,
        device_id,
        challenge_id,
        challenge,
    )

    conn.execute("BEGIN IMMEDIATE")

    try:
        row = conn.execute(
            """
            SELECT public_key, key_algorithm
            FROM mobile_registered_devices
            WHERE user_id=?
              AND device_id=?
              AND status='active'
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id, device_id),
        ).fetchone()

        if row is None:
            conn.rollback()
            return None

        public_key, algorithm = row

        if algorithm != ALGORITHM:
            conn.rollback()
            return None

        try:
            verified = verify_versioned_signature(
                algorithm,
                public_key,
                message,
                signature_der,
            )
        except Exception:
            conn.rollback()
            return None

        if not verified:
            conn.rollback()
            return None

        if not consume_challenge(
            conn,
            challenge_id,
            challenge,
            user_id,
            device_id,
        ):
            conn.rollback()
            return None

        session = issue_session(
            conn,
            user_id,
            device_id,
        )

        conn.commit()
        return session

    except BaseException:
        conn.rollback()
        raise


def verify_active_session(
    conn,
    token,
    user_id,
    device_id,
):
    """Require valid session and active registered device."""
    if not valid_session(
        conn,
        token,
        user_id,
        device_id,
    ):
        return False

    row = conn.execute(
        """
        SELECT 1
        FROM mobile_registered_devices
        WHERE user_id=?
          AND device_id=?
          AND status='active'
        LIMIT 1
        """,
        (user_id, device_id),
    ).fetchone()

    return row is not None
