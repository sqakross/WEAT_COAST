# WCCR_MOBILE_QUICK_LOGIN_V433_STEP3
"""Staged quick-login primitives. No routes or import-time DB changes."""
import hashlib
import secrets
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

CHALLENGE_TTL = 120
GRANT_TTL = 30 * 86400

SCHEMA = """
CREATE TABLE IF NOT EXISTS mobile_quick_grants_v433 (
    user_id INTEGER NOT NULL,
    device_id TEXT NOT NULL,
    public_key_der BLOB NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    expires_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (user_id, device_id)
);
CREATE TABLE IF NOT EXISTS mobile_quick_challenges_v433 (
    challenge_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    device_id TEXT NOT NULL,
    challenge_hash TEXT NOT NULL,
    expires_at INTEGER NOT NULL,
    consumed_at INTEGER
);
"""

def create_schema(conn):
    conn.executescript(SCHEMA)

def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def _key(data):
    if not isinstance(data, bytes) or len(data) > 512:
        raise ValueError("Invalid public key")
    key = serialization.load_der_public_key(data)
    if not isinstance(key, ec.EllipticCurvePublicKey):
        raise ValueError("Expected EC public key")
    if not isinstance(key.curve, ec.SECP256R1):
        raise ValueError("Expected P-256 public key")
    return key

def enable_grant(conn, user_id, device_id, public_key_der, now=None):
    """Caller must verify password-authenticated user and active device.

    Public key must be bound to per-operation Android user authentication.
    """
    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid user")
    if not isinstance(device_id, str) or not 1 <= len(device_id) <= 128:
        raise ValueError("Invalid device")
    _key(public_key_der)
    now = int(time.time()) if now is None else int(now)
    conn.execute("""
        INSERT INTO mobile_quick_grants_v433
        (user_id, device_id, public_key_der, enabled, expires_at, updated_at)
        VALUES (?, ?, ?, 1, ?, ?)
        ON CONFLICT(user_id, device_id) DO UPDATE SET
          public_key_der=excluded.public_key_der,
          enabled=1,
          expires_at=excluded.expires_at,
          updated_at=excluded.updated_at
    """, (user_id, device_id, public_key_der,
          now + GRANT_TTL, now))

def disable_grant(conn, user_id, device_id):
    conn.execute("""
        UPDATE mobile_quick_grants_v433
        SET enabled=0
        WHERE user_id=? AND device_id=?
    """, (user_id, device_id))
    conn.execute("""
        DELETE FROM mobile_quick_challenges_v433
        WHERE user_id=? AND device_id=?
    """, (user_id, device_id))

def active_grant(conn, user_id, device_id, now=None):
    now = int(time.time()) if now is None else int(now)
    row = conn.execute("""
        SELECT public_key_der FROM mobile_quick_grants_v433
        WHERE user_id=? AND device_id=? AND enabled=1
          AND expires_at>?
    """, (user_id, device_id, now)).fetchone()
    return None if row is None else row[0]

def new_challenge(conn, user_id, device_id, now=None):
    now = int(time.time()) if now is None else int(now)
    if active_grant(conn, user_id, device_id, now) is None:
        return None
    challenge_id = secrets.token_urlsafe(24)
    challenge = secrets.token_urlsafe(32)
    conn.execute("""
        INSERT INTO mobile_quick_challenges_v433
        (challenge_id, user_id, device_id, challenge_hash, expires_at)
        VALUES (?, ?, ?, ?, ?)
    """, (challenge_id, user_id, device_id,
          _hash(challenge), now + CHALLENGE_TTL))
    return {"challenge_id": challenge_id,
            "challenge": challenge,
            "expires_in": CHALLENGE_TTL}

def canonical_proof(user_id, device_id, challenge_id, challenge):
    return ("\n".join((
        "WCCR-QUICK-LOGIN-V433",
        str(user_id),
        device_id,
        challenge_id,
        challenge
    ))).encode("utf-8")

def verify_and_consume(conn, user_id, device_id,
                       challenge_id, challenge, signature, now=None):
    """Caller must use BEGIN IMMEDIATE and verify employee/device status."""
    now = int(time.time()) if now is None else int(now)
    public_key_der = active_grant(conn, user_id, device_id, now)
    if public_key_der is None:
        return False
    if not isinstance(signature, bytes) or len(signature) > 128:
        return False
    if not all(isinstance(x, str) and 1 <= len(x) <= 128
               for x in (challenge_id, challenge)):
        return False
    row = conn.execute("""
        SELECT challenge_hash FROM mobile_quick_challenges_v433
        WHERE challenge_id=? AND user_id=? AND device_id=?
          AND expires_at>? AND consumed_at IS NULL
    """, (challenge_id, user_id, device_id, now)).fetchone()
    if row is None:
        return False
    if not secrets.compare_digest(row[0], _hash(challenge)):
        return False
    try:
        _key(public_key_der).verify(
            signature,
            canonical_proof(user_id, device_id, challenge_id, challenge),
            ec.ECDSA(hashes.SHA256())
        )
    except (InvalidSignature, ValueError, TypeError):
        return False
    changed = conn.execute("""
        UPDATE mobile_quick_challenges_v433
        SET consumed_at=?
        WHERE challenge_id=? AND user_id=? AND device_id=?
          AND consumed_at IS NULL AND expires_at>?
    """, (now, challenge_id, user_id, device_id, now))
    return changed.rowcount == 1
