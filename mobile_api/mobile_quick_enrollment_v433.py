"""WCCR V4.33 - staged quick-login enrollment proof.

No Flask routes or production database changes.
Key possession alone is not Android Key Attestation.
"""

import hashlib
import secrets
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

MARKER = "WCCR_V433_STEP4B1_V2"
TTL = 120

SCHEMA = """
CREATE TABLE IF NOT EXISTS mobile_quick_enroll_challenges_v433 (
    challenge_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    device_id TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    challenge_hash TEXT NOT NULL,
    expires_at INTEGER NOT NULL,
    consumed_at INTEGER
);
"""

def create_schema(conn):
    conn.executescript(SCHEMA)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def public_key(der):
    if not isinstance(der, bytes) or not 1 <= len(der) <= 512:
        raise ValueError("Invalid public key")
    key = serialization.load_der_public_key(der)
    if not isinstance(key, ec.EllipticCurvePublicKey):
        raise ValueError("Expected EC public key")
    if not isinstance(key.curve, ec.SECP256R1):
        raise ValueError("Expected P-256 public key")
    return key

def canonical_proof(user_id, device_id, challenge_id, challenge, key_hash):
    return "\n".join((
        "WCCR-QUICK-ENROLL-V433",
        str(user_id),
        device_id,
        challenge_id,
        challenge,
        key_hash,
    )).encode("utf-8")

def new_challenge(conn, user_id, device_id, der, now=None):
    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid user")
    if not isinstance(device_id, str) or not 1 <= len(device_id) <= 128:
        raise ValueError("Invalid device")

    public_key(der)
    now = int(time.time()) if now is None else int(now)

    cid = secrets.token_urlsafe(24)
    challenge = secrets.token_urlsafe(32)
    key_hash = digest(der)

    conn.execute(
        """INSERT INTO mobile_quick_enroll_challenges_v433
        (challenge_id,user_id,device_id,key_hash,challenge_hash,expires_at)
        VALUES(?,?,?,?,?,?)""",
        (
            cid, user_id, device_id, key_hash,
            digest(challenge.encode("utf-8")), now + TTL,
        ),
    )

    return {
        "challenge_id": cid,
        "challenge": challenge,
        "key_hash": key_hash,
        "expires_in": TTL,
    }

def verify_and_consume(
    conn, user_id, device_id, der,
    challenge_id, challenge, signature, now=None
):
    """Caller must hold a BEGIN IMMEDIATE transaction."""
    now = int(time.time()) if now is None else int(now)

    if type(user_id) is not int or user_id <= 0:
        return False
    if not isinstance(device_id, str) or not 1 <= len(device_id) <= 128:
        return False
    if not isinstance(challenge_id, str) or not 1 <= len(challenge_id) <= 128:
        return False
    if not isinstance(challenge, str) or not 1 <= len(challenge) <= 128:
        return False
    if not isinstance(signature, bytes) or not 1 <= len(signature) <= 128:
        return False

    try:
        key = public_key(der)
    except (ValueError, TypeError):
        return False

    key_hash = digest(der)

    row = conn.execute(
        """SELECT challenge_hash
        FROM mobile_quick_enroll_challenges_v433
        WHERE challenge_id=? AND user_id=? AND device_id=?
        AND key_hash=? AND expires_at>? AND consumed_at IS NULL""",
        (challenge_id, user_id, device_id, key_hash, now),
    ).fetchone()

    if row is None:
        return False

    if not secrets.compare_digest(
        row[0], digest(challenge.encode("utf-8"))
    ):
        return False

    payload = canonical_proof(
        user_id, device_id, challenge_id, challenge, key_hash
    )

    try:
        key.verify(signature, payload, ec.ECDSA(hashes.SHA256()))
    except (InvalidSignature, ValueError, TypeError):
        return False

    result = conn.execute(
        """UPDATE mobile_quick_enroll_challenges_v433
        SET consumed_at=?
        WHERE challenge_id=? AND user_id=? AND device_id=?
        AND key_hash=? AND consumed_at IS NULL AND expires_at>?""",
        (now, challenge_id, user_id, device_id, key_hash, now),
    )

    return result.rowcount == 1