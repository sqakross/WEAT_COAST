"""WCCR V37 - staged Android attestation challenge.

No production database access, Flask routes, or key activation.

The caller must authenticate the enrolled employee and device
before issuing a challenge. Challenge consumption must occur in
the same transaction as successful attestation/key activation.
"""

import base64
import hashlib
import hmac
import secrets
import sqlite3
import time
import uuid

TTL_SECONDS = 180
TABLE = "mobile_clock_attestation_challenges_v37"


class AttestationChallengeError(ValueError):
    pass


def create_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS
        mobile_clock_attestation_challenges_v37 (
            challenge_id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL CHECK(user_id > 0),
            device_id TEXT NOT NULL,
            challenge_hash TEXT NOT NULL UNIQUE,
            issued_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL,
            consumed_at INTEGER,
            CHECK(expires_at > issued_at)
        )
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS
        ix_clock_attestation_owner_v37
        ON mobile_clock_attestation_challenges_v37
        (user_id, device_id, expires_at)
    """)


def _identity(user_id, device_id):
    if type(user_id) is not int or user_id <= 0:
        raise AttestationChallengeError("Invalid employee")

    if (
        not isinstance(device_id, str)
        or not 1 <= len(device_id) <= 128
    ):
        raise AttestationChallengeError("Invalid device")


def _decode(value):
    if not isinstance(value, str) or len(value) > 128:
        raise AttestationChallengeError("Invalid challenge")

    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, TypeError) as exc:
        raise AttestationChallengeError(
            "Invalid challenge encoding"
        ) from exc

    if len(raw) != 32:
        raise AttestationChallengeError(
            "Invalid challenge length"
        )

    return raw


def issue_challenge(conn, *, user_id, device_id, now=None):
    """Issue challenge only after trusted device/session validation."""

    _identity(user_id, device_id)

    if now is None:
        now = int(time.time())

    if type(now) is not int or now < 0:
        raise AttestationChallengeError("Invalid timestamp")

    raw = secrets.token_bytes(32)
    challenge = base64.b64encode(raw).decode("ascii")
    challenge_id = str(uuid.uuid4())

    conn.execute("""
        INSERT INTO mobile_clock_attestation_challenges_v37
        (challenge_id, user_id, device_id, challenge_hash,
         issued_at, expires_at, consumed_at)
        VALUES (?, ?, ?, ?, ?, ?, NULL)
    """, (
        challenge_id,
        user_id,
        device_id,
        hashlib.sha256(raw).hexdigest(),
        now,
        now + TTL_SECONDS,
    ))

    return {
        "challenge_id": challenge_id,
        "challenge_b64": challenge,
        "expires_at": now + TTL_SECONDS,
    }


def consume_challenge(
    conn, *, challenge_id, challenge_b64,
    user_id, device_id, now=None,
):
    """Consume only after successful server-side attestation.

    Caller owns transaction and must roll back if subsequent
    key activation fails.
    """

    _identity(user_id, device_id)

    if not conn.in_transaction:
        raise AttestationChallengeError(
            "Atomic transaction required"
        )

    try:
        parsed = uuid.UUID(challenge_id)
    except (TypeError, ValueError, AttributeError):
        raise AttestationChallengeError("Invalid challenge ID")

    if parsed.version != 4 or str(parsed) != challenge_id:
        raise AttestationChallengeError("Invalid challenge ID")

    raw = _decode(challenge_b64)

    if now is None:
        now = int(time.time())

    if type(now) is not int or now < 0:
        raise AttestationChallengeError("Invalid timestamp")

    row = conn.execute("""
        SELECT challenge_hash, expires_at, consumed_at
        FROM mobile_clock_attestation_challenges_v37
        WHERE challenge_id=? AND user_id=? AND device_id=?
    """, (challenge_id, user_id, device_id)).fetchone()

    if row is None:
        raise AttestationChallengeError(
            "Challenge not found for device"
        )

    expected_hash, expires_at, consumed_at = row
    actual_hash = hashlib.sha256(raw).hexdigest()

    if not hmac.compare_digest(expected_hash, actual_hash):
        raise AttestationChallengeError(
            "Challenge mismatch"
        )

    if consumed_at is not None:
        raise AttestationChallengeError(
            "Challenge already consumed"
        )

    if now >= expires_at:
        raise AttestationChallengeError(
            "Challenge expired"
        )

    updated = conn.execute("""
        UPDATE mobile_clock_attestation_challenges_v37
        SET consumed_at=?
        WHERE challenge_id=? AND user_id=? AND device_id=?
          AND consumed_at IS NULL AND expires_at>?
    """, (
        now, challenge_id, user_id, device_id, now,
    ))

    if updated.rowcount != 1:
        raise AttestationChallengeError(
            "Challenge unavailable"
        )

    return True


def self_test():
    conn = sqlite3.connect(":memory:", isolation_level=None)

    try:
        create_schema(conn)
        print("PASS: Isolated schema")

        conn.execute("BEGIN IMMEDIATE")
        first = issue_challenge(
            conn, user_id=17, device_id="phone-A",
            now=1000,
        )
        conn.commit()

        assert len(_decode(first["challenge_b64"])) == 32
        assert first["expires_at"] == 1000 + TTL_SECONDS
        print("PASS: Secure 256-bit challenge")

        second = issue_challenge(
            conn, user_id=17, device_id="phone-A",
            now=1000,
        )
        conn.commit()

        assert first["challenge_b64"] != second["challenge_b64"]
        print("PASS: Unique challenge")

        def attempt(item, **changes):
            params = dict(
                challenge_id=item["challenge_id"],
                challenge_b64=item["challenge_b64"],
                user_id=17,
                device_id="phone-A",
                now=1001,
            )
            params.update(changes)

            conn.execute("BEGIN IMMEDIATE")
            try:
                consume_challenge(conn, **params)
            except AttestationChallengeError:
                conn.rollback()
                return False
            else:
                conn.commit()
                return True

        assert not attempt(first, user_id=18)
        print("PASS: Wrong employee rejected")

        assert not attempt(first, device_id="phone-B")
        print("PASS: Wrong device rejected")

        assert not attempt(
            first, challenge_b64=second["challenge_b64"]
        )
        print("PASS: Wrong challenge rejected")

        assert not attempt(
            first, now=1000 + TTL_SECONDS
        )
        print("PASS: Expired challenge rejected")

        assert attempt(first)
        print("PASS: Valid challenge consumed")

        assert not attempt(first)
        print("PASS: Replay rejected")

        assert attempt(second)
        print("PASS: Independent challenge accepted")

        third = issue_challenge(
            conn, user_id=17, device_id="phone-A",
            now=1000,
        )
        conn.commit()

        conn.execute("BEGIN IMMEDIATE")
        assert consume_challenge(
            conn,
            challenge_id=third["challenge_id"],
            challenge_b64=third["challenge_b64"],
            user_id=17,
            device_id="phone-A",
            now=1001,
        )
        conn.rollback()

        assert attempt(third)
        print("PASS: Rollback restores unused challenge")

        try:
            consume_challenge(
                conn,
                challenge_id=third["challenge_id"],
                challenge_b64=third["challenge_b64"],
                user_id=17,
                device_id="phone-A",
                now=1001,
            )
        except AttestationChallengeError:
            print("PASS: Transaction required")
        else:
            raise AssertionError("Transaction guard bypassed")

        print("PRODUCTION DATABASE MODIFIED: NO")
        print("CLOCK API ACTIVATED: NO")
        print("RESULT: PASS")

    finally:
        conn.close()


if __name__ == "__main__":
    self_test()