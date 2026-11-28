"""WCCR Automatic Enrollment V2.2 - isolated activation service.

No Flask endpoints. No production migrations.
The HTTP layer must independently authenticate and authorize callers.
"""

import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from mobile_api.device_crypto_v2 import (
    ALGORITHM,
    verify_versioned_signature,
)
from mobile_api.pending_enrollment_v21 import utcnow

DOMAIN = b"WCCR-AUTO-ACTIVATE-V22\x00"


class ActivationError(ValueError):
    pass


def create_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mobile_activation_challenges_v22 (
            challenge_id TEXT PRIMARY KEY,
            request_id TEXT NOT NULL,
            nonce BLOB NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            consumed_at TEXT,
            status TEXT NOT NULL CHECK (
                status IN ('pending', 'consumed')
            )
        )
    """)
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS
        idx_activation_v22_pending
        ON mobile_activation_challenges_v22(request_id)
        WHERE status='pending'
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mobile_activation_completed_v22 (
            request_id TEXT PRIMARY KEY,
            challenge_id TEXT NOT NULL UNIQUE,
            activated_at TEXT NOT NULL
        )
    """)
    conn.commit()


def _request(conn, request_id):
    if type(request_id) is not str:
        raise ActivationError("Invalid request ID")
    try:
        if str(uuid.UUID(request_id)) != request_id:
            raise ValueError()
    except ValueError:
        raise ActivationError("Invalid request ID") from None

    return conn.execute("""
        SELECT user_id, device_id, public_key,
               key_fingerprint, status, expires_at, decided_by
        FROM mobile_pending_enrollment_v21
        WHERE request_id=?
    """, (request_id,)).fetchone()


def _validate_request(row):
    if row is None or row[4] != "approved":
        raise ActivationError("Request not approved")

    if datetime.fromisoformat(row[5]) <= utcnow():
        raise ActivationError("Request expired")

    if type(row[6]) is not int or row[6] <= 0:
        raise ActivationError("Missing administrator approval")

    if not secrets.compare_digest(
        bytes(row[3]), hashlib.sha256(bytes(row[2])).digest()
    ):
        raise ActivationError("Public key binding mismatch")


def signing_bytes(challenge_id, request_id, user_id,
                  device_id, fingerprint, nonce):
    return (
        DOMAIN
        + challenge_id.encode("ascii") + b"\x00"
        + request_id.encode("ascii") + b"\x00"
        + str(user_id).encode("ascii") + b"\x00"
        + device_id.encode("ascii") + b"\x00"
        + bytes(fingerprint)
        + bytes(nonce)
    )


def issue_challenge(conn, request_id):
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = _request(conn, request_id)
        _validate_request(row)
        from mobile_api.replacement_policy_v4379 import initialize, registration_allowed
        initialize(conn)
        if not registration_allowed(conn, row[0]):
            raise ActivationError("Registration not authorized")

        completed = conn.execute("""
            SELECT 1 FROM mobile_activation_completed_v22
            WHERE request_id=?
        """, (request_id,)).fetchone()
        if completed:
            raise ActivationError("Already activated")

        active = conn.execute("""
            SELECT 1 FROM mobile_registered_devices
            WHERE user_id=? AND status='active'
        """, (row[0],)).fetchone()
        if active:
            raise ActivationError("Employee already has an active device")

        # Expired challenges can be replaced.
        timestamp = utcnow()
        old = conn.execute("""
            SELECT challenge_id, expires_at
            FROM mobile_activation_challenges_v22
            WHERE request_id=? AND status='pending'
        """, (request_id,)).fetchone()

        if old:
            if datetime.fromisoformat(old[1]) > timestamp:
                raise ActivationError("Challenge already pending")
            conn.execute("""
                UPDATE mobile_activation_challenges_v22
                SET status='consumed', consumed_at=?
                WHERE challenge_id=?
            """, (timestamp.isoformat(), old[0]))

        challenge_id = str(uuid.uuid4())
        nonce = secrets.token_bytes(32)
        expires = timestamp + timedelta(minutes=5)

        conn.execute("""
            INSERT INTO mobile_activation_challenges_v22
            (challenge_id, request_id, nonce,
             created_at, expires_at, status)
            VALUES (?, ?, ?, ?, ?, 'pending')
        """, (
            challenge_id, request_id, nonce,
            timestamp.isoformat(), expires.isoformat()
        ))
        conn.commit()

        return {
            "challenge_id": challenge_id,
            "nonce": nonce,
            "expires_at": expires.isoformat(),
        }
    except BaseException:
        conn.rollback()
        raise


def activate(conn, request_id, challenge_id, signature_der):
    if type(signature_der) is not bytes:
        raise ActivationError("Invalid signature")

    conn.execute("BEGIN IMMEDIATE")
    try:
        row = _request(conn, request_id)
        _validate_request(row)
        from mobile_api.replacement_policy_v4379 import initialize, registration_allowed
        initialize(conn)
        if not registration_allowed(conn, row[0]):
            raise ActivationError("Registration not authorized")

        challenge = conn.execute("""
            SELECT nonce, expires_at, status
            FROM mobile_activation_challenges_v22
            WHERE challenge_id=? AND request_id=?
        """, (challenge_id, request_id)).fetchone()

        if challenge is None or challenge[2] != "pending":
            raise ActivationError("Challenge unavailable")

        timestamp = utcnow()
        if datetime.fromisoformat(challenge[1]) <= timestamp:
            raise ActivationError("Challenge expired")

        message = signing_bytes(
            challenge_id, request_id, row[0],
            row[1], row[3], challenge[0]
        )

        try:
            valid = verify_versioned_signature(
                ALGORITHM, bytes(row[2]), message, signature_der
            )
        except ValueError:
            valid = False

        if not valid:
            raise ActivationError("Invalid device signature")

        active = conn.execute("""
            SELECT 1 FROM mobile_registered_devices
            WHERE user_id=? AND status='active'
        """, (row[0],)).fetchone()
        if active:
            raise ActivationError("Employee already has an active device")

        completed = conn.execute("""
            SELECT 1 FROM mobile_activation_completed_v22
            WHERE request_id=?
        """, (request_id,)).fetchone()
        if completed:
            raise ActivationError("Already activated")

        # WCCR_V4375_SAME_PHONE_REPLACEMENT
        previous = conn.execute("""
            SELECT user_id, status, public_key,
                   key_algorithm, revoked_at
            FROM mobile_registered_devices
            WHERE device_id=?
        """, (row[1],)).fetchone()

        if previous is None:
            conn.execute("""
                INSERT INTO mobile_registered_devices
                (user_id, device_id, public_key, key_algorithm,
                 status, registered_at, registered_by)
                VALUES (?, ?, ?, ?, 'active', ?, ?)
            """, (
                row[0], row[1], row[2], ALGORITHM,
                timestamp.isoformat(), row[6]
            ))

        else:
            if previous[0] != row[0]:
                raise ActivationError("Device owner mismatch")

            if previous[1] != "revoked":
                raise ActivationError("Device unavailable")

            if not _wccr_v4375_replacement_allowed(
                conn, row[0], row[1]
            ):
                raise ActivationError("Replacement not authorized")

            # Same physical device must prove possession
            # of the previously registered identity key.
            if (
                bytes(previous[2]) != bytes(row[2])
                or previous[3] != ALGORITHM
            ):
                raise ActivationError("Device identity changed")

            approval = conn.execute("""
                SELECT created_at, decided_at, status,
                       decided_by
                FROM mobile_pending_enrollment_v21
                WHERE request_id=? AND user_id=?
                  AND device_id=?
            """, (
                request_id, row[0], row[1]
            )).fetchone()

            if (
                approval is None
                or approval[2] != "approved"
                or approval[3] != row[6]
                or not approval[1]
            ):
                raise ActivationError("Fresh approval required")

            def replacement_time(value):
                result = datetime.fromisoformat(value)
                if result.tzinfo is None:
                    from datetime import timezone
                    result = result.replace(tzinfo=timezone.utc)
                return result

            revoked_time = replacement_time(previous[4])
            created_time = replacement_time(approval[0])
            approved_time = replacement_time(approval[1])

            if not (
                revoked_time < created_time
                <= approved_time <= timestamp
            ):
                raise ActivationError("Fresh approval required")

            # Prevent old secure sessions from becoming
            # usable when the device is active again.
            conn.execute("""
                UPDATE mobile_sessions_v369
                SET revoked=1
                WHERE user_id=? AND device_id=?
            """, (row[0], row[1]))

            changed_device = conn.execute("""
                UPDATE mobile_registered_devices
                SET status='active',
                    registered_at=?,
                    registered_by=?,
                    revoked_at=NULL,
                    revoked_by=NULL,
                    revocation_reason=NULL
                WHERE user_id=? AND device_id=?
                  AND status='revoked'
            """, (
                timestamp.isoformat(), row[6],
                row[0], row[1]
            ))

            if changed_device.rowcount != 1:
                raise ActivationError("Replacement conflict")


        conn.execute("""
            INSERT INTO mobile_device_audit
            (event_id, actor_id, user_id, device_id,
             action, occurred_at, challenge_id, reason)
            VALUES (?, ?, ?, ?, 'register', ?, ?, NULL)
        """, (
            str(uuid.uuid4()), row[6], row[0],
            row[1], timestamp.isoformat(), challenge_id
        ))

        conn.execute("""
            INSERT INTO mobile_activation_completed_v22
            (request_id, challenge_id, activated_at)
            VALUES (?, ?, ?)
        """, (request_id, challenge_id, timestamp.isoformat()))

        changed = conn.execute("""
            UPDATE mobile_activation_challenges_v22
            SET status='consumed', consumed_at=?
            WHERE challenge_id=? AND status='pending'
        """, (timestamp.isoformat(), challenge_id))

        if changed.rowcount != 1:
            raise ActivationError("Challenge already consumed")

        from mobile_api.replacement_policy_v4379 import consume_permission
        consume_permission(conn, row[0])
        conn.commit()
        return {
            "user_id": row[0],
            "device_id": row[1],
            "status": "active",
        }
    except BaseException:
        conn.rollback()
        raise



def _wccr_v4375_replacement_allowed(conn, uid, did):
    from mobile_api.replacement_policy_v4379 import (
        registration_allowed,
    )
    row = conn.execute(
        "SELECT status FROM mobile_registered_devices "
        "WHERE user_id=? AND device_id=?",
        (uid, did)
    ).fetchone()
    return bool(
        row and row[0] == "revoked"
        and registration_allowed(conn, uid)
    )
