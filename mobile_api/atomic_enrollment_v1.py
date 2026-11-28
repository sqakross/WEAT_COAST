"""WCCR mobile atomic enrollment.

Database operations are intentionally independent of Flask.
Callers must provide a trusted, authenticated actor object.
"""

import hashlib
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

from mobile_api.device_crypto_v2 import (
    ALGORITHM,
    load_p256_public_key,
    verify_versioned_signature,
)
from mobile_api.enrollment_policy import (
    require_enrollment_admin,
    require_distinct_target,
)

DOMAIN = b"WCCR-MOBILE-ENROLL-V1\x00"


class AtomicEnrollmentError(ValueError):
    pass


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def canonical_uuid(value):
    if type(value) is not str:
        raise AtomicEnrollmentError("Invalid UUID")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError):
        raise AtomicEnrollmentError("Invalid UUID") from None
    if parsed.version != 4 or str(parsed) != value:
        raise AtomicEnrollmentError("Expected canonical UUIDv4")
    return value


def signing_bytes(row):
    return (
        DOMAIN
        + row["id"].encode("ascii")
        + b"\x00"
        + str(row["actor_id"]).encode("ascii")
        + b"\x00"
        + str(row["user_id"]).encode("ascii")
        + b"\x00"
        + row["device_id"].encode("ascii")
        + b"\x00"
        + bytes(row["key_fingerprint"])
        + bytes(row["nonce"])
    )


def begin_enrollment(
    conn, actor, user_id, device_id, public_key_der
):
    actor_id = require_enrollment_admin(actor, "register")
    require_distinct_target(actor_id, user_id)
    device_id = canonical_uuid(device_id)
    load_p256_public_key(public_key_der)

    fingerprint = hashlib.sha256(public_key_der).digest()
    challenge_id = str(uuid.uuid4())
    nonce = secrets.token_bytes(32)
    now = utcnow()
    expires = now + timedelta(minutes=5)

    conn.execute("BEGIN IMMEDIATE")
    try:

        history = conn.execute(
            "SELECT 1 FROM mobile_registered_devices "
            "WHERE user_id=?",
            (user_id,)
        ).fetchone()

        if history:
            raise AtomicEnrollmentError(
                "Use employee phone registration and approval"
            )
        existing = conn.execute(
            """
            SELECT 1 FROM mobile_registered_devices
            WHERE user_id=? AND status='active'
            """,
            (user_id,),
        ).fetchone()

        if existing:
            raise AtomicEnrollmentError(
                "Employee already has an active device"
            )

        conn.execute(
            """
            INSERT INTO mobile_enrollment_challenges
            (id, actor_id, user_id, device_id,
             key_algorithm, key_fingerprint, nonce,
             created_at, expires_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
            """,
            (
                challenge_id, actor_id, user_id, device_id,
                ALGORITHM, fingerprint, nonce,
                now.isoformat(), expires.isoformat(),
            ),
        )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise

    return {
        "challenge_id": challenge_id,
        "nonce": nonce,
        "expires_at": expires.isoformat(),
    }


def confirm_enrollment(
    conn, actor, challenge_id, user_id,
    device_id, public_key_der, signature_der
):
    actor_id = require_enrollment_admin(actor, "register")
    require_distinct_target(actor_id, user_id)
    challenge_id = canonical_uuid(challenge_id)
    device_id = canonical_uuid(device_id)
    load_p256_public_key(public_key_der)

    conn.execute("BEGIN IMMEDIATE")
    try:

        history = conn.execute(
            "SELECT 1 FROM mobile_registered_devices "
            "WHERE user_id=?",
            (user_id,)
        ).fetchone()

        if history:
            raise AtomicEnrollmentError(
                "Use employee phone registration and approval"
            )
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT * FROM mobile_enrollment_challenges
            WHERE id=? AND status='pending'
            """,
            (challenge_id,),
        ).fetchone()

        if row is None:
            raise AtomicEnrollmentError(
                "Challenge unavailable or already consumed"
            )

        now = utcnow()
        if datetime.fromisoformat(row["expires_at"]) <= now:
            raise AtomicEnrollmentError("Challenge expired")

        if (
            row["actor_id"] != actor_id
            or row["user_id"] != user_id
            or row["device_id"] != device_id
            or row["key_algorithm"] != ALGORITHM
            or not secrets.compare_digest(
                bytes(row["key_fingerprint"]),
                hashlib.sha256(public_key_der).digest(),
            )
        ):
            raise AtomicEnrollmentError(
                "Challenge binding mismatch"
            )

        if not verify_versioned_signature(
            ALGORITHM,
            public_key_der,
            signing_bytes(row),
            signature_der,
        ):
            raise AtomicEnrollmentError(
                "Invalid enrollment signature"
            )

        active = conn.execute(
            """
            SELECT 1 FROM mobile_registered_devices
            WHERE user_id=? AND status='active'
            """,
            (user_id,),
        ).fetchone()

        if active:
            raise AtomicEnrollmentError(
                "Employee already has an active device"
            )

        conn.execute(
            """
            INSERT INTO mobile_registered_devices
            (user_id, device_id, public_key, key_algorithm,
             status, registered_at, registered_by)
            VALUES (?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                user_id, device_id, public_key_der,
                ALGORITHM, now.isoformat(), actor_id,
            ),
        )

        conn.execute(
            """
            INSERT INTO mobile_device_audit
            (event_id, actor_id, user_id, device_id,
             action, occurred_at, challenge_id, reason)
            VALUES (?, ?, ?, ?, 'register', ?, ?, NULL)
            """,
            (
                str(uuid.uuid4()), actor_id, user_id,
                device_id, now.isoformat(), challenge_id,
            ),
        )

        changed = conn.execute(
            """
            UPDATE mobile_enrollment_challenges
            SET status='consumed', consumed_at=?
            WHERE id=? AND status='pending'
            """,
            (now.isoformat(), challenge_id),
        )

        if changed.rowcount != 1:
            raise AtomicEnrollmentError(
                "Challenge already consumed"
            )

        conn.commit()
        return {
            "user_id": user_id,
            "device_id": device_id,
            "status": "active",
            "registered": True,
        }

    except BaseException:
        conn.rollback()
        raise


def revoke_device(conn, actor, user_id, device_id, reason, action='block'):
    actor_id = require_enrollment_admin(actor, "revoke")
    require_distinct_target(actor_id, user_id)
    device_id = canonical_uuid(device_id)

    if type(reason) is not str or not reason.strip():
        raise AtomicEnrollmentError("Revocation reason required")


    if action not in ("block", "replace", "allow"):
        raise AtomicEnrollmentError("Invalid phone action")

    if action in ("replace", "allow"):
        require_enrollment_admin(actor, "register")

    now = utcnow()

    conn.execute("BEGIN IMMEDIATE")
    try:

        from mobile_api.replacement_transaction_v4379 import (
            apply_revocation_policy,
        )

        if action == "allow":
            existing = conn.execute(
                "SELECT 1 FROM mobile_registered_devices "
                "WHERE user_id=? AND device_id=? AND status='revoked'",
                (user_id, device_id)
            ).fetchone()

            if not existing:
                raise AtomicEnrollmentError("Revoked phone not found")

            try:
                apply_revocation_policy(
                    conn, user_id, actor_id, action, now.isoformat()
                )
            except (ValueError, RuntimeError) as exc:
                raise AtomicEnrollmentError(str(exc)) from exc

            conn.execute(
                """
                INSERT INTO mobile_device_audit
                (event_id, actor_id, user_id, device_id,
                 action, occurred_at, reason)
                VALUES (?, ?, ?, ?, 'replace', ?, ?)
                """,
                (
                    str(uuid.uuid4()), actor_id, user_id,
                    device_id, now.isoformat(),
                    "Administrator allowed new registration",
                )
            )
            conn.commit()
            return True

        changed = conn.execute(
            """
            UPDATE mobile_registered_devices
            SET status='revoked',
                revoked_at=?,
                revoked_by=?,
                revocation_reason=?
            WHERE user_id=? AND device_id=? AND status='active'
            """,
            (
                now.isoformat(), actor_id, reason.strip(),
                user_id, device_id,
            ),
        )

        if changed.rowcount != 1:
            raise AtomicEnrollmentError(
                "Active device not found"
            )

        conn.execute(
            """
            INSERT INTO mobile_device_audit
            (event_id, actor_id, user_id, device_id,
             action, occurred_at, reason)
            VALUES (?, ?, ?, ?, 'revoke', ?, ?)
            """,
            (
                str(uuid.uuid4()), actor_id, user_id,
                device_id, now.isoformat(), reason.strip(),
            ),
        )


        apply_revocation_policy(
            conn, user_id, actor_id, action, now.isoformat()
        )
        conn.commit()
        return True

    except BaseException:
        conn.rollback()
        raise
