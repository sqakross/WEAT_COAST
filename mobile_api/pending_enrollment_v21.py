"""WCCR V2.1 enrollment request state machine.

Isolated SQLite component. No Flask routes or production migration.
Device activation requires a separate cryptographic proof step.
"""

import hashlib
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

from mobile_api.device_crypto_v2 import load_p256_public_key
from mobile_api.enrollment_policy import (
    require_enrollment_admin,
    require_distinct_target,
)


class EnrollmentV21Error(ValueError):
    pass


def utcnow():
    return datetime.now(timezone.utc)


def canonical_device_id(value):
    if type(value) is not str:
        raise EnrollmentV21Error("Invalid device ID")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError):
        raise EnrollmentV21Error("Invalid device ID") from None
    if parsed.version != 4 or str(parsed) != value:
        raise EnrollmentV21Error("Invalid device ID")
    return value


def create_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mobile_pending_enrollment_v21 (
            request_id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            device_id TEXT NOT NULL,
            public_key BLOB NOT NULL,
            key_fingerprint BLOB NOT NULL,
            status TEXT NOT NULL CHECK (
                status IN ('pending', 'approved', 'rejected')
            ),
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            decided_by INTEGER,
            decided_at TEXT
        )
    """)
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS
        idx_mobile_pending_v21_one_open
        ON mobile_pending_enrollment_v21(user_id)
        WHERE status IN ('pending', 'approved')
    """)
    conn.commit()


def create_request(conn, user_id, device_id, public_key_der):
    # user_id must come from a separately authenticated server context.
    if type(user_id) is not int or user_id <= 0:
        raise EnrollmentV21Error("Invalid employee")

    device_id = canonical_device_id(device_id)
    load_p256_public_key(public_key_der)

    request_id = str(uuid.uuid4())
    created = utcnow()
    expires = created + timedelta(hours=24)
    fingerprint = hashlib.sha256(public_key_der).digest()

    conn.execute("BEGIN IMMEDIATE")
    try:
        from mobile_api.replacement_policy_v4379 import initialize, registration_allowed
        initialize(conn)
        if not registration_allowed(conn, user_id):
            raise EnrollmentV21Error("Registration not authorized")
        # Expired requests must not permanently block new enrollment.
        conn.execute("""
            UPDATE mobile_pending_enrollment_v21
            SET status='rejected'
            WHERE user_id=?
              AND status IN ('pending', 'approved')
              AND (
                  expires_at<=?
                  OR EXISTS (
                      SELECT 1
                      FROM mobile_activation_completed_v22 AS c
                      WHERE c.request_id =
                          mobile_pending_enrollment_v21.request_id
                  )
              )
        """, (user_id, created.isoformat()))
        # WCCR_V4378_COMPLETED_REQUEST

        conn.execute("""
            INSERT INTO mobile_pending_enrollment_v21
            (request_id, user_id, device_id, public_key,
             key_fingerprint, status, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)
        """, (
            request_id, user_id, device_id,
            public_key_der, fingerprint,
            created.isoformat(), expires.isoformat()
        ))
        conn.commit()
    except BaseException:
        conn.rollback()
        raise

    return request_id


def decide(conn, request_id, actor, approve):
    if type(approve) is not bool:
        raise EnrollmentV21Error("Invalid decision")

    # Reuse WCCR ERP enrollment permission enforcement.
    actor_id = require_enrollment_admin(actor, "register")

    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("""
            SELECT user_id, status, expires_at
            FROM mobile_pending_enrollment_v21
            WHERE request_id=?
        """, (request_id,)).fetchone()

        if row is None or row[1] != "pending":
            raise EnrollmentV21Error("Request unavailable")

        require_distinct_target(actor_id, row[0])
        if approve:
            from mobile_api.replacement_policy_v4379 import initialize, registration_allowed
            initialize(conn)
            if not registration_allowed(conn, row[0]):
                raise EnrollmentV21Error("Registration not authorized")

        timestamp = utcnow()
        if datetime.fromisoformat(row[2]) <= timestamp:
            raise EnrollmentV21Error("Request expired")

        status = "approved" if approve else "rejected"
        changed = conn.execute("""
            UPDATE mobile_pending_enrollment_v21
            SET status=?, decided_by=?, decided_at=?
            WHERE request_id=? AND status='pending'
        """, (
            status, actor_id, timestamp.isoformat(), request_id
        ))

        if changed.rowcount != 1:
            raise EnrollmentV21Error("Request already decided")

        conn.commit()
        return status
    except BaseException:
        conn.rollback()
        raise
