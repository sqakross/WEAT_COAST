"""WCCR V37 staged atomic mobile clock transaction.

This module is NOT connected to production routes.

Caller must:
- authenticate the active device and session
- verify the signed raw request body
- verify the configured geofence
- verify biometric authorization where required
- supply the stable operation ID and payload fingerprint

All attendance writes and journal writes must share
the same SQLite transaction.
"""

import hashlib
import json
import sqlite3
import time

from mobile_api.mobile_clock_idempotency_v37 import (
    begin_operation,
    complete_operation,
    MobileClockIdempotencyError,
)


class MobileClockAtomicError(ValueError):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


def stable_payload_hash(raw_body):
    """Hash the exact immutable operation payload, not its signature."""
    if not isinstance(raw_body, bytes):
        raise MobileClockAtomicError("Invalid request body", 400)
    if not raw_body or len(raw_body) > 4096:
        raise MobileClockAtomicError("Invalid request size", 400)
    return hashlib.sha256(raw_body).hexdigest()


def execute_atomic(
    conn, *,
    operation_id,
    user_id,
    device_id,
    action,
    request_hash,
    attendance_callback,
):
    """Execute journal and attendance changes in one transaction.

    attendance_callback(conn) must perform SQL using the supplied
    connection only. It must NOT commit, rollback, use another
    connection, or invoke EmployeeTimeTrackingService methods
    that commit independently.

    This function owns BEGIN IMMEDIATE, COMMIT and ROLLBACK.
    """

    if not callable(attendance_callback):
        raise MobileClockAtomicError(
            "Attendance callback required", 400
        )

    if conn.in_transaction:
        raise MobileClockAtomicError(
            "Connection already in transaction", 500
        )

    try:
        conn.execute("BEGIN IMMEDIATE")

        operation = begin_operation(
            conn,
            operation_id=operation_id,
            user_id=user_id,
            device_id=device_id,
            action=action,
            request_hash=request_hash,
        )

        if operation["status"] == "replay":
            conn.commit()
            return {
                "status": "replay",
                "result": operation["result"],
            }

        if operation["status"] == "pending":
            conn.rollback()
            raise MobileClockAtomicError(
                "Operation pending reconciliation", 409
            )

        result = attendance_callback(conn)

        if not isinstance(result, dict):
            raise MobileClockAtomicError(
                "Attendance result must be an object", 500
            )

        complete_operation(conn, operation_id, result)

        conn.commit()

        return {
            "status": "completed",
            "result": result,
        }

    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise
