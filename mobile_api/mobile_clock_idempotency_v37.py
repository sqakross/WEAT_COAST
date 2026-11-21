"""WCCR V37 Mobile Clock Idempotency.

Staged infrastructure only.
No Flask routes or attendance service calls.
"""

import json
import sqlite3
import time
import uuid


class MobileClockIdempotencyError(ValueError):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


CREATE_SQL = """
CREATE TABLE IF NOT EXISTS mobile_clock_operations_v37 (
    operation_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    device_id TEXT NOT NULL,
    action TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    state TEXT NOT NULL,
    result_json TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    CHECK (action IN ('in', 'out')),
    CHECK (state IN ('pending', 'completed'))
)
"""


def create_schema(conn):
    conn.execute(CREATE_SQL)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS "
        "idx_mobile_clock_operations_user_v37 "
        "ON mobile_clock_operations_v37(user_id, created_at)"
    )


def validate_operation_id(value):
    if not isinstance(value, str):
        raise MobileClockIdempotencyError(
            "Invalid operation ID", 400
        )
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError, TypeError):
        raise MobileClockIdempotencyError(
            "Invalid operation ID", 400
        )
    if str(parsed) != value.lower():
        raise MobileClockIdempotencyError(
            "Invalid operation ID", 400
        )
    return str(parsed)


def begin_operation(
    conn, *,
    operation_id,
    user_id,
    device_id,
    action,
    request_hash
):
    operation_id = validate_operation_id(operation_id)

    if type(user_id) is not int or user_id <= 0:
        raise MobileClockIdempotencyError(
            "Invalid user", 400
        )

    if not isinstance(device_id, str) or not device_id:
        raise MobileClockIdempotencyError(
            "Invalid device", 400
        )

    if action not in ("in", "out"):
        raise MobileClockIdempotencyError(
            "Invalid action", 400
        )

    if (
        not isinstance(request_hash, str)
        or len(request_hash) != 64
        or any(c not in "0123456789abcdef" for c in request_hash)
    ):
        raise MobileClockIdempotencyError(
            "Invalid request hash", 400
        )

    now = int(time.time())

    try:
        conn.execute(
            """
            INSERT INTO mobile_clock_operations_v37 (
                operation_id, user_id, device_id,
                action, request_hash, state,
                result_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, 'pending', NULL, ?, ?)
            """,
            (
                operation_id, user_id, device_id,
                action, request_hash, now, now
            )
        )
        return {
            "status": "new",
            "operation_id": operation_id
        }

    except sqlite3.IntegrityError:
        row = conn.execute(
            """
            SELECT user_id, device_id, action,
                   request_hash, state, result_json
            FROM mobile_clock_operations_v37
            WHERE operation_id=?
            """,
            (operation_id,)
        ).fetchone()

        if row is None:
            raise

        if (
            row[0] != user_id
            or row[1] != device_id
            or row[2] != action
            or row[3] != request_hash
        ):
            raise MobileClockIdempotencyError(
                "Operation ID conflict", 409
            )

        if row[4] == "completed":
            return {
                "status": "replay",
                "operation_id": operation_id,
                "result": json.loads(row[5])
            }

        return {
            "status": "pending",
            "operation_id": operation_id
        }


def complete_operation(conn, operation_id, result):
    operation_id = validate_operation_id(operation_id)

    if not isinstance(result, dict):
        raise MobileClockIdempotencyError(
            "Invalid result", 400
        )

    payload = json.dumps(
        result,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False
    )

    cursor = conn.execute(
        """
        UPDATE mobile_clock_operations_v37
        SET state='completed',
            result_json=?,
            updated_at=?
        WHERE operation_id=?
          AND state='pending'
        """,
        (payload, int(time.time()), operation_id)
    )

    if cursor.rowcount != 1:
        raise MobileClockIdempotencyError(
            "Operation is not pending", 409
        )

    return True


def get_operation(conn, operation_id):
    operation_id = validate_operation_id(operation_id)

    row = conn.execute(
        """
        SELECT user_id, device_id, action,
               request_hash, state, result_json
        FROM mobile_clock_operations_v37
        WHERE operation_id=?
        """,
        (operation_id,)
    ).fetchone()

    if row is None:
        return None

    return {
        "user_id": row[0],
        "device_id": row[1],
        "action": row[2],
        "request_hash": row[3],
        "state": row[4],
        "result": (
            json.loads(row[5])
            if row[5] is not None else None
        )
    }
